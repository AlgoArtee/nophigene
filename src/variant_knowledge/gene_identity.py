"""Resolve human gene symbols and aliases from the bundled HGNC snapshot."""

from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HGNC_COMPLETE_SET_PATH = PROJECT_ROOT / "data" / "reference_cache" / "hgnc_complete_set.txt"
GENE_DATA_INDEX_PATH = PROJECT_ROOT / "src" / "gene_data" / "gene_data_index.json"


def _tokens(value: Any) -> list[str]:
    return [item.strip() for item in re.split(r"[|;,]", str(value or "")) if item.strip()]


@lru_cache(maxsize=1)
def _hgnc_lookup() -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    if HGNC_COMPLETE_SET_PATH.is_file():
        with HGNC_COMPLETE_SET_PATH.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if str(row.get("status") or "").casefold() != "approved":
                    continue
                symbol = str(row.get("symbol") or "").strip().upper()
                if not symbol:
                    continue
                aliases = list(
                    dict.fromkeys(
                        value
                        for value in (*_tokens(row.get("prev_symbol")), *_tokens(row.get("alias_symbol")))
                        if value.upper() != symbol
                    )
                )
                record = {
                    "approved_symbol": symbol,
                    "full_name": str(row.get("name") or "").strip(),
                    "aliases": aliases[:24],
                    "hgnc_id": str(row.get("hgnc_id") or "").strip(),
                    "entrez_id": str(row.get("entrez_id") or "").strip(),
                    "ensembl_gene_id": str(row.get("ensembl_gene_id") or "").strip(),
                    "source": "bundled_hgnc_complete_set",
                }
                lookup[symbol] = record
                for alias in aliases:
                    lookup.setdefault(alias.upper(), record)
    return lookup


@lru_cache(maxsize=1)
def _index_genes() -> dict[str, dict[str, Any]]:
    if not GENE_DATA_INDEX_PATH.is_file():
        return {}
    try:
        payload = json.loads(GENE_DATA_INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    genes = payload.get("genes") if isinstance(payload, dict) else {}
    return genes if isinstance(genes, dict) else {}


def resolve_gene_identity(symbol: str) -> dict[str, Any]:
    """Return approved HGNC identity, falling back safely to the submitted symbol."""
    submitted = str(symbol or "").strip().upper()
    record = dict(_hgnc_lookup().get(submitted) or {})
    approved = str(record.get("approved_symbol") or submitted).upper()
    indexed = _index_genes().get(approved, {})
    if isinstance(indexed, dict):
        record.setdefault("full_name", str(indexed.get("name") or "").strip())
        record.setdefault("hgnc_id", str(indexed.get("hgnc_id") or "").strip())
        record.setdefault("entrez_id", str(indexed.get("entrez_id") or "").strip())
        record.setdefault("ensembl_gene_id", str(indexed.get("ensembl_gene_id") or "").strip())
        for key in ("chromosome", "start", "end", "strand"):
            if indexed.get(key) not in (None, ""):
                record[key] = indexed[key]
    aliases = [
        value
        for value in record.get("aliases", [])
        if str(value).strip() and str(value).strip().upper() not in {approved, submitted}
    ]
    if submitted and submitted != approved:
        aliases.insert(0, submitted)
    return {
        "submitted_symbol": submitted,
        "approved_symbol": approved,
        "full_name": str(record.get("full_name") or "").strip(),
        "aliases": list(dict.fromkeys(aliases))[:24],
        "hgnc_id": str(record.get("hgnc_id") or "").strip(),
        "entrez_id": str(record.get("entrez_id") or "").strip(),
        "ensembl_gene_id": str(record.get("ensembl_gene_id") or "").strip(),
        "chromosome": str(record.get("chromosome") or "").strip(),
        "start": record.get("start"),
        "end": record.get("end"),
        "strand": str(record.get("strand") or "").strip(),
        "source": str(record.get("source") or "bundled_gene_data_index_fallback"),
        "resolved": bool(record),
    }

