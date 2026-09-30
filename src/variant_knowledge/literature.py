"""Deterministic gene/phenotype literature query plans and consent previews."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable

from .gene_identity import resolve_gene_identity
from .models import KnowledgeQuery


LITERATURE_BRANCH_LIMIT = 25
LITERATURE_PROVIDER_LIMIT = 100
LITERATURE_RSID_BATCH_SIZE = 10
DEFAULT_LITERATURE_PROVIDERS = ("pubmed", "europe_pmc")


def normalize_terms(values: Iterable[Any] | Any) -> tuple[str, ...]:
    if isinstance(values, str):
        values = re.split(r"[,;\n]+", values)
    seen: set[str] = set()
    output: list[str] = []
    for value in values or ():
        text = " ".join(str(value or "").split())
        marker = text.casefold()
        if text and marker not in seen:
            seen.add(marker)
            output.append(text)
    return tuple(output)


def _quoted(value: str) -> str:
    return '"' + value.replace('"', "") + '"'


def _gene_terms(query: KnowledgeQuery) -> tuple[str, ...]:
    return normalize_terms((query.gene, *query.gene_aliases, query.gene_full_name))


def _pubmed_expression(terms: tuple[str, ...]) -> str:
    return "(" + " OR ".join(f"{_quoted(term)}[Title/Abstract]" for term in terms) + ")"


def _europe_pmc_expression(terms: tuple[str, ...]) -> str:
    return "(" + " OR ".join(f"TITLE_ABS:{_quoted(term)}" for term in terms) + ")"


def literature_query_plan(query: KnowledgeQuery, provider: str) -> list[dict[str, Any]]:
    """Return bounded, deterministic query branches for one literature provider."""
    provider_key = str(provider or "").strip().casefold().replace("-", "_")
    gene_terms = _gene_terms(query) or (query.gene,)
    expression = _pubmed_expression(gene_terms) if provider_key == "pubmed" else _europe_pmc_expression(gene_terms)
    branches: list[dict[str, Any]] = [
        {
            "key": "gene_relevance",
            "purpose": "complete gene context ranked by relevance",
            "query": expression,
            "sort": "relevance",
            "limit": LITERATURE_BRANCH_LIMIT,
            "phenotype_terms": [],
            "rsids": [],
        },
        {
            "key": "gene_recent",
            "purpose": "recent complete gene context",
            "query": expression,
            "sort": "date",
            "limit": LITERATURE_BRANCH_LIMIT,
            "phenotype_terms": [],
            "rsids": [],
        },
    ]
    phenotypes = normalize_terms(query.phenotype_terms)
    if phenotypes:
        phenotype_expression = (
            "(" + " OR ".join(f"{_quoted(term)}[Title/Abstract]" for term in phenotypes) + ")"
            if provider_key == "pubmed"
            else "(" + " OR ".join(f"TITLE_ABS:{_quoted(term)}" for term in phenotypes) + ")"
        )
        branches.append(
            {
                "key": "gene_phenotype",
                "purpose": "gene context matched to supplied phenotype terms",
                "query": f"{expression} AND {phenotype_expression}",
                "sort": "relevance",
                "limit": LITERATURE_BRANCH_LIMIT,
                "phenotype_terms": list(phenotypes),
                "rsids": [],
            }
        )
    rsids = query.literature_rsids
    for offset in range(0, len(rsids), LITERATURE_RSID_BATCH_SIZE):
        batch = rsids[offset : offset + LITERATURE_RSID_BATCH_SIZE]
        rsid_expression = (
            "(" + " OR ".join(f"{_quoted(rsid)}[Title/Abstract]" for rsid in batch) + ")"
            if provider_key == "pubmed"
            else "(" + " OR ".join(f"TITLE_ABS:{_quoted(rsid)}" for rsid in batch) + ")"
        )
        branches.append(
            {
                "key": f"gene_variants_{offset // LITERATURE_RSID_BATCH_SIZE + 1}",
                "purpose": "gene context matched to observed rsIDs",
                "query": f"{expression} AND {rsid_expression}",
                "sort": "relevance",
                "limit": LITERATURE_BRANCH_LIMIT,
                "phenotype_terms": [],
                "rsids": list(batch),
            }
        )
    return branches


def build_literature_payload_preview(
    *,
    gene: str,
    phenotype_terms: Iterable[Any] | Any = (),
    rsids: Iterable[Any] | Any = (),
    providers: Iterable[str] = DEFAULT_LITERATURE_PROVIDERS,
) -> dict[str, Any]:
    """Build the exact provider/query disclosure and its confirmation digest."""
    identity = resolve_gene_identity(gene)
    normalized_providers = tuple(
        dict.fromkeys(str(value).strip().casefold().replace("-", "_") for value in providers if str(value).strip())
    )
    normalized_phenotypes = normalize_terms(phenotype_terms)
    normalized_rsids = tuple(
        value
        for value in normalize_terms(rsids)
        if re.fullmatch(r"rs\d+", value, flags=re.IGNORECASE)
    )
    from .models import QueryVariant

    query = KnowledgeQuery(
        gene=identity["approved_symbol"],
        gene_full_name=identity["full_name"],
        gene_aliases=tuple(identity["aliases"]),
        phenotype_terms=normalized_phenotypes,
        region="",
        genome_build="unknown",
        variants=tuple(QueryVariant(chrom="", pos=0, rsid=rsid) for rsid in normalized_rsids),
    )
    preview = {
        "schema_version": "1.0",
        "providers": list(normalized_providers),
        "gene": identity,
        "phenotype_terms": list(normalized_phenotypes),
        "rsids": list(normalized_rsids),
        "provider_payloads": [
            {
                "provider": provider,
                "disclosed_terms": {
                    "approved_symbol": identity["approved_symbol"],
                    "full_name": identity["full_name"],
                    "aliases": list(identity["aliases"]),
                    "phenotype_terms": list(normalized_phenotypes),
                    "rsids": list(normalized_rsids),
                },
                "query_branches": literature_query_plan(query, provider),
            }
            for provider in normalized_providers
        ],
        "limits": {
            "records_per_branch": LITERATURE_BRANCH_LIMIT,
            "unique_records_per_provider": LITERATURE_PROVIDER_LIMIT,
        },
        "non_exhaustive": True,
    }
    preview["payload_sha256"] = hashlib.sha256(
        json.dumps(preview, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return preview
