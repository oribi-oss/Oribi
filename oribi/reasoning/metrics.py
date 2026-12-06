"""Infer evidence-backed analytical metric definitions from dataset context."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from numbers import Integral, Real
from typing import Any

from ..models.context import ColumnContext
from ..models.evidence import Evidence, GrainContext, MetricDefinition, RelationshipContext
from ..profiling.relationships import EntityTemporalMeasureFact, TemporalMeasureFact
from .semantic import column_name_words

_MAX_METRICS = 20
_SQL_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SQL_RESERVED_KEYWORDS = {
    "abort",
    "action",
    "add",
    "after",
    "all",
    "alter",
    "always",
    "analyze",
    "and",
    "any",
    "as",
    "asc",
    "attach",
    "autoincrement",
    "before",
    "begin",
    "between",
    "by",
    "cascade",
    "case",
    "cast",
    "check",
    "collate",
    "column",
    "commit",
    "conflict",
    "constraint",
    "create",
    "cross",
    "current",
    "current_date",
    "current_time",
    "current_timestamp",
    "current_user",
    "database",
    "default",
    "deferrable",
    "deferred",
    "delete",
    "desc",
    "detach",
    "distinct",
    "do",
    "drop",
    "each",
    "else",
    "end",
    "escape",
    "except",
    "exclude",
    "exclusive",
    "exists",
    "explain",
    "fail",
    "false",
    "fetch",
    "filter",
    "first",
    "following",
    "for",
    "foreign",
    "from",
    "full",
    "generated",
    "glob",
    "group",
    "groups",
    "having",
    "if",
    "ignore",
    "immediate",
    "in",
    "index",
    "indexed",
    "initially",
    "inner",
    "insert",
    "instead",
    "intersect",
    "into",
    "is",
    "isnull",
    "join",
    "key",
    "last",
    "lateral",
    "leading",
    "leave",
    "left",
    "like",
    "limit",
    "match",
    "materialized",
    "natural",
    "no",
    "not",
    "nothing",
    "notnull",
    "null",
    "nulls",
    "of",
    "offset",
    "on",
    "only",
    "or",
    "order",
    "others",
    "outer",
    "over",
    "partition",
    "plan",
    "pragma",
    "preceding",
    "primary",
    "query",
    "raise",
    "range",
    "recursive",
    "references",
    "regexp",
    "reindex",
    "release",
    "rename",
    "replace",
    "restrict",
    "returning",
    "right",
    "rollback",
    "row",
    "rows",
    "savepoint",
    "select",
    "set",
    "some",
    "table",
    "temp",
    "temporary",
    "then",
    "ties",
    "to",
    "trailing",
    "transaction",
    "trigger",
    "true",
    "unbounded",
    "union",
    "unique",
    "update",
    "user",
    "using",
    "vacuum",
    "values",
    "view",
    "virtual",
    "when",
    "where",
    "window",
    "with",
    "without",
}
_IDENTIFIER_SUFFIX_TOKENS = {"id", "key", "code", "no", "num", "number"}
_ROW_KEY_STEMS = {"row", "record", "line", "line_item", "entry", "item_line"}
_VALUE_MEASURE_TOKENS = (
    "revenue",
    "sales",
    "amount",
    "total",
    "subtotal",
    "spend",
    "charge",
    "payment",
    "gmv",
    "value",
)
_VALUE_PRIORITY = {token: idx for idx, token in enumerate(_VALUE_MEASURE_TOKENS)}
_NON_VALUE_MEASURE_TOKENS = {
    "tax",
    "discount",
    "fee",
    "cost",
    "profit",
    "margin",
    "qty",
    "quantity",
    "units",
    "items",
    "count",
    "price",
    # Refunds describe a separate component rather than the order's sales value.
    "refund",
    "refunds",
    # Freight and shipping charges are order components, not generic order value.
    "freight",
    "shipping",
    "postage",
}
_QUANTITY_TOKENS = {"qty", "quantity", "units", "items"}
_REVENUE_TOKENS = ("revenue", "sales")
_KIND_ORDER = {
    "entity_count": 0,
    "measure_total": 1,
    "measure_per_entity": 2,
    "entity_ratio": 3,
    "measure_ratio": 4,
}

_Candidate = tuple[tuple[int, float, str], MetricDefinition]


def _sql_col(name: str) -> str:
    """Format a column name safely as an ANSI SQL identifier."""
    if _SQL_IDENTIFIER.fullmatch(name) and name.lower() not in _SQL_RESERVED_KEYWORDS:
        return name
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _entity_stem(name: str) -> tuple[str, bool]:
    """Extract a normalized entity stem and whether a suffix token was stripped."""
    words = column_name_words(name)
    if len(words) >= 2 and words[-1] in _IDENTIFIER_SUFFIX_TOKENS:
        return "_".join(words[:-1]), True
    return "_".join(words) or "entity", False


def _measure_slug(name: str) -> str:
    words = column_name_words(name)
    return "_".join(words) or "measure"


def _pluralize(stem: str) -> str:
    """Return a simple plural form for metric naming (e.g. order -> orders)."""
    if stem.endswith(("ss", "us", "is", "as", "x", "z", "ch", "sh")):
        return f"{stem}es"
    if stem.endswith("s"):
        return stem
    if len(stem) >= 2 and stem.endswith("y") and stem[-2] not in "aeiou":
        return f"{stem[:-1]}ies"
    return f"{stem}s"


def _is_float_column(col: ColumnContext) -> bool:
    dtype_lower = col.dtype.lower()
    if "float" in dtype_lower or "double" in dtype_lower:
        return True
    return any(e.code == "floating_point_type" for e in col.semantic.evidence)


def _is_decimal_column(col: ColumnContext) -> bool:
    dtype_lower = col.dtype.lower()
    if "decimal" in dtype_lower:
        return True
    return any(e.code == "decimal_values" for e in col.semantic.evidence)


def _sql_sum_numerator(col: ColumnContext) -> str:
    sql_name = _sql_col(col.name)
    if _is_float_column(col):
        return f"SUM({sql_name})"
    return f"1.0 * SUM({sql_name})"


_FLOAT64_EXACT_INT_LIMIT = 1 << 53
_SIGNED_INT64_LIMIT = 1 << 63


def _integer_sum_may_overflow(
    col: ColumnContext, determinant: ColumnContext | None, *, row_count: int,
    verified_int64_sums: frozenset[str],
) -> bool:
    """Bound each sign separately so cancellation cannot hide a partial overflow."""
    # Deduplicating is also safe when every signed subset of the raw rows fits.
    if col.name in verified_int64_sums or _is_float_column(col) or _is_decimal_column(col):
        return False
    stats = col.statistics
    if not isinstance(stats.minimum, Integral) or not isinstance(stats.maximum, Integral):
        return False

    observed = _observed_count(col, row_count)
    term_limit = observed if determinant is None else min(observed, determinant.statistics.distinct_count)
    positive_terms = negative_terms = term_limit
    if stats.negative_count is not None:
        negative_terms = min(negative_terms, stats.negative_count)
        positive_terms = min(positive_terms, observed - stats.negative_count - (stats.zero_count or 0))
    return (
        positive_terms * max(int(stats.maximum), 0) >= _SIGNED_INT64_LIMIT
        or negative_terms * min(int(stats.minimum), 0) < -_SIGNED_INT64_LIMIT
    )


def _bound_as_exact_int(bound: object) -> int | None:
    """Convert an observed numeric bound into a conservative exact integer."""
    if isinstance(bound, Integral) and not isinstance(bound, bool):
        return int(bound)
    if isinstance(bound, Real) and not isinstance(bound, bool):
        val = float(bound)
        if not math.isfinite(val):
            return None
        if val >= _FLOAT64_EXACT_INT_LIMIT:
            return _FLOAT64_EXACT_INT_LIMIT
        if val <= -_FLOAT64_EXACT_INT_LIMIT:
            return -_FLOAT64_EXACT_INT_LIMIT
        return math.ceil(val) if val > 0 else math.floor(val)
    return None


def _large_integer_promotion_caveat(
    col: ColumnContext,
    *,
    observed_count: int,
    summed_row_limit: int | None = None,
) -> str | None:
    """Return a caveat when pre-sum promotion may round values or sums >= 2**53."""
    if _is_float_column(col) or _is_decimal_column(col):
        return None
    min_val = _bound_as_exact_int(col.statistics.minimum)
    max_val = _bound_as_exact_int(col.statistics.maximum)
    if (min_val is not None and min_val <= -_FLOAT64_EXACT_INT_LIMIT) or (
        max_val is not None and max_val >= _FLOAT64_EXACT_INT_LIMIT
    ):
        return (
            f"{col.name} includes integers of magnitude >= 2^53; on engines that "
            "evaluate 1.0 * integer as float64 (such as SQLite), pre-sum float64 "
            "promotion avoids integer overflow but can round low-order bits, "
            "especially when large positive and negative values nearly cancel."
        )
    row_limit = max(observed_count if summed_row_limit is None else summed_row_limit, 0)
    if row_limit <= 1:
        return None
    if col.statistics.negative_count is None:
        pos_limit = neg_limit = row_limit
    else:
        zero_count = col.statistics.zero_count or 0
        raw_pos = max(observed_count - col.statistics.negative_count - zero_count, 0)
        pos_limit = min(row_limit, raw_pos)
        neg_limit = min(row_limit, col.statistics.negative_count)
    pos_sum_bound = pos_limit * max_val if max_val is not None and max_val > 0 else 0
    neg_sum_bound = neg_limit * (-min_val) if min_val is not None and min_val < 0 else 0
    if (
        pos_sum_bound >= _FLOAT64_EXACT_INT_LIMIT
        or neg_sum_bound >= _FLOAT64_EXACT_INT_LIMIT
    ):
        return (
            f"{col.name} partial sums can reach magnitude >= 2^53; on engines that "
            "evaluate 1.0 * integer as float64 (such as SQLite), pre-sum float64 "
            "promotion avoids integer overflow but running sums can lose low-order "
            "integer precision, especially when large positive and negative values "
            "nearly cancel."
        )
    return None


def _sql_per_entity_sum_numerator(
    col: ColumnContext,
    expr: str | None = None,
    *,
    filter_col: str | None = None,
) -> str:
    """Promote integer inputs before SUM in per-entity averages to avoid overflow.

    Early ``1.0 *`` promotion prevents 64-bit integer accumulator overflow on
    engines such as SQLite and SQL Server. On engines that evaluate
    ``1.0 * integer`` in IEEE-754 float64 (such as SQLite), magnitudes or partial
    sums reaching ``2**53`` can lose low-order bits before division. Engines
    using exact numeric arithmetic (PostgreSQL, DuckDB, MySQL, Snowflake, and
    SQL Server) keep exact integer summation subject to their division scale
    rules.
    """
    target = expr if expr is not None else _sql_col(col.name)
    is_float = _is_float_column(col)
    is_decimal = not is_float and _is_decimal_column(col)
    value_expr = target if (is_float or is_decimal) else f"1.0 * {target}"
    inner = (
        f"CASE WHEN {filter_col} IS NOT NULL THEN {value_expr} END"
        if filter_col is not None
        else value_expr
    )
    return f"1.0 * SUM({inner})" if is_decimal else f"SUM({inner})"


def is_additive_measure(col: ColumnContext) -> bool:
    return col.semantic.role == "measure" and any(
        rec.operation == "SUM" and rec.disposition == "recommended" for rec in col.recommendations
    )


def _identifier_has_name_hint(col: ColumnContext) -> bool:
    return any(e.code == "name_identifier_hint" for e in col.semantic.evidence)


def _measure_has_name_hint(col: ColumnContext) -> bool:
    return any(e.code == "name_measure_hint" for e in col.semantic.evidence)


def _value_measure_rank(col: ColumnContext) -> int | None:
    words = set(column_name_words(col.name))
    if not words.isdisjoint(_NON_VALUE_MEASURE_TOKENS):
        return None
    matches = [_VALUE_PRIORITY[token] for token in words if token in _VALUE_PRIORITY]
    return min(matches) if matches else None


def _observed_count(col: ColumnContext, row_count: int) -> int:
    if col.cardinality is not None:
        return col.cardinality.observed_count
    return max(0, row_count - col.statistics.missing_count)


def _coverage(col: ColumnContext, row_count: int) -> float:
    if row_count <= 0:
        return 0.0
    return _observed_count(col, row_count) / row_count


def _sample_support(observed: int) -> float:
    if observed <= 0:
        return 0.0
    return 0.7 + 0.3 * observed / (observed + 12)


def _cte_alias(prefix: str, col_name: str) -> str:
    """Return a safe unquoted ANSI SQL identifier for a grain CTE."""
    stem, _ = _entity_stem(col_name)
    return f"{prefix}_{stem}"


def _dedup_caveat(
    m_col: ColumnContext,
    det_col: ColumnContext,
    *,
    grain_mismatch_with: str | None = None,
) -> str:
    if grain_mismatch_with is not None:
        return (
            f"{m_col.name} is constant at {det_col.name} grain rather than "
            f"{grain_mismatch_with} grain; SQL deduplicates {m_col.name} to "
            f"{det_col.name} grain before aggregating."
        )
    return (
        f"{m_col.name} is constant within each {det_col.name} across repeated rows; "
        f"SQL deduplicates to {det_col.name} grain to avoid double-counting "
        "(verify if identical line-item values are coincidental)."
    )


def _unchecked_grain_caveat(m_col: ColumnContext, skip_reason: str) -> str:
    if skip_reason == "max_exact_rows":
        return (
            f"{m_col.name} was not checked for repeated higher-grain values because "
            "the dataset exceeds max_exact_rows; verify entity grain before summing "
            "across repeated identifiers."
        )
    if skip_reason == "zero_relationship_columns":
        return (
            f"{m_col.name} was not checked for repeated higher-grain values because "
            "max_relationship_columns is 0; verify entity grain before summing "
            "across repeated identifiers."
        )
    if skip_reason == "max_relationship_columns":
        return (
            f"{m_col.name} was not checked for repeated higher-grain values because "
            "max_relationship_columns limited the metric-grain scan; verify entity "
            "grain before summing across repeated identifiers."
        )
    return (
        f"{m_col.name} could not be checked for repeated higher-grain values across "
        "all repeated identifiers; verify entity grain before summing."
    )


def _dedup_evidence(m_col: ColumnContext, det_col: ColumnContext, row_count: int) -> Evidence:
    return Evidence(
        "measure_constant_per_entity",
        f"{m_col.name} takes one distinct value per {det_col.name} across repeated rows, so SQL deduplicates to {det_col.name} grain",
        {
            "entity_column": det_col.name,
            "entity_distinct_count": det_col.statistics.distinct_count,
            "observed_count": _observed_count(m_col, row_count),
        },
    )


def _unchecked_temporal_grain_caveat(m_col: ColumnContext, skip_reason: str) -> str:
    if skip_reason == "max_exact_rows":
        return (
            f"{m_col.name} was not checked for repeated timestamp-grain values because "
            "the dataset exceeds max_exact_rows; verify observation grain before summing "
            "across repeated timestamps."
        )
    if skip_reason == "zero_relationship_columns":
        return (
            f"{m_col.name} was not checked for repeated timestamp-grain values because "
            "max_relationship_columns is 0; verify observation grain before summing "
            "across repeated timestamps."
        )
    if skip_reason == "max_relationship_columns":
        return (
            f"{m_col.name} was not checked for repeated timestamp-grain values because "
            "max_relationship_columns limited the metric-grain scan; verify observation "
            "grain before summing across repeated timestamps."
        )
    return (
        f"{m_col.name} could not be checked for repeated timestamp-grain values across "
        "all repeating timestamps due to unsupported timestamp values; verify observation "
        "grain before summing."
    )


def _has_dominant_temporal_constancy(fact: TemporalMeasureFact) -> bool:
    if fact.constant_timestamp_count <= 0:
        return False
    if fact.conflicting_timestamp_count == 0:
        return True
    total_repeated = fact.constant_timestamp_count + fact.conflicting_timestamp_count
    # Require >= 80% constant repeated timestamps when conflicts exist so coincidental ties do not trigger caveats.
    return fact.constant_timestamp_count * 5 >= total_repeated * 4


def _select_temporal_ambiguity(
    m_col: ColumnContext,
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    col_by_name: dict[str, ColumnContext],
) -> tuple[tuple[TemporalMeasureFact, ColumnContext], ...]:
    matches = [
        (fact, col_by_name[fact.temporal_column])
        for fact in temporal_repeated_by_measure.get(m_col.name, ())
        if fact.temporal_column in col_by_name and _has_dominant_temporal_constancy(fact)
    ]
    matches.sort(
        key=lambda item: (
            0 if item[0].conflicting_timestamp_count == 0 else 1,
            0 if item[0].paired_count == item[0].measure_observed_count else 1,
            item[1].statistics.distinct_count,
            -item[0].constant_timestamp_count,
            -item[1].semantic.confidence,
            item[1].name,
        )
    )
    return tuple(matches)


def _secondary_temporal_summary(
    matches: Sequence[tuple[TemporalMeasureFact, ColumnContext]],
) -> str:
    other_parts: list[str] = []
    for fact, col in matches[1:]:
        sec_details: list[str] = []
        if fact.conflicting_timestamp_count > 0:
            sec_total = fact.constant_timestamp_count + fact.conflicting_timestamp_count
            sec_details.append(f"{fact.constant_timestamp_count:,}/{sec_total:,} repeated timestamps")
        if fact.paired_count < fact.measure_observed_count:
            sec_details.append(f"{fact.paired_count:,}/{fact.measure_observed_count:,} observed rows")
        elif not sec_details:
            sec_details.append("observed rows")
        other_parts.append(f"{col.name} ({', '.join(sec_details)})")
    return ", ".join(other_parts)


def _temporal_ambiguity_evidence(
    m_col: ColumnContext,
    matches: Sequence[tuple[TemporalMeasureFact, ColumnContext]],
) -> Evidence:
    primary_fact, primary_col = matches[0]
    missing_ts_count = max(0, primary_fact.measure_observed_count - primary_fact.paired_count)
    total_repeated = primary_fact.constant_timestamp_count + primary_fact.conflicting_timestamp_count
    is_partial = primary_fact.conflicting_timestamp_count > 0
    temporal_distinct = (
        primary_fact.temporal_distinct_count
        if primary_fact.temporal_distinct_count is not None
        else primary_col.statistics.distinct_count
    )
    details: dict[str, object] = {
        "temporal_column": primary_col.name,
        "temporal_columns": [col.name for _, col in matches],
        "temporal_distinct_count": temporal_distinct,
        "constant_timestamp_count": primary_fact.constant_timestamp_count,
        "conflicting_timestamp_count": primary_fact.conflicting_timestamp_count,
        "repeated_timestamp_count": total_repeated,
        "paired_count": primary_fact.paired_count,
        "observed_count": primary_fact.measure_observed_count,
        "missing_timestamp_count": missing_ts_count,
    }
    if len(matches) > 1:
        details["temporal_column_details"] = [
            {
                "temporal_column": col.name,
                "constant_timestamp_count": fact.constant_timestamp_count,
                "conflicting_timestamp_count": fact.conflicting_timestamp_count,
                "repeated_timestamp_count": (
                    fact.constant_timestamp_count + fact.conflicting_timestamp_count
                ),
                "paired_count": fact.paired_count,
                "observed_count": fact.measure_observed_count,
                "missing_timestamp_count": max(
                    0, fact.measure_observed_count - fact.paired_count
                ),
            }
            for fact, col in matches
        ]
    ts_unit = "timestamp" if primary_fact.constant_timestamp_count == 1 else "timestamps"
    statement = (
        f"{m_col.name} takes one distinct value across "
        f"{primary_fact.constant_timestamp_count:,} of {total_repeated:,} repeated "
        f"{primary_col.name} timestamps ({primary_fact.conflicting_timestamp_count:,} conflicting)"
        if is_partial
        else f"{m_col.name} takes one distinct value across "
        f"{primary_fact.constant_timestamp_count:,} repeated {primary_col.name} {ts_unit}"
    )
    if missing_ts_count > 0:
        statement += (
            f" across {primary_fact.paired_count:,} of {primary_fact.measure_observed_count:,} "
            "observed rows"
        )
    secondary = _secondary_temporal_summary(matches)
    if secondary:
        statement += f"; also on {secondary}"
    return Evidence(
        "measure_partially_constant_per_temporal" if is_partial else "measure_constant_per_temporal",
        statement,
        details,
    )


def _temporal_ambiguity_caveat(
    m_col: ColumnContext,
    matches: Sequence[tuple[TemporalMeasureFact, ColumnContext]],
) -> str:
    primary_fact, primary_col = matches[0]
    total_repeated = primary_fact.constant_timestamp_count + primary_fact.conflicting_timestamp_count
    if primary_fact.conflicting_timestamp_count > 0:
        lead = (
            f"{m_col.name} takes one distinct value across "
            f"{primary_fact.constant_timestamp_count:,} of {total_repeated:,} "
            f"repeated {primary_col.name} timestamps"
        )
    else:
        lead = f"{m_col.name} takes one distinct value per repeated {primary_col.name}"
    missing_ts_count = max(0, primary_fact.measure_observed_count - primary_fact.paired_count)
    coverage_clause = (
        f" across {primary_fact.paired_count:,} of {primary_fact.measure_observed_count:,} "
        f"observed rows ({missing_ts_count:,} missing {primary_col.name})"
        if missing_ts_count > 0
        else " across observed rows"
    )
    secondary = _secondary_temporal_summary(matches)
    other_clause = f"; also repeated with equal values on {secondary}" if secondary else ""
    return (
        f"{lead}{coverage_clause}{other_clause}; "
        f"SQL sums rows as-is, which may either double-count repeated {primary_col.name}-grain "
        "measurements or sum independent observations with equal values—confirm the intended "
        "observation grain before summing."
    )


def _temporal_measure_warnings(
    m_col: ColumnContext,
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    unverified_temporal_measures: Mapping[str, Sequence[str]],
    col_by_name: dict[str, ColumnContext],
) -> tuple[tuple[Evidence, ...], tuple[str, ...]]:
    evidence: list[Evidence] = []
    caveats: list[str] = []
    matches = _select_temporal_ambiguity(m_col, temporal_repeated_by_measure, col_by_name)
    if matches:
        evidence.append(_temporal_ambiguity_evidence(m_col, matches))
        caveats.append(_temporal_ambiguity_caveat(m_col, matches))
    for skip_reason in unverified_temporal_measures.get(m_col.name, ()):
        caveats.append(_unchecked_temporal_grain_caveat(m_col, skip_reason))
    return tuple(evidence), tuple(caveats)


def _pick_measure_determinant(
    m_col: ColumnContext,
    constant_measures: frozenset[tuple[str, str]],
    col_by_name: dict[str, ColumnContext],
    *,
    preferred_col: str | None = None,
    grain_cols: set[str] | frozenset[str] = frozenset(),
) -> ColumnContext | None:
    determinants = [
        col_by_name[entity_name]
        for entity_name, measure_name in constant_measures
        if measure_name == m_col.name and entity_name in col_by_name
    ]
    if not determinants:
        return None
    return min(
        determinants,
        key=lambda col: (
            col.statistics.distinct_count,
            0 if col.name == preferred_col else 1,
            0 if _entity_stem(col.name)[0] == "order" else 1,
            0 if col.name in grain_cols else 1,
            -col.semantic.confidence,
            col.name,
        ),
    )


def _merge_caveats(base: tuple[str, ...], *extra: str) -> tuple[str, ...]:
    merged = list(base)
    seen = set(base)
    for item in extra:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return tuple(merged)


def _merge_columns(base: tuple[str, ...], *extra: str | None) -> tuple[str, ...]:
    """Append dependency columns in first-seen order, dropping ``None`` and duplicates.

    A metric's ``columns`` must name every column its SQL reads: consumers may
    project exactly those columns before executing it. Determinants are chosen
    per SQL branch, so each branch contributes the grouping keys it uses.
    """
    merged = list(base)
    for name in extra:
        if name is not None and name not in merged:
            merged.append(name)
    return tuple(merged)


def _column_caveats(
    cols: Sequence[ColumnContext],
    *,
    includes_sum: bool,
    has_duplicate_rows: bool,
) -> tuple[str, ...]:
    caveats: list[str] = []
    seen: set[str] = set()
    for col in cols:
        for warning in col.warnings:
            if warning.code == "high_missingness":
                msg = (
                    f"{col.name} is missing {col.statistics.missing_rate:.0%} of values; "
                    "aggregates exclude NULLs."
                )
            elif warning.code == "non_finite_measure_values":
                msg = (
                    f"{col.name} contains non-finite values excluded from finite summaries; "
                    "they may still affect SQL aggregates."
                )
            elif warning.code == "negative_measure_values" and includes_sum:
                msg = (
                    f"{col.name} contains negative values; "
                    "confirm refunds or adjustments before summing."
                )
            elif warning.code == "high_skew" and includes_sum:
                msg = (
                    f"{col.name} is highly skewed; "
                    "consider pairing averages with median or quantiles."
                )
            else:
                continue
            if msg not in seen:
                seen.add(msg)
                caveats.append(msg)
    if has_duplicate_rows and includes_sum:
        dup_msg = "Dataset contains duplicate rows; verify grain before summing."
        if dup_msg not in seen:
            caveats.append(dup_msg)
    return tuple(caveats)


def _unique_name(desired: str, seen: set[str]) -> str:
    if desired not in seen:
        seen.add(desired)
        return desired
    suffix = 2
    while f"{desired}_{suffix}" in seen:
        suffix += 1
    unique = f"{desired}_{suffix}"
    seen.add(unique)
    return unique


def _pair_measure_confidence(
    numerator: ColumnContext,
    denominator: ColumnContext,
    row_count: int,
) -> float:
    avg_sem = (numerator.semantic.confidence + denominator.semantic.confidence) / 2.0
    min_cov = min(_coverage(numerator, row_count), _coverage(denominator, row_count))
    gen = _sample_support(
        min(_observed_count(numerator, row_count), _observed_count(denominator, row_count))
    )
    return round(min(0.98, 0.45 * avg_sem + 0.25 * min_cov + 0.20 * gen + 0.10), 2)


def _infer_entity_counts(
    identifiers: Sequence[ColumnContext],
    *,
    grain_cols: set[str],
    grain_confidence: float,
    one_to_many_cols: set[str],
    row_count: int,
    has_duplicate_rows: bool,
) -> list[_Candidate]:
    results: list[_Candidate] = []
    for id_col in identifiers:
        observed = _observed_count(id_col, row_count)
        stem, _ = _entity_stem(id_col.name)
        name = "distinct_id_count" if stem == "id" else f"{stem}_count"
        label_stem = "distinct id" if stem == "id" else stem.replace("_", " ")
        label = f"{label_stem.capitalize()} count"
        repeats = id_col.statistics.distinct_count < observed
        in_grain = id_col.name in grain_cols
        in_hierarchy = id_col.name in one_to_many_cols
        structural = 1.0 if (in_grain or in_hierarchy or repeats) else 0.75
        confidence = round(
            min(
                0.98,
                0.45 * id_col.semantic.confidence
                + 0.25 * _coverage(id_col, row_count)
                + 0.20 * _sample_support(observed)
                + 0.10 * structural,
            ),
            2,
        )
        evidence = [
            Evidence(
                "identifier_entity_role",
                f"{id_col.name} has an identifier role with {id_col.statistics.distinct_count:,} distinct values",
                {
                    "distinct_count": id_col.statistics.distinct_count,
                    "observed_count": observed,
                    "semantic_confidence": id_col.semantic.confidence,
                },
            )
        ]
        if repeats:
            evidence.append(
                Evidence(
                    "repeated_entity_observations",
                    f"{id_col.name} repeats across rows ({id_col.statistics.distinct_count:,} distinct across {observed:,} observed rows)",
                    {
                        "distinct_count": id_col.statistics.distinct_count,
                        "observed_count": observed,
                    },
                )
            )
            rationale = (
                f"Counts distinct {id_col.name} entities rather than rows because "
                f"{id_col.name} repeats across observations."
            )
        else:
            rationale = f"Counts distinct {id_col.name} entities across observed rows."
        if in_grain:
            evidence.append(
                Evidence(
                    "entity_at_observation_grain",
                    f"{id_col.name} contributes to the estimated observation grain",
                    {"grain_confidence": grain_confidence},
                )
            )
        priority_tier = (
            1 if (in_grain or in_hierarchy or repeats or _identifier_has_name_hint(id_col)) else 2
        )
        results.append(
            (
                (priority_tier, -confidence, name),
                MetricDefinition(
                    name=name,
                    label=label,
                    kind="entity_count",
                    sql=f"COUNT(DISTINCT {_sql_col(id_col.name)})",
                    columns=(id_col.name,),
                    confidence=confidence,
                    rationale=rationale,
                    evidence=tuple(evidence),
                    caveats=_column_caveats(
                        (id_col,),
                        includes_sum=False,
                        has_duplicate_rows=has_duplicate_rows,
                    ),
                ),
            )
        )
    return results


def _infer_measure_totals(
    additive_measures: Sequence[ColumnContext],
    col_by_name: dict[str, ColumnContext],
    *,
    grain_cols: set[str],
    constant_measures: frozenset[tuple[str, str]],
    unverified_measures: Mapping[str, str],
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    unverified_temporal_measures: Mapping[str, Sequence[str]],
    grain_is_unknown: bool,
    row_count: int,
    has_duplicate_rows: bool,
    verified_int64_sums: frozenset[str],
) -> list[_Candidate]:
    results: list[_Candidate] = []
    for m_col in additive_measures:
        observed = _observed_count(m_col, row_count)
        slug = _measure_slug(m_col.name)
        m_words = column_name_words(m_col.name)
        if m_words and m_words[0] == "total":
            name = slug
            label = slug.replace("_", " ").capitalize()
        else:
            name = f"total_{slug}"
            label = f"Total {slug.replace('_', ' ')}"
        named_measure = _measure_has_name_hint(m_col)
        confidence = round(
            min(
                0.98,
                0.45 * m_col.semantic.confidence
                + 0.25 * _coverage(m_col, row_count)
                + 0.20 * _sample_support(observed)
                + 0.10 * (1.0 if named_measure else 0.75),
            ),
            2,
        )
        evidence_list = [
            Evidence(
                "additive_measure_role",
                f"{m_col.name} is an additive measure with recommended SUM aggregation",
                {
                    "observed_count": observed,
                    "missing_count": m_col.statistics.missing_count,
                    "semantic_confidence": m_col.semantic.confidence,
                },
            )
        ]
        det_col = _pick_measure_determinant(
            m_col, constant_measures, col_by_name, grain_cols=grain_cols
        )
        base_caveats = _column_caveats(
            (m_col,),
            includes_sum=True,
            has_duplicate_rows=has_duplicate_rows,
        )
        columns: tuple[str, ...]
        if det_col is not None:
            alias = _cte_alias("per", det_col.name)
            det_sql = _sql_col(det_col.name)
            m_sql = _sql_col(m_col.name)
            sql = (
                f"WITH {alias} AS (SELECT {det_sql}, MAX({m_sql}) AS measure_value "
                f"FROM dataset WHERE {det_sql} IS NOT NULL GROUP BY {det_sql}) "
                f"SELECT SUM(measure_value) FROM {alias}"
            )
            rationale = (
                f"Sums deduplicated {m_col.name} at {det_col.name} grain to avoid "
                "double-counting values repeated across rows."
            )
            evidence_list.append(_dedup_evidence(m_col, det_col, row_count))
            caveats = _merge_caveats(base_caveats, _dedup_caveat(m_col, det_col))
            columns = (m_col.name, det_col.name)
        else:
            sql = f"SUM({_sql_col(m_col.name)})"
            rationale = f"Sums additive measure {m_col.name} across observed rows."
            skip_reason = unverified_measures.get(m_col.name)
            caveats = base_caveats
            if skip_reason is not None:
                caveats = _merge_caveats(caveats, _unchecked_grain_caveat(m_col, skip_reason))
            temporal_evidence, temporal_caveats = _temporal_measure_warnings(
                m_col,
                temporal_repeated_by_measure,
                unverified_temporal_measures,
                col_by_name,
            )
            evidence_list.extend(temporal_evidence)
            caveats = _merge_caveats(caveats, *temporal_caveats)
            if grain_is_unknown:
                caveats = _merge_caveats(
                    caveats,
                    f"{m_col.name} total is conditional: confirm that each row represents a disjoint observation before summing, because observation grain is unknown.",
                )
            columns = (m_col.name,)
        if _integer_sum_may_overflow(
            m_col, det_col, row_count=row_count, verified_int64_sums=verified_int64_sums,
        ):
            statement = f"{m_col.name} may exceed a signed 64-bit integer accumulator during SUM."
            evidence_list.append(Evidence(
                "integer_sum_overflow_risk", statement, {"measure": m_col.name, "accumulator_bits": 64},
            ))
            caveats = _merge_caveats(
                caveats,
                f"{statement} Use a wider exact numeric accumulator if your SQL engine supports one.",
            )
        priority_tier = 1 if named_measure else 2
        results.append(
            (
                (priority_tier, -confidence, name),
                MetricDefinition(
                    name=name,
                    label=label,
                    kind="measure_total",
                    sql=sql,
                    columns=columns,
                    confidence=confidence,
                    rationale=rationale,
                    evidence=tuple(evidence_list),
                    caveats=caveats,
                ),
            )
        )
    return results


def _infer_measure_per_entity(
    identifiers: Sequence[ColumnContext],
    additive_measures: Sequence[ColumnContext],
    col_by_name: dict[str, ColumnContext],
    *,
    grain_cols: set[str],
    grain_confidence: float,
    one_to_many_cols: set[str],
    constant_measures: frozenset[tuple[str, str]],
    entity_determinants: frozenset[tuple[str, str]],
    unverified_measures: Mapping[str, str],
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    unverified_temporal_measures: Mapping[str, Sequence[str]],
    entity_temporal_repeated_by_pair: Mapping[tuple[str, str], Sequence[TemporalMeasureFact]],
    entity_unverified_temporal: Mapping[tuple[str, str], Sequence[str]],
    entities_without_measure: Mapping[tuple[str, str], int],
    row_count: int,
    has_duplicate_rows: bool,
) -> list[_Candidate]:
    order_value_candidates = [
        (rank, m_col.name)
        for m_col in additive_measures
        if (rank := _value_measure_rank(m_col)) is not None
    ]
    primary_order_value_col = (
        sorted(order_value_candidates)[0][1] if order_value_candidates else None
    )

    results: list[_Candidate] = []
    for id_col in identifiers:
        stem, _ = _entity_stem(id_col.name)
        e_observed = _observed_count(id_col, row_count)
        repeats = id_col.statistics.distinct_count < e_observed
        in_grain = id_col.name in grain_cols
        in_hierarchy = id_col.name in one_to_many_cols
        has_name_hint = _identifier_has_name_hint(id_col)

        if stem in _ROW_KEY_STEMS and not repeats:
            continue
        if not (has_name_hint or repeats or in_hierarchy):
            continue

        for m_col in additive_measures:
            m_observed = _observed_count(m_col, row_count)
            m_slug = _measure_slug(m_col.name)
            is_aov = stem == "order" and m_col.name == primary_order_value_col
            if is_aov:
                name = "average_order_value"
                label = "Average order value"
            else:
                name = f"{m_slug}_per_{stem}"
                label = f"{m_slug.replace('_', ' ').capitalize()} per {stem.replace('_', ' ')}"

            avg_sem = (m_col.semantic.confidence + id_col.semantic.confidence) / 2.0
            min_cov = min(_coverage(m_col, row_count), _coverage(id_col, row_count))
            gen = _sample_support(min(m_observed, e_observed))
            structural = 1.0 if (repeats or in_grain or in_hierarchy) else 0.75
            confidence = round(
                min(0.98, 0.40 * avg_sem + 0.20 * min_cov + 0.20 * gen + 0.20 * structural),
                2,
            )
            evidence = [
                Evidence(
                    "additive_measure_and_entity",
                    f"Combines additive measure {m_col.name} with identifier {id_col.name} ({id_col.statistics.distinct_count:,} distinct entities)",
                    {
                        "entity_distinct_count": id_col.statistics.distinct_count,
                        "measure_observed_count": m_observed,
                        "entity_observed_count": e_observed,
                    },
                )
            ]
            if repeats:
                evidence.append(
                    Evidence(
                        "repeated_entity_observations",
                        f"{id_col.name} repeats across rows, so aggregating {m_col.name} per distinct {id_col.name} avoids row-grain distortion",
                        {
                            "distinct_count": id_col.statistics.distinct_count,
                            "observed_count": e_observed,
                        },
                    )
                )
            if in_grain:
                evidence.append(
                    Evidence(
                        "entity_at_observation_grain",
                        f"{id_col.name} participates in the inferred observation grain",
                        {"grain_confidence": grain_confidence},
                    )
                )
            if in_hierarchy:
                evidence.append(
                    Evidence(
                        "entity_hierarchy_support",
                        f"{id_col.name} participates in an observed one-to-many entity hierarchy",
                        {"distinct_count": id_col.statistics.distinct_count},
                    )
                )
            if is_aov or (m_col.name == primary_order_value_col and repeats):
                priority_tier = 0
            elif _measure_has_name_hint(m_col) and (repeats or in_hierarchy):
                priority_tier = 3
            else:
                priority_tier = 4

            det_col = _pick_measure_determinant(
                m_col,
                constant_measures,
                col_by_name,
                preferred_col=id_col.name,
                grain_cols=grain_cols,
            )
            base_caveats = _column_caveats(
                (m_col, id_col),
                includes_sum=True,
                has_duplicate_rows=has_duplicate_rows,
            )
            if det_col is not None:
                alias = _cte_alias("per", det_col.name)
                det_sql = _sql_col(det_col.name)
                m_sql = _sql_col(m_col.name)
                id_sql = _sql_col(id_col.name)
                sum_expr = _sql_per_entity_sum_numerator(m_col, "measure_value")
                if det_col.name == id_col.name:
                    sql = (
                        f"WITH {alias} AS (SELECT {det_sql}, MAX({m_sql}) AS measure_value "
                        f"FROM dataset WHERE {det_sql} IS NOT NULL GROUP BY {det_sql}) "
                        f"SELECT {sum_expr} / NULLIF(COUNT({det_sql}), 0) FROM {alias}"
                    )
                    rationale = (
                        f"Deduplicates {m_col.name} to {det_col.name} grain before computing "
                        f"per-{stem} average so repeated rows do not double-count {m_col.name}."
                    )
                    caveats = _merge_caveats(base_caveats, _dedup_caveat(m_col, det_col))
                elif (
                    (det_col.name, id_col.name) in entity_determinants
                    and det_col.statistics.missing_count == 0
                ):
                    sql = (
                        f"WITH {alias} AS (SELECT {det_sql}, MAX({id_sql}) AS entity_value, "
                        f"MAX({m_sql}) AS measure_value FROM dataset "
                        f"WHERE {det_sql} IS NOT NULL GROUP BY {det_sql}) "
                        f"SELECT {sum_expr} / NULLIF(COUNT(DISTINCT entity_value), 0) "
                        f"FROM {alias} WHERE entity_value IS NOT NULL"
                    )
                    rationale = (
                        f"Deduplicates {m_col.name} to {det_col.name} grain before dividing "
                        f"by distinct {id_col.name} entities, excluding deduplicated groups "
                        f"without a known {id_col.name} from the per-{stem} average."
                    )
                    extra_caveats = (
                        (
                            f"Deduplicated {det_col.name} groups without a known {id_col.name} "
                            f"are excluded from the {m_col.name} numerator so unassigned "
                            f"records do not inflate the per-{stem} average."
                        ),
                    )
                    caveats = _merge_caveats(
                        base_caveats,
                        _dedup_caveat(m_col, det_col),
                        *(extra_caveats if id_col.statistics.missing_count > 0 else ()),
                    )
                else:
                    sql = (
                        f"WITH {alias} AS (SELECT {det_sql}, MAX({m_sql}) AS measure_value "
                        f"FROM dataset WHERE {det_sql} IS NOT NULL GROUP BY {det_sql}) "
                        f"SELECT (SELECT {sum_expr} FROM {alias}) / "
                        f"NULLIF((SELECT COUNT(DISTINCT {id_sql}) FROM dataset), 0)"
                    )
                    rationale = (
                        f"Deduplicates {m_col.name} at {det_col.name} grain before dividing "
                        f"by distinct {id_col.name} entities."
                    )
                    caveats = _merge_caveats(
                        base_caveats,
                        _dedup_caveat(m_col, det_col, grain_mismatch_with=id_col.name),
                    )
                evidence.append(_dedup_evidence(m_col, det_col, row_count))
            else:
                id_sql = _sql_col(id_col.name)
                m_sql = _sql_col(m_col.name)
                per_entity_caveats: list[str] = []
                if id_col.statistics.missing_count > 0:
                    sum_expr = _sql_per_entity_sum_numerator(m_col, filter_col=id_sql)
                    sql = f"{sum_expr} / NULLIF(COUNT(DISTINCT {id_sql}), 0)"
                    rationale = (
                        f"Computes total {m_col.name} per distinct {id_col.name}, "
                        f"summing {m_col.name} only for rows where {id_col.name} is known "
                        f"and excluding rows where {id_col.name} is NULL."
                    )
                    per_entity_caveats.append(
                        f"Rows missing {id_col.name} are excluded from the {m_col.name} "
                        f"numerator to avoid inflating the per-{stem} average "
                        f"(even when the missing rate is below any general warning threshold)."
                    )
                else:
                    sql = f"{_sql_per_entity_sum_numerator(m_col)} / NULLIF(COUNT(DISTINCT {id_sql}), 0)"
                    rationale = (
                        f"Computes total {m_col.name} per distinct {id_col.name} "
                        "using NULLIF to avoid division by zero."
                    )
                skip_reason = unverified_measures.get(m_col.name)
                if skip_reason is not None:
                    per_entity_caveats.append(_unchecked_grain_caveat(m_col, skip_reason))
                if id_col.statistics.missing_count > 0:
                    entity_facts = entity_temporal_repeated_by_pair.get((id_col.name, m_col.name), ())
                    entity_skips = entity_unverified_temporal.get((id_col.name, m_col.name), ())
                    temporal_evidence, temporal_caveats = _temporal_measure_warnings(
                        m_col,
                        {m_col.name: entity_facts} if entity_facts else {},
                        {m_col.name: entity_skips} if entity_skips else {},
                        col_by_name,
                    )
                else:
                    temporal_evidence, temporal_caveats = _temporal_measure_warnings(
                        m_col,
                        temporal_repeated_by_measure,
                        unverified_temporal_measures,
                        col_by_name,
                    )
                evidence.extend(temporal_evidence)
                per_entity_caveats.extend(temporal_caveats)
                caveats = _merge_caveats(base_caveats, *per_entity_caveats)

            missing_entities = entities_without_measure.get((id_col.name, m_col.name))
            if missing_entities:
                caveats = _merge_caveats(
                    caveats,
                    f"The denominator counts all distinct {id_col.name} values, including "
                    f"{missing_entities:,} with no observed {m_col.name} on their rows.",
                )
            summed_row_limit = (
                min(m_observed, det_col.statistics.distinct_count)
                if det_col is not None
                else m_observed
            )
            promotion_caveat = _large_integer_promotion_caveat(
                m_col,
                observed_count=m_observed,
                summed_row_limit=summed_row_limit,
            )
            if promotion_caveat is not None:
                caveats = _merge_caveats(caveats, promotion_caveat)

            # The deduplicated branches above group by ``det_col``, so its name
            # must be advertised alongside the measure and entity columns.
            columns = _merge_columns(
                (m_col.name, id_col.name), det_col.name if det_col is not None else None
            )

            results.append(
                (
                    (priority_tier, -confidence, name),
                    MetricDefinition(
                        name=name,
                        label=label,
                        kind="measure_per_entity",
                        sql=sql,
                        columns=columns,
                        confidence=confidence,
                        rationale=rationale,
                        evidence=tuple(evidence),
                        caveats=caveats,
                    ),
                )
            )
    return results


def _infer_entity_ratios(
    relationships: Sequence[RelationshipContext],
    col_by_name: dict[str, ColumnContext],
    id_names: set[str],
    *,
    multi_parent_pairs: frozenset[tuple[str, str]],
    row_count: int,
    has_duplicate_rows: bool,
) -> list[_Candidate]:
    rel_priority = {"one_to_many": 0, "functional_dependency": 1, "approximate_mapping": 2}
    selected_rels: dict[tuple[str, str], RelationshipContext] = {}
    for rel in relationships:
        if rel.kind == "one_to_many":
            pair = (rel.source_column, rel.target_column)
        elif rel.kind == "functional_dependency" and rel.mapping_cardinality == "many_to_one":
            pair = (rel.target_column, rel.source_column)
        elif rel.kind == "approximate_mapping":
            pair = (rel.target_column, rel.source_column)
        else:
            continue
        parent_name, child_name = pair
        if parent_name not in id_names or child_name not in id_names:
            continue
        parent_col = col_by_name[parent_name]
        child_col = col_by_name[child_name]
        if rel.kind != "one_to_many" and parent_col.statistics.distinct_count >= child_col.statistics.distinct_count:
            continue
        existing = selected_rels.get(pair)
        if existing is None or rel_priority[rel.kind] < rel_priority[existing.kind]:
            selected_rels[pair] = rel

    results: list[_Candidate] = []
    for (parent_name, child_name), rel in sorted(selected_rels.items()):
        group_col = col_by_name[parent_name]
        entity_col = col_by_name[child_name]
        group_stem, _ = _entity_stem(group_col.name)
        entity_stem, _ = _entity_stem(entity_col.name)
        entity_plural = _pluralize(entity_stem)
        name = f"{entity_plural}_per_{group_stem}"
        label = f"{entity_plural.replace('_', ' ').capitalize()} per {group_stem.replace('_', ' ')}"
        avg_sem = (group_col.semantic.confidence + entity_col.semantic.confidence) / 2.0
        min_cov = min(_coverage(group_col, row_count), _coverage(entity_col, row_count))
        is_multi_parent = (
            (parent_name, child_name) in multi_parent_pairs
            or rel.violation_count > 0
            or rel.affected_groups > 0
            or (rel.kind == "one_to_many" and rel.coverage < 1.0 and rel.missing_pair_count == 0)
        )
        # missing_pair_count counts rows missing either column; only a missing parent needs the
        # filtered numerator, since a missing child is already ignored by COUNT(DISTINCT child).
        has_missing_parent = rel.missing_pair_count > 0 and group_col.statistics.missing_count > 0
        raw_confidence = 0.50 * rel.confidence + 0.30 * avg_sem + 0.20 * min_cov
        if is_multi_parent:
            raw_confidence *= rel.coverage
        confidence = round(min(0.98, raw_confidence), 2)

        evidence_list = [
            Evidence(
                "one_to_many_entity_hierarchy" if rel.kind == "one_to_many" else "entity_hierarchy_mapping",
                f"Observed mapping from {group_col.name} to {entity_col.name}",
                {
                    "relationship_kind": rel.kind,
                    "coverage": rel.coverage,
                    "relationship_confidence": rel.confidence,
                    "group_distinct_count": group_col.statistics.distinct_count,
                    "entity_distinct_count": entity_col.statistics.distinct_count,
                },
            )
        ]
        base_caveats = _column_caveats(
            (entity_col, group_col),
            includes_sum=False,
            has_duplicate_rows=has_duplicate_rows,
        )
        group_sql = _sql_col(group_col.name)
        entity_sql = _sql_col(entity_col.name)
        if is_multi_parent:
            alias = _cte_alias("per", group_col.name)
            sql = (
                f"WITH {alias} AS (SELECT {group_sql}, COUNT(DISTINCT {entity_sql}) AS entity_count "
                f"FROM dataset WHERE {group_sql} IS NOT NULL GROUP BY {group_sql}) "
                f"SELECT 1.0 * SUM(entity_count) / NULLIF(COUNT({group_sql}), 0) FROM {alias}"
            )
            rationale = (
                f"Counts distinct {entity_col.name} entities within each {group_col.name} before "
                f"averaging because some {entity_col.name} values belong to multiple {group_col.name} parents."
            )
            evidence_list.append(
                Evidence(
                    "multi_parent_entity_relationship",
                    f"Some {entity_col.name} values map to multiple {group_col.name} parents",
                    {
                        "coverage": rel.coverage,
                        "violation_count": rel.violation_count,
                        "affected_groups": rel.affected_groups,
                    },
                )
            )
            caveats = _merge_caveats(
                base_caveats,
                (
                    f"Some {entity_col.name} values belong to multiple {group_col.name} parents; "
                    f"SQL counts distinct {entity_col.name} per {group_col.name} before averaging "
                    "so shared entities are counted for each parent."
                ),
            )
        elif has_missing_parent:
            sql = (
                f"1.0 * COUNT(DISTINCT CASE WHEN {group_sql} IS NOT NULL THEN {entity_sql} END) / "
                f"NULLIF(COUNT(DISTINCT {group_sql}), 0)"
            )
            rationale = (
                f"Measures average distinct {entity_col.name} entities per distinct {group_col.name}, "
                f"excluding rows where {group_col.name} is NULL."
            )
            caveats = _merge_caveats(
                base_caveats,
                (
                    f"Rows missing {group_col.name} are excluded from the {entity_col.name} "
                    f"numerator to avoid inflating the per-{group_stem} ratio."
                ),
            )
        else:
            sql = (
                f"1.0 * COUNT(DISTINCT {entity_sql}) / "
                f"NULLIF(COUNT(DISTINCT {group_sql}), 0)"
            )
            rationale = (
                f"Measures average distinct {entity_col.name} entities per "
                f"distinct {group_col.name} based on the observed one-to-many relationship."
            )
            caveats = base_caveats

        results.append(
            (
                (2, -confidence, name),
                MetricDefinition(
                    name=name,
                    label=label,
                    kind="entity_ratio",
                    sql=sql,
                    columns=(entity_col.name, group_col.name),
                    confidence=confidence,
                    rationale=rationale,
                    evidence=tuple(evidence_list),
                    caveats=caveats,
                ),
            )
        )
    return results


def _build_measure_ratio(
    name: str,
    label: str,
    numerator: ColumnContext,
    denominator: ColumnContext,
    rationale: str,
    col_by_name: dict[str, ColumnContext],
    *,
    grain_cols: set[str],
    constant_measures: frozenset[tuple[str, str]],
    unverified_measures: Mapping[str, str],
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    unverified_temporal_measures: Mapping[str, Sequence[str]],
    row_count: int,
    has_duplicate_rows: bool,
    paired_row_count: int | None,
    verified_int64_sums: frozenset[str],
) -> _Candidate | None:
    # SQL sums include infinities even when the numeric profile excludes them.
    # An infinite denominator can otherwise turn a bad input into a plausible zero.
    if any(
        warning.code == "non_finite_measure_values"
        for col in (numerator, denominator)
        for warning in col.warnings
    ):
        return None
    confidence = _pair_measure_confidence(numerator, denominator, row_count)
    evidence_list = [
        Evidence(
            "additive_measure_ratio",
            f"Both {numerator.name} and {denominator.name} are additive measures",
            {
                "numerator_observed_count": _observed_count(numerator, row_count),
                "denominator_observed_count": _observed_count(denominator, row_count),
            },
        )
    ]
    base_caveats = _column_caveats(
        (numerator, denominator),
        includes_sum=True,
        has_duplicate_rows=has_duplicate_rows,
    )
    num_det = _pick_measure_determinant(
        numerator, constant_measures, col_by_name, grain_cols=grain_cols
    )
    den_det = _pick_measure_determinant(
        denominator, constant_measures, col_by_name, grain_cols=grain_cols
    )
    if any(
        _integer_sum_may_overflow(col, det, row_count=row_count, verified_int64_sums=verified_int64_sums)
        for col, det in ((numerator, num_det), (denominator, den_det))
    ):
        return None
    num_sql = _sql_col(numerator.name)
    den_sql = _sql_col(denominator.name)
    if num_det is None and den_det is None:
        if paired_row_count == 0:
            # No row-level evidence connects these two observed populations.
            return None
        sql = f"{_sql_sum_numerator(numerator)} / NULLIF(SUM({den_sql}), 0)"
        ratio_caveats = [
            _unchecked_grain_caveat(m_col, skip_reason)
            for m_col in (numerator, denominator)
            if (skip_reason := unverified_measures.get(m_col.name)) is not None
        ]
        for m_col in (numerator, denominator):
            t_ev, t_cav = _temporal_measure_warnings(
                m_col,
                temporal_repeated_by_measure,
                unverified_temporal_measures,
                col_by_name,
            )
            evidence_list.extend(t_ev)
            ratio_caveats.extend(t_cav)
        if paired_row_count is None:
            caveat = (
                f"Paired observation coverage for {numerator.name} and {denominator.name} "
                "was not checked; verify that the measures describe overlapping populations."
            )
            evidence_list.append(Evidence("measure_pair_coverage_unavailable", caveat))
            ratio_caveats.append(caveat)
        else:
            evidence_list.append(Evidence(
                "measure_pair_coverage",
                f"Both measures are observed together on {paired_row_count} of {row_count} rows",
                {"paired_row_count": paired_row_count, "row_count": row_count},
            ))
        caveats = _merge_caveats(base_caveats, *ratio_caveats)
    elif num_det is not None and den_det is not None and num_det.name == den_det.name:
        alias = _cte_alias("per", num_det.name)
        det_sql = _sql_col(num_det.name)
        num_sum = (
            "SUM(numerator_value)"
            if _is_float_column(numerator)
            else "1.0 * SUM(numerator_value)"
        )
        sql = (
            f"WITH {alias} AS (SELECT {det_sql}, MAX({num_sql}) AS numerator_value, "
            f"MAX({den_sql}) AS denominator_value FROM dataset "
            f"WHERE {det_sql} IS NOT NULL GROUP BY {det_sql}) "
            f"SELECT {num_sum} / NULLIF(SUM(denominator_value), 0) FROM {alias}"
        )
        evidence_list.append(_dedup_evidence(numerator, num_det, row_count))
        evidence_list.append(_dedup_evidence(denominator, den_det, row_count))
        caveats = _merge_caveats(
            base_caveats,
            _dedup_caveat(numerator, num_det),
            _dedup_caveat(denominator, den_det),
        )
    else:
        ctes: list[str] = []
        extra_caveats: list[str] = []
        if num_det is not None:
            num_alias = _cte_alias("num_per", num_det.name)
            num_det_sql = _sql_col(num_det.name)
            ctes.append(
                f"{num_alias} AS (SELECT {num_det_sql}, MAX({num_sql}) AS measure_value "
                f"FROM dataset WHERE {num_det_sql} IS NOT NULL GROUP BY {num_det_sql})"
            )
            num_select = f"(SELECT SUM(measure_value) FROM {num_alias})"
            evidence_list.append(_dedup_evidence(numerator, num_det, row_count))
            extra_caveats.append(_dedup_caveat(numerator, num_det))
        else:
            num_select = f"(SELECT SUM({num_sql}) FROM dataset)"
            num_skip = unverified_measures.get(numerator.name)
            if num_skip is not None:
                extra_caveats.append(_unchecked_grain_caveat(numerator, num_skip))
            t_ev, t_cav = _temporal_measure_warnings(
                numerator,
                temporal_repeated_by_measure,
                unverified_temporal_measures,
                col_by_name,
            )
            evidence_list.extend(t_ev)
            extra_caveats.extend(t_cav)
        if den_det is not None:
            den_alias = _cte_alias("den_per", den_det.name)
            den_det_sql = _sql_col(den_det.name)
            ctes.append(
                f"{den_alias} AS (SELECT {den_det_sql}, MAX({den_sql}) AS measure_value "
                f"FROM dataset WHERE {den_det_sql} IS NOT NULL GROUP BY {den_det_sql})"
            )
            den_select = f"(SELECT SUM(measure_value) FROM {den_alias})"
            evidence_list.append(_dedup_evidence(denominator, den_det, row_count))
            extra_caveats.append(_dedup_caveat(denominator, den_det))
        else:
            den_select = f"(SELECT SUM({den_sql}) FROM dataset)"
            den_skip = unverified_measures.get(denominator.name)
            if den_skip is not None:
                extra_caveats.append(_unchecked_grain_caveat(denominator, den_skip))
            t_ev, t_cav = _temporal_measure_warnings(
                denominator,
                temporal_repeated_by_measure,
                unverified_temporal_measures,
                col_by_name,
            )
            evidence_list.extend(t_ev)
            extra_caveats.extend(t_cav)
        float_prefix = "" if _is_float_column(numerator) else "1.0 * "
        sql = f"WITH {', '.join(ctes)} SELECT {float_prefix}{num_select} / NULLIF({den_select}, 0)"
        caveats = _merge_caveats(base_caveats, *extra_caveats)

    return (
        (0, -confidence, name),
        MetricDefinition(
            name=name,
            label=label,
            kind="measure_ratio",
            sql=sql,
            columns=_merge_columns(
                (numerator.name, denominator.name),
                num_det.name if num_det is not None else None,
                den_det.name if den_det is not None else None,
            ),
            confidence=confidence,
            rationale=rationale,
            evidence=tuple(evidence_list),
            caveats=caveats,
        ),
    )


def _infer_measure_ratios(
    additive_measures: Sequence[ColumnContext],
    col_by_name: dict[str, ColumnContext],
    *,
    grain_cols: set[str],
    constant_measures: frozenset[tuple[str, str]],
    unverified_measures: Mapping[str, str],
    temporal_repeated_by_measure: Mapping[str, Sequence[TemporalMeasureFact]],
    unverified_temporal_measures: Mapping[str, Sequence[str]],
    row_count: int,
    has_duplicate_rows: bool,
    paired_row_counts: Mapping[frozenset[str], int],
    verified_int64_sums: frozenset[str],
) -> list[_Candidate]:
    revenue_cols = sorted(
        (
            col
            for col in additive_measures
            if any(token in column_name_words(col.name) for token in _REVENUE_TOKENS)
        ),
        key=lambda col: (
            0 if "revenue" in column_name_words(col.name) else 1,
            -col.semantic.confidence,
            col.name,
        ),
    )
    if not revenue_cols:
        return []

    rev_col = revenue_cols[0]
    rev_token = "revenue" if "revenue" in column_name_words(rev_col.name) else "sales"
    results: list[_Candidate | None] = []

    profit_cols = sorted(
        (col for col in additive_measures if "profit" in column_name_words(col.name)),
        key=lambda col: (-col.semantic.confidence, col.name),
    )
    if profit_cols and profit_cols[0].name != rev_col.name:
        prof_col = profit_cols[0]
        results.append(
            _build_measure_ratio(
                "profit_margin",
                "Profit margin",
                prof_col,
                rev_col,
                (
                    f"Computes aggregate {prof_col.name} over aggregate {rev_col.name} "
                    "rather than averaging row-level margins."
                ),
                col_by_name,
                grain_cols=grain_cols,
                constant_measures=constant_measures,
                unverified_measures=unverified_measures,
                temporal_repeated_by_measure=temporal_repeated_by_measure,
                unverified_temporal_measures=unverified_temporal_measures,
                row_count=row_count,
                has_duplicate_rows=has_duplicate_rows,
                paired_row_count=paired_row_counts.get(frozenset((prof_col.name, rev_col.name))),
                verified_int64_sums=verified_int64_sums,
            )
        )

    quantity_cols = sorted(
        (
            col
            for col in additive_measures
            if not _QUANTITY_TOKENS.isdisjoint(column_name_words(col.name))
        ),
        key=lambda col: (-col.semantic.confidence, col.name),
    )
    if quantity_cols and quantity_cols[0].name != rev_col.name:
        qty_col = quantity_cols[0]
        results.append(
            _build_measure_ratio(
                f"{rev_token}_per_unit",
                f"{rev_token.capitalize()} per unit",
                rev_col,
                qty_col,
                (
                    f"Computes aggregate {rev_col.name} per summed unit of {qty_col.name} "
                    "using NULLIF to avoid division by zero."
                ),
                col_by_name,
                grain_cols=grain_cols,
                constant_measures=constant_measures,
                unverified_measures=unverified_measures,
                temporal_repeated_by_measure=temporal_repeated_by_measure,
                unverified_temporal_measures=unverified_temporal_measures,
                row_count=row_count,
                has_duplicate_rows=has_duplicate_rows,
                paired_row_count=paired_row_counts.get(frozenset((rev_col.name, qty_col.name))),
                verified_int64_sums=verified_int64_sums,
            )
        )

    return [candidate for candidate in results if candidate is not None]


def _declared_count_ratios(
    relationships: Sequence[RelationshipContext],
    additive_measures: Sequence[ColumnContext],
    constant_measures: frozenset[tuple[str, str]],
) -> list[_Candidate]:
    by_name = {col.name: col for col in additive_measures}
    repeated_measures = {measure for _, measure in constant_measures}
    results: list[_Candidate] = []
    for relation in relationships:
        if relation.kind != "count_ratio":
            continue
        numerator = by_name.get(relation.source_column)
        denominator = by_name.get(relation.target_column)
        if numerator is None or denominator is None:
            continue
        if numerator.name in repeated_measures or denominator.name in repeated_measures:
            continue
        details = relation.evidence[0].details
        grain = ", ".join(details["grain"])
        units = f"{details['numerator_unit']} per {details['denominator_unit']}"
        name = f"{_measure_slug(numerator.name)}_per_{_measure_slug(denominator.name)}"
        results.append(((0, -relation.confidence, name), MetricDefinition(
            name=name,
            label=units,
            kind="measure_ratio",
            sql=f"{_sql_sum_numerator(numerator)} / NULLIF(SUM({_sql_col(denominator.name)}), 0)",
            columns=(numerator.name, denominator.name),
            confidence=relation.confidence,
            rationale=f"Ratio of totals ({units}) across disjoint observations identified by {grain}.",
            evidence=relation.evidence,
            caveats=("Use comparable, non-overlapping observations with both counts present. A zero denominator total returns NULL.",),
        )))
    return results


def _add_temporal_skip_reason(
    mapping: dict[Any, list[str]],
    key: Any,
    reason: str,
) -> None:
    reasons = mapping.setdefault(key, [])
    if reason not in reasons:
        reasons.append(reason)


def _resolve_entity_grain_maps(
    identifiers: Sequence[ColumnContext],
    additive_measures: Sequence[ColumnContext],
    relationships: Sequence[RelationshipContext],
    row_count: int,
    entity_constant_measures: frozenset[tuple[str, str]],
    entity_determinants: frozenset[tuple[str, str]],
) -> tuple[frozenset[tuple[str, str]], frozenset[tuple[str, str]]]:
    id_names = {col.name for col in identifiers}
    repeating_id_names = {
        col.name
        for col in identifiers
        if col.statistics.distinct_count < _observed_count(col, row_count)
    }
    measure_names = {col.name for col in additive_measures}
    effective_constant_measures = set(entity_constant_measures)
    effective_determinants = set(entity_determinants)
    for rel in relationships:
        if (
            rel.kind == "functional_dependency"
            and rel.coverage == 1.0
            and rel.violation_count == 0
            and rel.missing_pair_count == 0
        ):
            if rel.source_column in repeating_id_names and rel.target_column in measure_names:
                effective_constant_measures.add((rel.source_column, rel.target_column))
            if rel.source_column in id_names and rel.target_column in id_names:
                effective_determinants.add((rel.source_column, rel.target_column))
        elif (
            rel.kind == "one_to_many"
            and rel.coverage == 1.0
            and rel.missing_pair_count == 0
            and rel.source_column in id_names
            and rel.target_column in id_names
        ):
            effective_determinants.add((rel.target_column, rel.source_column))
    return frozenset(effective_constant_measures), frozenset(effective_determinants)


def _resolve_temporal_grain_inputs(
    columns: Sequence[ColumnContext],
    identifiers: Sequence[ColumnContext],
    additive_measures: Sequence[ColumnContext],
    row_count: int,
    *,
    metric_grain_skip_reason: str | None,
    temporal_repeated_measures: Sequence[TemporalMeasureFact],
    unchecked_temporal_measures: Sequence[tuple[str, str]],
    entity_temporal_repeated_measures: Sequence[EntityTemporalMeasureFact],
    entity_unchecked_temporal_measures: Sequence[tuple[str, str, str]],
    has_unsupported_repeating_temporal: bool,
) -> tuple[
    dict[str, list[TemporalMeasureFact]],
    dict[str, list[str]],
    dict[tuple[str, str], list[TemporalMeasureFact]],
    dict[tuple[str, str], list[str]],
]:
    repeating_temporal_names = {
        col.name
        for col in columns
        if col.semantic.role == "temporal"
        and col.statistics.distinct_count >= 1
        and col.statistics.distinct_count < _observed_count(col, row_count)
    }
    unverified_temporal_measures: dict[str, list[str]] = {}
    for measure_name, reason in unchecked_temporal_measures:
        _add_temporal_skip_reason(unverified_temporal_measures, measure_name, reason)

    has_repeating_temporals = bool(repeating_temporal_names) or has_unsupported_repeating_temporal
    if metric_grain_skip_reason is not None and has_repeating_temporals:
        for col in additive_measures:
            _add_temporal_skip_reason(unverified_temporal_measures, col.name, metric_grain_skip_reason)
    if has_unsupported_repeating_temporal:
        for col in additive_measures:
            _add_temporal_skip_reason(unverified_temporal_measures, col.name, "unsupported")

    temporal_repeated_by_measure: dict[str, list[TemporalMeasureFact]] = {}
    for fact in temporal_repeated_measures:
        temporal_repeated_by_measure.setdefault(fact.measure_column, []).append(fact)

    entity_temporal_repeated_by_pair: dict[tuple[str, str], list[TemporalMeasureFact]] = {}
    for ef in entity_temporal_repeated_measures:
        entity_temporal_repeated_by_pair.setdefault(
            (ef.entity_column, ef.measure_column), []
        ).append(
            TemporalMeasureFact(
                temporal_column=ef.temporal_column,
                measure_column=ef.measure_column,
                paired_count=ef.paired_count,
                measure_observed_count=ef.measure_observed_count,
                constant_timestamp_count=ef.constant_timestamp_count,
                conflicting_timestamp_count=ef.conflicting_timestamp_count,
                temporal_distinct_count=ef.temporal_distinct_count,
            )
        )
    entity_unverified_temporal: dict[tuple[str, str], list[str]] = {}
    for entity, measure, reason in entity_unchecked_temporal_measures:
        _add_temporal_skip_reason(entity_unverified_temporal, (entity, measure), reason)
    if metric_grain_skip_reason is not None and has_repeating_temporals:
        for id_col in identifiers:
            if id_col.statistics.missing_count > 0:
                for col in additive_measures:
                    _add_temporal_skip_reason(
                        entity_unverified_temporal, (id_col.name, col.name), metric_grain_skip_reason
                    )
    if has_unsupported_repeating_temporal:
        for id_col in identifiers:
            if id_col.statistics.missing_count > 0:
                for col in additive_measures:
                    _add_temporal_skip_reason(entity_unverified_temporal, (id_col.name, col.name), "unsupported")

    return (
        temporal_repeated_by_measure,
        unverified_temporal_measures,
        entity_temporal_repeated_by_pair,
        entity_unverified_temporal,
    )


def annotate_temporal_sum_recommendations(
    all_columns: Sequence[ColumnContext],
    exact_columns: Sequence[ColumnContext],
    *,
    grain: GrainContext | None = None,
    relationships: tuple[RelationshipContext, ...] = (),
    row_count: int = 0,
    entity_constant_measures: frozenset[tuple[str, str]] = frozenset(),
    entity_determinants: frozenset[tuple[str, str]] = frozenset(),
    metric_grain_skip_reason: str | None = None,
    temporal_repeated_measures: Sequence[TemporalMeasureFact] = (),
    unchecked_temporal_measures: Sequence[tuple[str, str]] = (),
    has_unsupported_repeating_temporal: bool = False,
) -> tuple[ColumnContext, ...]:
    """Attach temporal grain ambiguity/skip evidence onto column-level SUM recommendations."""
    if row_count <= 0 or not exact_columns:
        return tuple(all_columns)
    col_by_name = {col.name: col for col in exact_columns}
    grain_cols = set(grain.columns) if grain and grain.status == "estimated" else set()
    identifiers = [
        col
        for col in exact_columns
        if col.semantic.role == "identifier"
        and col.statistics.distinct_count >= 2
        and _observed_count(col, row_count) > 0
    ]
    additive_measures = [
        col for col in exact_columns if is_additive_measure(col) and _observed_count(col, row_count) > 0
    ]
    if not additive_measures:
        return tuple(all_columns)
    frozen_constant_measures, _ = _resolve_entity_grain_maps(
        identifiers,
        additive_measures,
        relationships,
        row_count,
        entity_constant_measures,
        entity_determinants,
    )
    temporal_repeated_by_measure, unverified_temporal_measures, _, _ = _resolve_temporal_grain_inputs(
        exact_columns,
        identifiers,
        additive_measures,
        row_count,
        metric_grain_skip_reason=metric_grain_skip_reason,
        temporal_repeated_measures=temporal_repeated_measures,
        unchecked_temporal_measures=unchecked_temporal_measures,
        entity_temporal_repeated_measures=(),
        entity_unchecked_temporal_measures=(),
        has_unsupported_repeating_temporal=has_unsupported_repeating_temporal,
    )
    if not temporal_repeated_by_measure and not unverified_temporal_measures:
        return tuple(all_columns)

    active_by_name = {col.name: col for col in additive_measures}
    updated: list[ColumnContext] = []
    for col in all_columns:
        m_col = active_by_name.get(col.name)
        if m_col is None or (
            _pick_measure_determinant(
                m_col, frozen_constant_measures, col_by_name, grain_cols=grain_cols
            )
            is not None
        ):
            updated.append(col)
            continue
        matches = _select_temporal_ambiguity(m_col, temporal_repeated_by_measure, col_by_name)
        skip_reasons = unverified_temporal_measures.get(m_col.name, ())
        if not matches and not skip_reasons:
            updated.append(col)
            continue
        extra_evidence: list[Evidence] = []
        if matches:
            extra_evidence.append(_temporal_ambiguity_evidence(m_col, matches))
        for skip_reason in skip_reasons:
            extra_evidence.append(
                Evidence(
                    "temporal_grain_unchecked",
                    _unchecked_temporal_grain_caveat(m_col, skip_reason),
                    {"reason": skip_reason},
                )
            )
        new_recs = tuple(
            replace(rec, evidence=(*rec.evidence, *extra_evidence))
            if rec.operation == "SUM" and rec.disposition == "recommended"
            else rec
            for rec in col.recommendations
        )
        updated.append(replace(col, recommendations=new_recs))
    return tuple(updated)


def infer_metrics(
    columns: Sequence[ColumnContext],
    *,
    grain: GrainContext | None = None,
    relationships: tuple[RelationshipContext, ...] = (),
    row_count: int = 0,
    has_duplicate_rows: bool = False,
    entity_constant_measures: frozenset[tuple[str, str]] = frozenset(),
    entity_determinants: frozenset[tuple[str, str]] = frozenset(),
    multi_parent_pairs: frozenset[tuple[str, str]] = frozenset(),
    partially_covered_measures: frozenset[str] = frozenset(),
    metric_grain_skip_reason: str | None = None,
    unchecked_measures: Sequence[tuple[str, str]] = (),
    has_unsupported_repeating_id: bool = False,
    measure_pair_counts: Sequence[tuple[str, str, int]] = (),
    entities_without_measure: Sequence[tuple[str, str, int]] = (),
    verified_int64_sums: frozenset[str] = frozenset(),
    temporal_repeated_measures: Sequence[TemporalMeasureFact] = (),
    unchecked_temporal_measures: Sequence[tuple[str, str]] = (),
    entity_temporal_repeated_measures: Sequence[EntityTemporalMeasureFact] = (),
    entity_unchecked_temporal_measures: Sequence[tuple[str, str, str]] = (),
    has_unsupported_repeating_temporal: bool = False,
) -> tuple[MetricDefinition, ...]:
    """Infer conservative, evidence-backed analytical metric definitions.

    Metrics are derived strictly from already-computed column roles,
    recommendations, cardinality, grain, and within-frame relationships.
    """
    if row_count <= 0 or not columns:
        return ()

    col_by_name = {col.name: col for col in columns}
    grain_cols = set(grain.columns) if grain and grain.status == "estimated" else set()
    grain_confidence = grain.confidence if grain else 0.0
    one_to_many_rels = [
        rel
        for rel in relationships
        if rel.kind == "one_to_many"
        and rel.source_column in col_by_name
        and rel.target_column in col_by_name
    ]
    one_to_many_cols = {
        name for rel in one_to_many_rels for name in (rel.source_column, rel.target_column)
    }

    identifiers = [
        col
        for col in columns
        if col.semantic.role == "identifier"
        and col.statistics.distinct_count >= 2
        and _observed_count(col, row_count) > 0
    ]
    additive_measures = [
        col for col in columns if is_additive_measure(col) and _observed_count(col, row_count) > 0
    ]
    if not identifiers and not additive_measures:
        return ()

    id_names = {col.name for col in identifiers}
    repeating_id_names = {
        col.name
        for col in identifiers
        if col.statistics.distinct_count < _observed_count(col, row_count)
    }
    unknown_grain = grain is None or grain.status == "undetermined"
    frozen_constant_measures, frozen_determinants = _resolve_entity_grain_maps(
        identifiers,
        additive_measures,
        relationships,
        row_count,
        entity_constant_measures,
        entity_determinants,
    )
    fully_covered_measures = {measure for _, measure in frozen_constant_measures}
    ambiguous_measures = partially_covered_measures - fully_covered_measures
    additive_measures = [col for col in additive_measures if col.name not in ambiguous_measures]
    unverified_measures: dict[str, str] = dict(unchecked_measures)
    has_repeating_ids = bool(repeating_id_names) or has_unsupported_repeating_id
    if metric_grain_skip_reason is not None and has_repeating_ids:
        for col in additive_measures:
            unverified_measures.setdefault(col.name, metric_grain_skip_reason)
    elif has_unsupported_repeating_id:
        for col in additive_measures:
            unverified_measures.setdefault(col.name, "unsupported")

    (
        temporal_repeated_by_measure,
        unverified_temporal_measures,
        entity_temporal_repeated_by_pair,
        entity_unverified_temporal,
    ) = _resolve_temporal_grain_inputs(
        columns,
        identifiers,
        additive_measures,
        row_count,
        metric_grain_skip_reason=metric_grain_skip_reason,
        temporal_repeated_measures=temporal_repeated_measures,
        unchecked_temporal_measures=unchecked_temporal_measures,
        entity_temporal_repeated_measures=entity_temporal_repeated_measures,
        entity_unchecked_temporal_measures=entity_unchecked_temporal_measures,
        has_unsupported_repeating_temporal=has_unsupported_repeating_temporal,
    )

    declared_ratios = _declared_count_ratios(
        relationships, additive_measures, frozen_constant_measures,
    )
    declared_pairs = {metric.columns for _, metric in declared_ratios}
    candidates: list[_Candidate] = [
        *declared_ratios,
        *_infer_entity_counts(
            identifiers,
            grain_cols=grain_cols,
            grain_confidence=grain_confidence,
            one_to_many_cols=one_to_many_cols,
            row_count=row_count,
            has_duplicate_rows=has_duplicate_rows,
        ),
        *_infer_measure_totals(
            additive_measures,
            col_by_name,
            grain_cols=grain_cols,
            constant_measures=frozen_constant_measures,
            unverified_measures=unverified_measures,
            temporal_repeated_by_measure=temporal_repeated_by_measure,
            unverified_temporal_measures=unverified_temporal_measures,
            grain_is_unknown=unknown_grain,
            row_count=row_count,
            has_duplicate_rows=has_duplicate_rows,
            verified_int64_sums=verified_int64_sums,
        ),
        *_infer_measure_per_entity(
            identifiers,
            additive_measures,
            col_by_name,
            grain_cols=grain_cols,
            grain_confidence=grain_confidence,
            one_to_many_cols=one_to_many_cols,
            constant_measures=frozen_constant_measures,
            entity_determinants=frozen_determinants,
            unverified_measures=unverified_measures,
            temporal_repeated_by_measure=temporal_repeated_by_measure,
            unverified_temporal_measures=unverified_temporal_measures,
            entity_temporal_repeated_by_pair=entity_temporal_repeated_by_pair,
            entity_unverified_temporal=entity_unverified_temporal,
            entities_without_measure={
                (entity, measure): count for entity, measure, count in entities_without_measure
            },
            row_count=row_count,
            has_duplicate_rows=has_duplicate_rows,
        ),
        *_infer_entity_ratios(
            relationships,
            col_by_name,
            id_names,
            multi_parent_pairs=multi_parent_pairs,
            row_count=row_count,
            has_duplicate_rows=has_duplicate_rows,
        ),
        *(candidate for candidate in _infer_measure_ratios(
            additive_measures,
            col_by_name,
            grain_cols=grain_cols,
            constant_measures=frozen_constant_measures,
            unverified_measures=unverified_measures,
            temporal_repeated_by_measure=temporal_repeated_by_measure,
            unverified_temporal_measures=unverified_temporal_measures,
            row_count=row_count,
            has_duplicate_rows=has_duplicate_rows,
            paired_row_counts={frozenset((left, right)): count for left, right, count in measure_pair_counts},
            verified_int64_sums=verified_int64_sums,
        ) if candidate[1].columns[:2] not in declared_pairs),
    ]
    if not candidates:
        return ()

    candidates.sort(key=lambda item: (item[0][0], item[0][1], item[0][2], item[1].columns))
    selected = [metric for _, metric in candidates[:_MAX_METRICS]]
    selected.sort(key=lambda m: (_KIND_ORDER.get(m.kind, 99), -m.confidence, m.name, m.columns))

    seen_names: set[str] = set()
    finalized: list[MetricDefinition] = []
    for metric in selected:
        unique = _unique_name(metric.name, seen_names)
        if unique != metric.name:
            metric = MetricDefinition(
                name=unique,
                label=metric.label,
                kind=metric.kind,
                sql=metric.sql,
                columns=metric.columns,
                confidence=metric.confidence,
                rationale=metric.rationale,
                evidence=metric.evidence,
                caveats=metric.caveats,
            )
        finalized.append(metric)
    return tuple(finalized)
