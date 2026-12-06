"""Brief, evidence-qualified labels for numeric semantic types."""

from ..models.evidence import SemanticContext


def describe_semantic_type(semantic: SemanticContext) -> str:
    codes = {item.code for item in semantic.semantic_type_evidence}
    if semantic.semantic_type:
        basis = (
            "declared" if "semantic_type_declared" in codes else
            "name hint" if "semantic_type_name_hint" in codes else
            "basis not recorded"
        )
        return f"semantic type: {semantic.semantic_type.replace('_', ' ')} ({basis})"
    reasons = {
        "semantic_type_conflict": "conflicting signals",
        "semantic_type_unsupported": "unsupported declaration",
        "semantic_type_incompatible": "incompatible values",
        "semantic_type_insufficient": "insufficient data",
    }
    for code, reason in reasons.items():
        if code in codes:
            return f"semantic type unresolved ({reason})"
    return ""
