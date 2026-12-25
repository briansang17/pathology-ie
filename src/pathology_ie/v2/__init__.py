"""Pathology IE v2: snap-to-exact-span, boilerplate suppression, TNM R/L/V/Pn support, and 3-tier routing."""

from .agent_v2 import run_v2_document, V2Result
from .review_v2 import run_review_v2
from .verification_v2 import validate_all_fields_v2, verify_field_v2

__all__ = [
    "V2Result",
    "run_v2_document",
    "run_review_v2",
    "validate_all_fields_v2",
    "verify_field_v2",
]
