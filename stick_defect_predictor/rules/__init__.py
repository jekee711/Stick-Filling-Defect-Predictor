"""Layer 1 — 규칙 기반 결함 위험 진단.

규칙은 코드가 아니라 :data:`~stick_defect_predictor.rules.ruleset.DEFAULT_RULES_PATH`
의 ``rules.yaml`` 에 선언형으로 들어 있다. 데이터가 늘면 규칙만 고친다.
"""

from .engine import DefectRisk, Diagnosis, RuleEngine, RuleHit
from .features import FEATURE_DOCS, EXCLUDED_FEATURES, features_from_record
from .ruleset import (
    DEFAULT_RULES_PATH, EvidenceStrength, RiskLevel, Rule, RuleKind,
    RuleSet, RuleSetError, load_ruleset,
)
from .similarity import SimilarCase, SimilarityIndex

__all__ = [
    "DefectRisk", "Diagnosis", "RuleEngine", "RuleHit",
    "FEATURE_DOCS", "EXCLUDED_FEATURES", "features_from_record",
    "DEFAULT_RULES_PATH", "EvidenceStrength", "RiskLevel", "Rule", "RuleKind",
    "RuleSet", "RuleSetError", "load_ruleset",
    "SimilarCase", "SimilarityIndex",
]
