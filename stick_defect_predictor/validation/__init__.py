"""검증 계층 — Leave-One-Out 검증과 소표본 지표.

표본이 10 건뿐이므로, 이 패키지의 목적은 '좋은 점수를 내는 것'이 아니라
**점수를 정직하게 해석하는 것**이다. 정확도와 함께 정확 검정 p-값·MCC·AUC 를 내고,
오분류 건마다 원인을 함께 보고한다.
"""

from .loo import Fold, LooResult, calibrate_threshold, layer1_loo_scores, restrict_ruleset, run_loo
from .metrics import (Confusion, accuracy_p_value, auc_p_value,
                      chance_accuracy_distribution, confusion_from, roc_auc)
from .report import ValidationRun, format_validation_report, run_validation, save_loo_plot

__all__ = [
    "Fold", "LooResult", "calibrate_threshold", "layer1_loo_scores", "restrict_ruleset", "run_loo",
    "Confusion", "accuracy_p_value", "auc_p_value", "chance_accuracy_distribution",
    "confusion_from", "roc_auc",
    "ValidationRun", "format_validation_report", "run_validation", "save_loo_plot",
]
