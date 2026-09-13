"""Leave-One-Out 검증 엔진.

절차
----
10 건 중 1 건을 빼고 나머지 9 건으로 **캘리브레이션**한 뒤, 뺀 건의 핀홀 유무를 예측한다.
이를 10 번 반복해 혼동행렬을 만든다.

무엇이 캘리브레이션되는가
-------------------------
물리 모델(Layer 2)에는 데이터로 학습되는 부분이 **없다**. β_eff·열전달·고화는 전부
물성과 보존법칙에서 나온다. 따라서 폴드마다 조정되는 것은 오직

* 핀홀 '발생'으로 볼 **공극 부피비 임계값**, 그리고
* 포화형 차단 계수를 쓸 때의 **특성 시간 τ**

뿐이다. 이 둘만 9 건에서 고르고 뺀 1 건에 적용한다.

규칙 계층(Layer 1)의 누출 처리
------------------------------
규칙은 10 건 전부를 보고 사람이 쓴 것이므로 그대로 LOO 하면 정직하지 않다.
대신 각 폴드에서 **근거 L/T 가 뺀 건 하나뿐인 규칙을 끈다** — 그 규칙은 뺀 건이
없었다면 애초에 쓸 수 없었을 규칙이기 때문이다. 근거가 여러 건인 규칙은 남긴다.
완전한 재도출은 아니지만, 누출을 무시하는 것보다는 실상에 가깝다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..data.schema import Dataset, DefectType
from ..rules.engine import RuleEngine
from ..rules.ruleset import RiskLevel, RuleSet
from .metrics import Confusion, accuracy_p_value, auc_p_value, confusion_from, roc_auc

__all__ = ["Fold", "LooResult", "calibrate_threshold", "run_loo",
           "layer1_loo_scores", "restrict_ruleset"]


@dataclass(frozen=True)
class Fold:
    """LOO 1 폴드."""

    held_out: str
    score: float
    threshold: float
    predicted: bool
    actual: bool
    note: str = ""

    @property
    def correct(self) -> bool:
        """예측이 맞았는가."""
        return self.predicted == self.actual

    @property
    def kind(self) -> str:
        """오분류 유형 ('TP' / 'FP' / 'FN' / 'TN')."""
        if self.predicted and self.actual:
            return "TP"
        if self.predicted and not self.actual:
            return "FP"
        if not self.predicted and self.actual:
            return "FN"
        return "TN"


@dataclass(frozen=True)
class LooResult:
    """LOO 전체 결과."""

    model: str
    folds: Tuple[Fold, ...]
    score_name: str
    notes: Tuple[str, ...] = field(default_factory=tuple)
    #: matplotlib 축 라벨용 영문 약칭. 오프라인 실행이라 한글 폰트를 동봉하지 않으므로
    #: 그림에는 영문만 쓴다 (본문 보고서는 한글 그대로).
    short_name: str = "model"

    @property
    def confusion(self) -> Confusion:
        """혼동행렬."""
        return confusion_from([f.predicted for f in self.folds],
                              [f.actual for f in self.folds])

    @property
    def accuracy_p(self) -> float:
        """정확도의 정확 검정 p-값."""
        return accuracy_p_value(self.confusion)

    @property
    def auc(self) -> Optional[float]:
        """점수 자체의 순위 판별력 (임계값 무관)."""
        return roc_auc([f.score for f in self.folds], [f.actual for f in self.folds])

    @property
    def auc_p(self) -> Optional[float]:
        """AUC 의 순열 p-값."""
        return auc_p_value([f.score for f in self.folds], [f.actual for f in self.folds])

    def errors(self) -> List[Fold]:
        """틀린 폴드들."""
        return [f for f in self.folds if not f.correct]


def calibrate_threshold(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """학습 폴드에서 임계값을 고른다.

    후보는 관측된 점수들의 중점이다. 정확도를 최대화하되, 동률이면 Youden J
    (민감도+특이도−1) 가 큰 쪽, 그래도 동률이면 점수 분포의 중앙에 가까운 쪽을 택한다.
    임계값이 자료 끝단에 붙어 한쪽으로 몰아 찍는 일을 줄이기 위함이다.

    Parameters
    ----------
    scores, labels:
        학습 폴드의 점수와 실제 라벨.

    Returns
    -------
    float
        임계값. 이 값 **이상**이면 양성으로 예측한다.
    """
    if not scores:
        return 0.0
    uniq = sorted(set(scores))
    candidates = [uniq[0] - 1e-9] + [(a + b) / 2 for a, b in zip(uniq, uniq[1:])] + [uniq[-1] + 1e-9]
    mid = (min(scores) + max(scores)) / 2
    best: Optional[Tuple[float, float, float, float]] = None
    for t in candidates:
        pred = [s >= t for s in scores]
        c = confusion_from(pred, labels)
        sens = c.recall if c.recall is not None else 0.0
        spec = (c.tn / (c.tn + c.fp)) if (c.tn + c.fp) else 0.0
        key = (c.accuracy, sens + spec - 1.0, -abs(t - mid))
        if best is None or key > best[:3]:
            best = (*key, t)
    return best[3]


def run_loo(scores: Dict[str, float], labels: Dict[str, bool], model: str,
            score_name: str, notes: Sequence[str] = (),
            per_fold_scores: Optional[Dict[str, Dict[str, float]]] = None) -> LooResult:
    """Leave-One-Out 을 수행한다.

    Parameters
    ----------
    scores:
        ``{L/T 키: 점수}``. 점수가 클수록 핀홀 발생 쪽.
    labels:
        ``{L/T 키: 실제 핀홀 발생 여부}``.
    model:
        모델 이름 (보고서 표기용).
    score_name:
        점수의 이름·단위.
    notes:
        보고서에 함께 실을 주석.
    per_fold_scores:
        폴드마다 점수가 달라지는 모델용. ``{뺀 건 키: {키: 점수}}``.
        Layer 1 처럼 폴드별로 규칙을 끄는 경우에 쓴다. 생략하면 ``scores`` 를 공통 사용.

    Returns
    -------
    LooResult
    """
    keys = list(scores)
    folds: List[Fold] = []
    for held in keys:
        table = (per_fold_scores or {}).get(held, scores)
        train_keys = [k for k in keys if k != held]
        thr = calibrate_threshold([table[k] for k in train_keys],
                                  [labels[k] for k in train_keys])
        s = table[held]
        folds.append(Fold(held_out=held, score=s, threshold=thr,
                          predicted=s >= thr, actual=labels[held]))
    return LooResult(model=model, folds=tuple(folds), score_name=score_name,
                     notes=tuple(notes))


# ---------------------------------------------------------------------------
# Layer 1 — 누출 인지 LOO
# ---------------------------------------------------------------------------


def restrict_ruleset(ruleset: RuleSet, held_out: str, dataset: Dataset) -> RuleSet:
    """뺀 건이 **유일한 근거**인 규칙을 제거한 규칙셋을 만든다.

    그런 규칙은 뺀 건이 없었다면 애초에 작성될 수 없었으므로, LOO 에서 살려 두면
    답을 미리 보여주는 셈이 된다. 근거가 여러 건인 규칙은 다른 건들로도 도출
    가능하므로 남긴다.

    Parameters
    ----------
    ruleset:
        원본 규칙셋.
    held_out:
        빼는 L/T 키.
    dataset:
        L/T 번호 표기 차이를 흡수하기 위한 데이터셋 (예: '2026-0005 (2차)' ↔ '2026-0005').

    Returns
    -------
    RuleSet
        규칙이 제거된 새 규칙셋.
    """
    rec = dataset.by_lt(held_out)
    aliases = {rec.lt_no, rec.key}
    kept = tuple(r for r in ruleset.rules if set(r.evidence_lt) - aliases)
    return RuleSet(version=ruleset.version, rules=kept, aggregation=ruleset.aggregation,
                   metadata=ruleset.metadata, source_path=ruleset.source_path)


def layer1_loo_scores(dataset: Dataset, ruleset: RuleSet,
                      defect: DefectType = DefectType.PINHOLE
                      ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], List[str]]:
    """Layer 1 위험도를 점수(Low=1, Mid=2, High=3)로 바꾸고 폴드별 표를 만든다.

    Returns
    -------
    (기본 점수표, 폴드별 점수표, 제거된 규칙 기록)
    """
    base_engine = RuleEngine(ruleset)
    base = {r.key: float(base_engine.diagnose_record(r).level(defect).rank) for r in dataset}

    per_fold: Dict[str, Dict[str, float]] = {}
    removed_log: List[str] = []
    for held in base:
        restricted = restrict_ruleset(ruleset, held, dataset)
        dropped = sorted({r.id for r in ruleset.rules} - {r.id for r in restricted.rules})
        if dropped:
            removed_log.append(f"{held} 폴드: 규칙 {', '.join(dropped)} 제거 (근거가 이 건뿐)")
        engine = RuleEngine(restricted)
        per_fold[held] = {r.key: float(engine.diagnose_record(r).level(defect).rank)
                          for r in dataset}
    return base, per_fold, removed_log
