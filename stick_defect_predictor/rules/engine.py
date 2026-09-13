"""Layer 1 — 규칙 기반 결함 위험 진단 엔진.

입력(제형·공정·용기 특징)에 규칙셋을 적용해 결함 5 종별 위험도를 산출한다.
출력에는 **반드시** 적용된 규칙 ID, 조건 충족 근거(값 수준), 근거 L/T 번호,
그리고 그 규칙의 한계(caveat)가 함께 실린다.

집계 규칙
---------
1. 발동한 ``risk`` 규칙들의 severity 최댓값을 취한다.
2. 하나도 발동하지 않으면 :attr:`Aggregation.default_level` (기본 Low).
3. 발동한 ``mitigation`` 규칙의 ``steps`` 합만큼 단계를 낮춘다 (Low 에서 멈춤).
4. :attr:`Aggregation.mid_to_high_count` 가 설정된 경우에만 Mid 다수 → High 승급.
5. ``info`` 규칙은 위험도에 영향을 주지 않고 소견으로만 실린다.

이 엔진은 FastAPI·pandas 에 의존하지 않으므로 CLI·검증 스크립트에서 단독으로 쓸 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..data.schema import DefectType, TrialRecord
from .conditions import evaluate
from .features import features_from_record
from .ruleset import Rule, RuleKind, RuleSet, RiskLevel, load_ruleset

__all__ = ["RuleHit", "DefectRisk", "Diagnosis", "RuleEngine"]


@dataclass(frozen=True)
class RuleHit:
    """발동한 규칙 1 건과 그 근거."""

    rule: Rule
    trace: tuple[str, ...]     #: 조건 충족을 만든 리프 비교식들 (값 포함)

    @property
    def id(self) -> str:
        """규칙 ID."""
        return self.rule.id

    def explain(self) -> str:
        """한 줄 요약 근거."""
        return (f"[{self.rule.id}] {self.rule.name} — 조건: {' AND '.join(self.trace)} "
                f"| 근거 LT: {self.rule.evidence_label}")


@dataclass(frozen=True)
class DefectRisk:
    """결함 1 종의 위험도 판정 결과."""

    defect: DefectType
    level: RiskLevel
    base_level: RiskLevel                     #: 완화 적용 전 수준
    hits: tuple[RuleHit, ...]                 #: 발동한 risk 규칙
    mitigations: tuple[RuleHit, ...]          #: 발동한 mitigation 규칙
    notes: tuple[RuleHit, ...]                #: 발동한 info 규칙
    evaluated: int                            #: 평가한 규칙 수
    escalated: bool = False                   #: Mid 다수 → High 승급 여부

    @property
    def evidence_lt(self) -> List[str]:
        """판정에 기여한 모든 근거 L/T 번호 (중복 제거, 순서 유지)."""
        out: List[str] = []
        for h in self.hits + self.mitigations:
            for lt in h.rule.evidence_lt:
                if lt not in out:
                    out.append(lt)
        return out

    @property
    def applied_rule_ids(self) -> List[str]:
        """적용된 규칙 ID 목록."""
        return [h.id for h in self.hits + self.mitigations + self.notes]

    def reason(self) -> str:
        """판정 사유 요약."""
        if not self.hits:
            return f"{self.level.value} — 발동한 위험 규칙 없음 (기본값)"
        driver = max(self.hits, key=lambda h: h.rule.severity.rank)
        text = f"{self.level.value} — 주도 규칙 {driver.id} ({driver.rule.name})"
        if self.escalated:
            text += " · Mid 다수 승급"
        if self.mitigations:
            text += f" · 완화 {', '.join(m.id for m in self.mitigations)} 적용 " \
                    f"({self.base_level.value}→{self.level.value})"
        return text


@dataclass(frozen=True)
class Diagnosis:
    """1 개 입력에 대한 결함 5 종 진단 결과."""

    risks: Dict[DefectType, DefectRisk]
    features: Mapping[str, Any]
    similar: Sequence[Any] = field(default_factory=tuple)   #: SimilarCase 목록
    subject: str = ""                                       #: 대상 식별자 (L/T 번호 등)

    def level(self, defect: DefectType) -> RiskLevel:
        """해당 결함의 위험도."""
        return self.risks[defect].level

    def as_dict(self) -> Dict[str, Any]:
        """직렬화용 요약 (API 계층에서 pydantic 모델로 다시 감싼다)."""
        return {
            "subject": self.subject,
            "risks": {d.value: _risk_to_dict(r) for d, r in self.risks.items()},
        }


def _hit_to_dict(hit: RuleHit) -> Dict[str, Any]:
    """발동 규칙 1 건을 직렬화한다. 근거·한계를 빠짐없이 싣는다."""
    rule = hit.rule
    return {
        "rule_id": rule.id,
        "name": rule.name,
        "kind": rule.kind.value,
        "severity": rule.severity.value if rule.kind is RuleKind.RISK else None,
        "steps": rule.steps if rule.kind is RuleKind.MITIGATION else None,
        "trace": list(hit.trace),
        "rationale": rule.rationale,
        "evidence_lt": list(rule.evidence_lt),
        "evidence_source": rule.evidence_source,
        "evidence_strength": rule.evidence_strength.value,
        "caveat": rule.caveat,
        "countermeasure": rule.countermeasure,
    }


def _risk_to_dict(risk: DefectRisk) -> Dict[str, Any]:
    """결함 1 종의 판정 결과를 직렬화한다."""
    return {
        "level": risk.level.value,
        "base_level": risk.base_level.value,
        "reason": risk.reason(),
        "applied_rules": risk.applied_rule_ids,
        "evidence_lt": risk.evidence_lt,
        "escalated": risk.escalated,
        "hits": [_hit_to_dict(h) for h in risk.hits],
        "mitigations": [_hit_to_dict(h) for h in risk.mitigations],
        "notes": [_hit_to_dict(h) for h in risk.notes],
    }


class RuleEngine:
    """규칙셋을 특징 매핑에 적용하는 엔진.

    Examples
    --------
    >>> from stick_defect_predictor.data import load_dataset       # doctest: +SKIP
    >>> engine = RuleEngine()                                      # doctest: +SKIP
    >>> ds = load_dataset()                                        # doctest: +SKIP
    >>> dx = engine.diagnose_record(ds.by_lt("2026-0006"))         # doctest: +SKIP
    >>> dx.level(DefectType.PINHOLE).value                         # doctest: +SKIP
    'Mid'
    """

    def __init__(self, ruleset: Optional[RuleSet] = None):
        """규칙셋을 주입한다. 생략하면 패키지 동봉 ``rules.yaml`` 을 읽는다."""
        self.ruleset = ruleset or load_ruleset()

    # -- 진단 --------------------------------------------------------------

    def diagnose(self, features: Mapping[str, Any], subject: str = "",
                 defects: Optional[Sequence[DefectType]] = None) -> Diagnosis:
        """특징 매핑에 규칙을 적용해 결함별 위험도를 산출한다.

        Parameters
        ----------
        features:
            :func:`~stick_defect_predictor.rules.features.features_from_record`
            가 만든 것과 같은 형식의 특징 매핑.
        subject:
            대상 식별자 (보고서 표기용).
        defects:
            평가할 결함 목록. 생략하면 :meth:`DefectType.predicted` 5 종.

        Returns
        -------
        Diagnosis
        """
        targets = list(defects or DefectType.predicted())
        risks: Dict[DefectType, DefectRisk] = {}
        for defect in targets:
            risks[defect] = self._diagnose_defect(defect, features)
        return Diagnosis(risks=risks, features=dict(features), subject=subject)

    def diagnose_record(self, rec: TrialRecord,
                        defects: Optional[Sequence[DefectType]] = None) -> Diagnosis:
        """LT 레코드를 직접 진단한다 (백테스트용)."""
        return self.diagnose(features_from_record(rec), subject=rec.key, defects=defects)

    # -- 내부 --------------------------------------------------------------

    def _diagnose_defect(self, defect: DefectType, features: Mapping[str, Any]) -> DefectRisk:
        """결함 1 종에 대한 규칙 평가와 위험도 집계."""
        rules = self.ruleset.for_defect(defect)
        hits: List[RuleHit] = []
        mitigations: List[RuleHit] = []
        notes: List[RuleHit] = []

        for rule in rules:
            ok, trace = evaluate(rule.when, features)
            if not ok:
                continue
            hit = RuleHit(rule=rule, trace=tuple(trace))
            if rule.kind is RuleKind.RISK:
                hits.append(hit)
            elif rule.kind is RuleKind.MITIGATION:
                mitigations.append(hit)
            else:
                notes.append(hit)

        agg = self.ruleset.aggregation
        base = (max((h.rule.severity for h in hits), key=lambda s: s.rank)
                if hits else agg.default_level)

        escalated = False
        if agg.mid_to_high_count is not None and base is RiskLevel.MID:
            n_mid = sum(1 for h in hits if h.rule.severity is RiskLevel.MID)
            if n_mid >= agg.mid_to_high_count:
                base = RiskLevel.HIGH
                escalated = True

        level = RiskLevel.from_rank(base.rank - sum(m.rule.steps for m in mitigations))

        return DefectRisk(
            defect=defect, level=level, base_level=base,
            hits=tuple(hits), mitigations=tuple(mitigations), notes=tuple(notes),
            evaluated=len(rules), escalated=escalated,
        )
