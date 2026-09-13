"""선언형 규칙셋(rules.yaml)의 자료구조와 로딩·검증.

규칙을 코드에 하드코딩하지 않는 이유는 단순하다. 데이터가 늘면 **규칙만 고치면**
되기 때문이다. 따라서 로딩 시점에 규칙셋의 형식 계약을 엄격히 검증한다.

검증 항목
---------
1. 필수 필드 존재 (``id`` ``defect`` ``name`` ``kind`` ``severity`` ``when``
   ``rationale`` ``evidence_lt``)
2. ``id`` 중복 없음
3. 조건이 참조하는 특징이 :data:`~stick_defect_predictor.rules.features.FEATURE_DOCS`
   에 존재 — 오타 난 규칙이 조용히 '항상 거짓'이 되는 사고를 막는다
4. ``evidence_lt`` 가 비어 있지 않음 — **근거 L/T 번호 없는 규칙은 금지**한다
   (프로젝트 제약 3: 모든 판정에 근거를 함께 출력)
5. 결함 이름이 :class:`~stick_defect_predictor.data.schema.DefectType` 에 존재
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

from ..data.schema import DefectType
from .conditions import collect_features
from .features import FEATURE_DOCS

__all__ = ["RiskLevel", "RuleKind", "EvidenceStrength", "Rule", "RuleSet",
           "RuleSetError", "DEFAULT_RULES_PATH", "load_ruleset"]

DEFAULT_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.yaml")


class RuleSetError(ValueError):
    """규칙셋 형식 계약 위반."""


class RiskLevel(str, Enum):
    """결함 위험도. 순서 비교가 가능하도록 :attr:`rank` 를 제공한다."""

    LOW = "Low"
    MID = "Mid"
    HIGH = "High"

    @property
    def rank(self) -> int:
        """Low=1, Mid=2, High=3."""
        return {"Low": 1, "Mid": 2, "High": 3}[self.value]

    @classmethod
    def from_rank(cls, rank: int) -> "RiskLevel":
        """순위 정수를 위험도로 되돌린다 (범위를 벗어나면 양끝으로 고정)."""
        rank = max(1, min(3, rank))
        return {1: cls.LOW, 2: cls.MID, 3: cls.HIGH}[rank]


class RuleKind(str, Enum):
    """규칙의 역할."""

    RISK = "risk"            #: 발동 시 위험도를 해당 수준까지 끌어올린다
    MITIGATION = "mitigation"  #: 발동 시 위험도를 ``steps`` 단계 낮춘다
    INFO = "info"            #: 위험도에 영향을 주지 않는 참고 소견


class EvidenceStrength(str, Enum):
    """근거의 강도. 표본이 10 건뿐이므로 규칙마다 반드시 자기 근거의 한계를 밝힌다."""

    STRONG = "strong"      #: 원문이 인과를 직접 기술 + 대조 사례 존재
    MODERATE = "moderate"  #: 원문 기술은 있으나 대조군이 1~2 건
    WEAK = "weak"          #: 기저율 수준이거나 반례가 존재


@dataclass(frozen=True)
class Rule:
    """규칙 1 건.

    Attributes
    ----------
    id:
        고유 식별자 (예: ``PH-02``). 판정 근거 출력에 그대로 노출된다.
    defect:
        대상 결함.
    kind:
        :class:`RuleKind`.
    severity:
        ``kind`` 가 ``risk`` 일 때 끌어올릴 위험도.
    steps:
        ``kind`` 가 ``mitigation`` 일 때 낮출 단계 수.
    when:
        조건 트리 (:mod:`stick_defect_predictor.rules.conditions` 문법).
    rationale:
        물리적·공정적 메커니즘 설명.
    evidence_lt:
        근거 L/T 번호 목록. **비어 있을 수 없다.**
    evidence_source:
        근거 출처 (시트·열 위치).
    evidence_strength:
        근거 강도.
    caveat:
        이 규칙의 한계·반례. 표본 10 건에서 우연히 맞았을 가능성을 숨기지 않는다.
    countermeasure:
        발동 시 권고 조치.
    """

    id: str
    defect: DefectType
    name: str
    kind: RuleKind
    when: Mapping[str, Any]
    rationale: str
    evidence_lt: tuple[str, ...]
    severity: RiskLevel = RiskLevel.MID
    steps: int = 1
    evidence_source: str = ""
    evidence_strength: EvidenceStrength = EvidenceStrength.MODERATE
    caveat: str = ""
    countermeasure: str = ""

    @property
    def evidence_label(self) -> str:
        """근거 L/T 번호를 한 줄로 표시한다."""
        return ", ".join(self.evidence_lt)


@dataclass(frozen=True)
class Aggregation:
    """위험도 집계 방식 설정.

    Attributes
    ----------
    mid_to_high_count:
        서로 다른 Mid 규칙이 이 개수 이상 동시에 발동하면 High 로 올린다.
        ``None`` 이면 승급하지 않는다 (기본). 승급은 편리하지만 규칙 간 독립성을
        가정하므로, 켤 때는 그 가정이 성립하는지 확인해야 한다.
    default_level:
        발동한 위험 규칙이 하나도 없을 때의 위험도.
    """

    mid_to_high_count: Optional[int] = None
    default_level: RiskLevel = RiskLevel.LOW


@dataclass(frozen=True)
class RuleSet:
    """규칙셋 전체."""

    version: int
    rules: tuple[Rule, ...]
    aggregation: Aggregation
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_path: str = ""

    def for_defect(self, defect: DefectType) -> List[Rule]:
        """해당 결함을 대상으로 하는 규칙들."""
        return [r for r in self.rules if r.defect is defect]

    def by_id(self, rule_id: str) -> Rule:
        """규칙 ID 로 찾는다."""
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)

    @property
    def defects(self) -> List[DefectType]:
        """규칙이 존재하는 결함 목록 (선언 순서 유지)."""
        seen: List[DefectType] = []
        for r in self.rules:
            if r.defect not in seen:
                seen.append(r.defect)
        return seen


_REQUIRED = ("id", "defect", "name", "kind", "when", "rationale", "evidence_lt")


def _parse_rule(raw: Mapping[str, Any], index: int) -> Rule:
    """YAML 매핑 1 건을 :class:`Rule` 로 변환하며 계약을 검증한다."""
    where = raw.get("id", f"#{index}")
    for key in _REQUIRED:
        if key not in raw or raw[key] in (None, "", []):
            raise RuleSetError(f"규칙 {where}: 필수 항목 '{key}' 누락")

    try:
        defect = DefectType(raw["defect"])
    except ValueError as exc:
        valid = [d.value for d in DefectType]
        raise RuleSetError(f"규칙 {where}: 알 수 없는 결함 '{raw['defect']}' (가능: {valid})") from exc

    try:
        kind = RuleKind(raw["kind"])
    except ValueError as exc:
        raise RuleSetError(f"규칙 {where}: 알 수 없는 kind '{raw['kind']}'") from exc

    severity = RiskLevel(raw.get("severity", "Mid")) if kind is RuleKind.RISK else RiskLevel.LOW
    evidence = raw["evidence_lt"]
    if isinstance(evidence, str):
        evidence = [evidence]
    if not evidence:
        raise RuleSetError(f"규칙 {where}: 근거 L/T 번호가 비어 있음 — 근거 없는 규칙은 금지")

    unknown = collect_features(raw["when"]) - set(FEATURE_DOCS)
    if unknown:
        raise RuleSetError(
            f"규칙 {where}: 존재하지 않는 특징 참조 {sorted(unknown)}. "
            f"features.FEATURE_DOCS 에 정의된 이름만 쓸 수 있음")

    return Rule(
        id=str(raw["id"]),
        defect=defect,
        name=str(raw["name"]),
        kind=kind,
        when=raw["when"],
        rationale=str(raw["rationale"]).strip(),
        evidence_lt=tuple(str(e) for e in evidence),
        severity=severity,
        steps=int(raw.get("steps", 1)),
        evidence_source=str(raw.get("evidence_source", "")).strip(),
        evidence_strength=EvidenceStrength(raw.get("evidence_strength", "moderate")),
        caveat=str(raw.get("caveat", "")).strip(),
        countermeasure=str(raw.get("countermeasure", "")).strip(),
    )


def load_ruleset(path: str = DEFAULT_RULES_PATH) -> RuleSet:
    """YAML 규칙셋을 읽고 검증한다.

    Parameters
    ----------
    path:
        규칙 파일 경로. 기본값은 패키지 동봉 :data:`DEFAULT_RULES_PATH`.

    Raises
    ------
    RuleSetError
        형식 계약 위반 (필수 항목 누락, ID 중복, 미정의 특징 참조, 근거 누락 등).
    """
    with open(path, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, Mapping):
        raise RuleSetError(f"규칙셋 최상위는 매핑이어야 함: {path}")

    raw_rules: Sequence[Mapping[str, Any]] = doc.get("rules") or []
    if not raw_rules:
        raise RuleSetError("규칙이 하나도 없음")

    rules = [_parse_rule(r, i) for i, r in enumerate(raw_rules)]
    ids = [r.id for r in rules]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise RuleSetError(f"규칙 ID 중복: {sorted(dup)}")

    agg_raw = doc.get("aggregation") or {}
    aggregation = Aggregation(
        mid_to_high_count=agg_raw.get("mid_to_high_count"),
        default_level=RiskLevel(agg_raw.get("default_level", "Low")),
    )

    return RuleSet(
        version=int(doc.get("version", 1)),
        rules=tuple(rules),
        aggregation=aggregation,
        metadata=doc.get("metadata") or {},
        source_path=os.path.abspath(path),
    )
