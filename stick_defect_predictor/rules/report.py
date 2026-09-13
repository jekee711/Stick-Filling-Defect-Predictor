"""Layer 1 백테스트 보고서 — 10 건 전부에 대한 예측 vs 실제 대조.

정확도 한 숫자로 끝내지 않는다. 표본이 10 건이라 그 숫자의 신뢰구간이 사실상
0~100% 이기 때문이다. 대신

* 결함별 예측 vs 실제 대조표
* 두 가지 판정 기준(엄격 = High 만 양성 / 관대 = High+Mid 양성)의 혼동행렬
* **어느 건을 왜 틀렸는지**
* 규칙별 발동 횟수와 정밀도

를 함께 낸다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.report import render_table
from ..data.schema import Dataset, DefectType, TrialRecord
from .engine import Diagnosis, RuleEngine
from .features import EXCLUDED_FEATURES
from .ruleset import RiskLevel, RuleKind
from .similarity import SimilarityIndex

__all__ = ["Backtest", "run_backtest", "format_rules_report"]


@dataclass(frozen=True)
class Confusion:
    """혼동행렬."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def n(self) -> int:
        """총 건수."""
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        """정확도."""
        return (self.tp + self.tn) / self.n if self.n else 0.0

    @property
    def precision(self) -> Optional[float]:
        """정밀도. 양성 예측이 없으면 ``None``."""
        d = self.tp + self.fp
        return self.tp / d if d else None

    @property
    def recall(self) -> Optional[float]:
        """재현율. 실제 양성이 없으면 ``None``."""
        d = self.tp + self.fn
        return self.tp / d if d else None


@dataclass(frozen=True)
class Backtest:
    """10 건 백테스트 결과."""

    diagnoses: Dict[str, Diagnosis]
    dataset: Dataset
    engine: RuleEngine
    similarity: SimilarityIndex

    def predicted_positive(self, key: str, defect: DefectType, strict: bool) -> bool:
        """판정 기준에 따른 양성 예측 여부.

        Parameters
        ----------
        strict:
            ``True`` 면 High 만 양성, ``False`` 면 High·Mid 를 양성으로 본다.
        """
        level = self.diagnoses[key].level(defect)
        return level is RiskLevel.HIGH if strict else level.rank >= RiskLevel.MID.rank

    def confusion(self, defect: DefectType, strict: bool) -> Confusion:
        """결함 1 종의 혼동행렬."""
        tp = fp = fn = tn = 0
        for rec in self.dataset:
            pred = self.predicted_positive(rec.key, defect, strict)
            actual = rec.defects.occurred(defect)
            if pred and actual:
                tp += 1
            elif pred and not actual:
                fp += 1
            elif not pred and actual:
                fn += 1
            else:
                tn += 1
        return Confusion(tp, fp, fn, tn)

    def misses(self, defect: DefectType, strict: bool) -> List[Tuple[TrialRecord, str]]:
        """오분류된 건과 그 유형 ('FP' / 'FN')."""
        out = []
        for rec in self.dataset:
            pred = self.predicted_positive(rec.key, defect, strict)
            actual = rec.defects.occurred(defect)
            if pred != actual:
                out.append((rec, "FP" if pred else "FN"))
        return out

    def rule_stats(self) -> List[Tuple[str, int, int, Optional[float]]]:
        """규칙별 (ID, 발동 건수, 실제 발생 건수, 정밀도).

        ``mitigation`` / ``info`` 규칙은 위험도 양성 예측이 아니므로 정밀도를 ``None``
        으로 둔다.
        """
        out = []
        for rule in self.engine.ruleset.rules:
            fired = [rec for rec in self.dataset
                     if rule.id in self.diagnoses[rec.key].risks[rule.defect].applied_rule_ids]
            hit = [rec for rec in fired if rec.defects.occurred(rule.defect)]
            prec = (len(hit) / len(fired)) if (fired and rule.kind is RuleKind.RISK) else None
            out.append((rule.id, len(fired), len(hit), prec))
        return out


def run_backtest(dataset: Dataset, engine: Optional[RuleEngine] = None) -> Backtest:
    """데이터셋 10 건 전부를 규칙 엔진에 통과시킨다.

    Notes
    -----
    규칙은 학습되지 않으므로 '훈련/검증 분리'가 개념적으로 존재하지 않는다.
    다만 규칙의 근거가 된 LT 가 그대로 평가 대상에 들어 있다는 점은 분명히 해야 한다 —
    그래서 각 규칙의 ``evidence_lt`` 를 보고서에 함께 출력한다. 일반화 성능은
    4 단계 Leave-One-Out 에서 별도로 본다.
    """
    engine = engine or RuleEngine()
    sim = SimilarityIndex(dataset)
    diagnoses = {rec.key: engine.diagnose_record(rec) for rec in dataset}
    return Backtest(diagnoses=diagnoses, dataset=dataset, engine=engine, similarity=sim)


# ---------------------------------------------------------------------------
# 렌더링
# ---------------------------------------------------------------------------

_LEVEL_MARK = {RiskLevel.HIGH: "High", RiskLevel.MID: "Mid", RiskLevel.LOW: "Low"}


def _comparison_table(bt: Backtest) -> str:
    """표 A — 결함 5 종 예측 위험도 vs 실제 발생."""
    defects = DefectType.predicted()
    headers = ["L/T 번호"]
    for d in defects:
        headers += [f"{d.value[:6]}·예측", "실제"]
    aligns = ["left"] + ["center"] * (2 * len(defects))
    rows = []
    for rec in bt.dataset:
        row = [rec.lt_no]
        for d in defects:
            obs = rec.defects.observations[d]
            actual = obs.raw if obs.occurred else "·"
            row += [_LEVEL_MARK[bt.diagnoses[rec.key].level(d)], actual[:12]]
        rows.append(row)
    return render_table(headers, rows, aligns,
                        "■ 표 A — 결함 5 종: 규칙 예측 위험도 vs LT 실제 (· = 미발생)")


def _confusion_table(bt: Backtest) -> str:
    """표 B — 판정 기준 2 종의 혼동행렬."""
    headers = ["결함", "기준", "TP", "FP", "FN", "TN", "정확도", "정밀도", "재현율"]
    aligns = ["left", "left"] + ["right"] * 7
    rows = []
    for d in DefectType.predicted():
        for strict, label in ((True, "엄격 (High만 양성)"), (False, "관대 (High+Mid 양성)")):
            c = bt.confusion(d, strict)
            rows.append([
                d.value, label, c.tp, c.fp, c.fn, c.tn,
                f"{c.accuracy:.0%}",
                "-" if c.precision is None else f"{c.precision:.0%}",
                "-" if c.recall is None else f"{c.recall:.0%}",
            ])
    return render_table(headers, rows, aligns,
                        "■ 표 B — 혼동행렬 (n=10). 정확도 단독 해석 금지 — 아래 오분류 목록과 함께 읽을 것")


def _misclassification_section(bt: Backtest) -> str:
    """오분류 건별 원인 분석 — '어느 건을 왜 틀렸는지'."""
    out = ["■ 오분류 분석 — 어느 건을, 왜 틀렸는가 (엄격 기준: High 만 양성)"]
    for d in DefectType.predicted():
        misses = bt.misses(d, strict=True)
        if not misses:
            out.append(f"\n  [{d.value}] 오분류 없음")
            continue
        out.append(f"\n  [{d.value}] 오분류 {len(misses)} 건")
        for rec, kind in misses:
            risk = bt.diagnoses[rec.key].risks[d]
            obs = rec.defects.observations[d]
            actual = obs.raw if obs.occurred else "미발생"
            fired = ", ".join(h.id for h in risk.hits) or "없음"
            out.append(f"    {kind}  {rec.lt_no:<22} 예측 {risk.level.value:<4} / 실제 {actual}")
            out.append(f"          발동 규칙: {fired}")
            out.append(f"          {_miss_reason(bt, rec, d, kind)}")
    return "\n".join(out)


#: 오분류 건별 원인 해설. 데이터셋 원문·관찰사항에 근거해 사람이 작성한 것으로,
#: 규칙 엔진이 자동 생성한 내용이 아니다. 규칙을 고칠 때 함께 갱신한다.
_MISS_NOTES: Dict[Tuple[str, str], str] = {
    ("2025-0053", "얼굴면 뜯김·충전점"):
        "FT-01 이 High 로 발동했으나 FT-02(이형제 도포)가 한 단계 완화해 Mid 가 되었다. "
        "실제 기재값도 '100% (이형제 미도포 시)' 라는 조건부이므로, 이형제를 적용한 실제 조건에서는 "
        "발생하지 않았다. 즉 완화는 물리적으로 옳게 작동했고, 이진 라벨이 조건부 기재를 "
        "담지 못해 FN 으로 계상된 것이다.",
    ("2024-0038", "기포"):
        "BB-01(유화) · BB-02(CT 기포 경고)가 둘 다 Mid 로 발동했으나 승급을 켜지 않아 Mid 에 머문다. "
        "실제 발생률은 3% 로 최저 수준이다. Mid 다수 승급을 켜면 이 건은 맞지만 "
        "LT25-0065 · 2024-0005 가 오탐으로 바뀌므로 켜지 않았다.",
    ("2025-0063", "이바리"):
        "BR-01 이 Mid 로 발동했으나 엄격 기준에서는 음성. 이바리는 공정으로 해소하는 항목이 아니라 "
        "고객사 협의로 수용 여부가 갈리는 항목이고(2025-0063 은 참관 하에 협의 완료), "
        "협의가 끝난 건은 결함 열 기재 여부가 달라질 수 있다. CT 경고 5 건 중 어느 2 건이 "
        "LT 열에 남는지를 가를 변수가 데이터에 없어 High 로 올릴 근거가 없다.",
    ("2026-0006", "기포"):
        "유화 제형(BB-01)만 발동. 벌크는 탈포를 마친 상태로 투입되므로 이 기포는 충진 중 "
        "혼입분이며, 결정 변수인 충진 설비 조건(노즐 형상·토출 속도·진입 깊이)이 데이터셋에 "
        "열로 없어 같은 유화인 LT25-0065 · 2026-0042(기포 미발생)와 구분할 수단이 없다.",
    ("2026-0006", "핀홀"):
        "상온 서냉 270 s 를 두어 PH-02 가 발동하지 않았다. 원문 원인은 '충전·냉각 중 수축 및 "
        "잔존 기포'로, 서냉 유무가 아니라 수축량 자체와 잔존 기포가 주원인이다. "
        "규칙 계층이 다룰 수 없는 정량 문제 → Layer 2 의 β_eff·V_void 계산 대상.",
    ("2026-0005", "핀홀"):
        "원문이 지목한 원인은 'KR 용기의 임심부 없는 구조'인데, 임심부는 담당자 지정으로 "
        "규칙 입력에서 제외했다. 남은 특징(서냉 330 s, -3℃, 종횡비 1.26)만으로는 "
        "위험 신호가 나오지 않는다. 용기 구조의 정량 효과는 Layer 2·3 의 몫이다.",
    ("2026-0042", "핀홀"):
        "충전온도를 80→85~88℃ 로 올려도 핀홀이 그대로였다는 것이 원문의 핵심 관찰이다(PH-05). "
        "즉 공정 조건 축에서는 신호가 없고, 총 수축량과 벌크 잔존 기포가 원인이다. "
        "규칙으로는 잡을 수 없고 Layer 2 가 맡아야 한다.",
    ("LT25-0065", "얼굴면 뜯김·충전점"):
        "CT 2025-3255 에 '얼굴면 홈집'이 기재되어 FT-01 이 발동했으나 LT 에서는 무결함이었다. "
        "4_관찰사항 R10 이 'CT 경고가 LT 에서 실제로 해소된 유일한 추적 가능 사례'로 기록한 건으로, "
        "CT→LT 사이의 조치 이력이 데이터에 열로 없어 규칙이 반영할 수 없다.",
    ("2024-0005", "옆면 쓸림·뜯김"):
        "'용기 직접 충전' 타입이고 CT 에도 '옆면 균열'이 기재되어 SS-01 이 발동했다. "
        "LT 종합의견 본문에도 '상하 반복 작동 시 옆면 균열'이 적혀 있으나 결함 열은 공란이다. "
        "물리적 오탐이라기보다 '시험결과' 열 기재 누락일 가능성이 있다 — 데이터셋 기재값을 "
        "정답으로 두었으므로 FP 로 계상했다.",
    ("2025-0007", "기포"):
        "BB-03(고형분 35% · 파우더/왁스 0.84)이 발동해 Mid 이지만 엄격 기준에서는 음성이다. "
        "실제 기포 60% 로 재현율 손실. 고점도-탈포 곤란 메커니즘은 실재하나, 이를 High 로 "
        "올리면 같은 조건의 2024-0005·2025-0063·2026-0005 2차가 전부 오탐이 된다.",
    ("2024-0005", "이바리"):
        "BR-01 이 Mid 로 발동했으나 엄격 기준에서는 음성. CT 이바리 경고 5 건 중 LT 열 기재는 "
        "2 건뿐이라 High 로 올릴 근거가 없다.",
}


def _miss_reason(bt: Backtest, rec: TrialRecord, defect: DefectType, kind: str) -> str:
    """오분류 해설 문구를 찾는다."""
    note = _MISS_NOTES.get((rec.key, defect.value))
    if note:
        return note
    if kind == "FN":
        return ("실제 발생했으나 High 규칙이 발동하지 않았다. 해당 메커니즘을 설명하는 "
                "규칙이 아직 없거나, 필요한 변수가 데이터셋에 열로 존재하지 않는다.")
    return "High 규칙이 발동했으나 실제로는 발생하지 않았다."


def _rule_stats_table(bt: Backtest) -> str:
    """표 C — 규칙별 발동 현황."""
    headers = ["규칙", "결함", "종류", "수준", "발동", "실제발생", "정밀도", "근거 강도", "근거 LT"]
    aligns = ["left", "left", "left", "left", "right", "right", "right", "left", "left"]
    stats = {rid: (n, hit, prec) for rid, n, hit, prec in bt.rule_stats()}
    rows = []
    for rule in bt.engine.ruleset.rules:
        n, hit, prec = stats[rule.id]
        kind = {"risk": "위험", "mitigation": "완화", "info": "참고"}[rule.kind.value]
        level = rule.severity.value if rule.kind is RuleKind.RISK else f"-{rule.steps}단계" \
            if rule.kind is RuleKind.MITIGATION else "-"
        rows.append([rule.id, rule.defect.value, kind, level, f"{n}/10", hit,
                     "-" if prec is None else f"{prec:.0%}",
                     rule.evidence_strength.value, ", ".join(rule.evidence_lt)[:34]])
    return render_table(headers, rows, aligns,
                        "■ 표 C — 규칙별 발동 현황 (정밀도 = 발동 건 중 실제 발생 비율)")


def _evidence_section(bt: Backtest, keys: Sequence[str]) -> str:
    """선택한 건의 판정 근거 전문 출력."""
    out = ["■ 판정 근거 전문 (샘플)"]
    for key in keys:
        rec = bt.dataset.by_lt(key)
        dx = bt.diagnoses[rec.key]
        out.append(f"\n  ── {rec.lt_no} · {rec.product_name} ──")
        for d in DefectType.predicted():
            risk = dx.risks[d]
            obs = rec.defects.observations[d]
            actual = obs.raw if obs.occurred else "미발생"
            out.append(f"    {d.value}: {risk.reason()}   [실제: {actual}]")
            for h in risk.hits + risk.mitigations + risk.notes:
                tag = {"risk": "위험", "mitigation": "완화", "info": "참고"}[h.rule.kind.value]
                out.append(f"       · [{h.id}] ({tag}) {h.rule.name}")
                out.append(f"           조건 충족: {' AND '.join(h.trace)}")
                out.append(f"           근거 LT  : {h.rule.evidence_label}")
                out.append(f"           근거 출처: {h.rule.evidence_source or '-'}")
                out.append(f"           한계     : {h.rule.caveat or '-'}")
        out.append("    유사 사례 (자기 자신 제외, 가중 정규화 거리):")
        for c in bt.similarity.find_for_record(rec, k=3):
            axes = ", ".join(f"{n}" for n, _ in c.contributions)
            out.append(f"       · {c.summary()}")
            out.append(f"           거리 기여 상위 축: {axes}")
    return "\n".join(out)


def format_rules_report(bt: Backtest, evidence_keys: Sequence[str] = ("2026-0006", "2025-0053")) -> str:
    """2 단계 검수용 전체 보고서."""
    rs = bt.engine.ruleset
    parts = [
        "=" * 108,
        "선스틱 충진 결함 예측 — 2 단계: Layer 1 규칙 엔진 백테스트",
        f"규칙셋: {rs.source_path} (v{rs.version}, 규칙 {len(rs.rules)} 건)",
        f"데이터: {bt.dataset.source_path} ({len(bt.dataset)} 건)",
        "제외 입력: " + "; ".join(f"{k} — {v}" for k, v in EXCLUDED_FEATURES.items()),
        "=" * 108, "",
        _comparison_table(bt), "",
        _confusion_table(bt), "",
        _misclassification_section(bt), "",
        _rule_stats_table(bt), "",
        _evidence_section(bt, evidence_keys), "",
        "=" * 108,
    ]
    return "\n".join(parts)
