"""4 단계 Leave-One-Out 검증 보고서.

프로젝트 사양이 요구한 형태를 그대로 따른다.

* 10 건 중 1 건을 빼고 나머지로 캘리브레이션 → 뺀 건의 핀홀 유무 예측
* 실제 발생 5 건 / 미발생 5 건이므로 혼동행렬로 평가
* **정확도만 보고하지 말고 어느 건을 왜 틀렸는지 반드시 함께 보고한다**

여기에 소표본 정직성을 위해 두 가지를 더 얹는다.

* 정확도의 **정확 검정 p-값** — n=10, 5:5 에서 70% 는 우연으로도 흔하다
* **AUC** — 임계값을 사후에 고르는 데서 오는 착시를 걷어낸 순위 판별력
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.report import render_table
from ..data.schema import Dataset, DefectType
from ..physics.report import PhysicsRun, run_physics
from ..physics.solidification import SolverOptions
from ..physics.void_model import SaturatingBlockage
from ..rules.ruleset import RuleSet, load_ruleset
from .loo import Fold, LooResult, calibrate_threshold, layer1_loo_scores, run_loo
from .metrics import chance_accuracy_distribution, confusion_from

__all__ = ["ValidationRun", "run_validation", "format_validation_report",
           "save_loo_plot", "TAU_GRID"]

#: 포화형 차단 계수의 특성 시간 후보 (초). 폴드마다 학습 9 건에서 하나를 고른다.
TAU_GRID: Tuple[float, ...] = (30.0, 60.0, 120.0, 180.0, 240.0, 300.0, 420.0, 600.0, 900.0)


@dataclass(frozen=True)
class ValidationRun:
    """LOO 검증 결과 묶음."""

    dataset: Dataset
    physics: PhysicsRun
    results: Tuple[LooResult, ...]
    labels: Dict[str, bool]
    rule_removal_log: Tuple[str, ...]
    tau_by_fold: Dict[str, float]


def _saturating_scores(physics: PhysicsRun, tau: float) -> Dict[str, float]:
    """주어진 τ 에서의 공극 부피비 점수 (반경 1D + 포화형 f).

    :math:`V_{void}/V_{fill} = \\beta_{eff} \\cdot f(\\Delta t; \\tau)` 이며,
    β_eff 와 Δt 는 τ 와 무관하므로 τ 만 바꿔 가며 값싸게 재계산할 수 있다.
    """
    model = SaturatingBlockage(tau_s=tau)
    return {k: p.shrinkage.beta_eff * model.coefficient(p.radial)
            for k, p in physics.predictions.items()}


def _loo_with_tau_calibration(physics: PhysicsRun, labels: Dict[str, bool]
                              ) -> Tuple[LooResult, Dict[str, float]]:
    """τ 와 임계값을 폴드마다 함께 캘리브레이션하는 LOO.

    학습 9 건에서 (τ, 임계값) 조합의 정확도를 최대화하고, 그 설정을 뺀 1 건에 적용한다.
    τ 가 데이터로 정해지는 유일한 물리 파라미터이므로 폴드 안쪽에서 고른다.
    """
    tables = {tau: _saturating_scores(physics, tau) for tau in TAU_GRID}
    keys = list(physics.predictions)
    folds: List[Fold] = []
    chosen: Dict[str, float] = {}

    for held in keys:
        train = [k for k in keys if k != held]
        best = None
        for tau in TAU_GRID:
            tbl = tables[tau]
            thr = calibrate_threshold([tbl[k] for k in train], [labels[k] for k in train])
            c = confusion_from([tbl[k] >= thr for k in train], [labels[k] for k in train])
            mcc = c.mcc if c.mcc is not None else -1.0
            key = (c.accuracy, mcc, -tau)
            if best is None or key > best[0]:
                best = (key, tau, thr)
        _, tau, thr = best
        chosen[held] = tau
        s = tables[tau][held]
        folds.append(Fold(held_out=held, score=s, threshold=thr,
                          predicted=s >= thr, actual=labels[held],
                          note=f"τ={tau:g}s"))

    return LooResult(
        model="Layer 2-B 반경 1D + 포화형 f(Δt)=Δt/(Δt+τ)",
        folds=tuple(folds), score_name="β_eff·f  (공극 부피비)",
        notes=("τ 와 임계값을 폴드마다 학습 9 건에서 함께 선택 — 사양이 지정한 초기 형태",),
        short_name="L2-B  radial+f(dt)",
    ), chosen


def _cascade_loo(layer1: Dict[str, float], layer2: Dict[str, float],
                 labels: Dict[str, bool]) -> LooResult:
    """규칙 High 면 즉시 양성, 아니면 물리 임계값으로 판정하는 단계형 모델.

    Layer 1 이 High 로 잡아내는 건은 근거가 분명하고 정밀도가 높으므로 먼저 채택하고,
    나머지를 물리 점수로 가른다.
    """
    keys = list(layer1)
    folds: List[Fold] = []
    for held in keys:
        train = [k for k in keys if k != held and layer1[k] < 3.0]
        thr = (calibrate_threshold([layer2[k] for k in train], [labels[k] for k in train])
               if train else float("inf"))
        if layer1[held] >= 3.0:
            pred, note = True, "Layer 1 High → 즉시 양성"
        else:
            pred, note = layer2[held] >= thr, "Layer 2 임계 판정"
        folds.append(Fold(held_out=held, score=layer2[held], threshold=thr,
                          predicted=pred, actual=labels[held], note=note))
    return LooResult(model="단계형 (Layer 1 High → 그 외 Layer 2 임계)",
                     folds=tuple(folds), score_name="공극 부피비 (Layer 1 우선)",
                     notes=("Layer 1 이 High 로 잡은 건은 물리 임계와 무관하게 양성으로 둔다",),
                     short_name="cascade")


def run_validation(dataset: Dataset, ruleset: Optional[RuleSet] = None,
                   options: Optional[SolverOptions] = None,
                   physics: Optional[PhysicsRun] = None) -> ValidationRun:
    """Layer 1 · Layer 2 두 변형 · 단계형 모델에 대해 LOO 를 수행한다."""
    ruleset = ruleset or load_ruleset()
    labels = dataset.pinhole_labels()
    physics = physics or run_physics(dataset, options=options)

    l1_scores, l1_per_fold, removal_log = layer1_loo_scores(dataset, ruleset)
    r_rules = run_loo(l1_scores, labels, "Layer 1 규칙 엔진", "위험도 순위 (Low1/Mid2/High3)",
                      notes=("근거가 뺀 건 하나뿐인 규칙은 그 폴드에서 제거했다",),
                      per_fold_scores=l1_per_fold)
    r_rules = LooResult(r_rules.model, r_rules.folds, r_rules.score_name, r_rules.notes,
                        short_name="L1  rules")

    l2a = {k: p.void_ratio for k, p in physics.predictions.items()}
    r_axi = run_loo(l2a, labels, "Layer 2-A 축대칭 + 수축관 배분", "V_void/V_fill",
                    notes=("물리에는 학습되는 파라미터가 없다 — 폴드마다 임계값만 고른다",))
    r_axi = LooResult(r_axi.model, r_axi.folds, r_axi.score_name, r_axi.notes,
                      short_name="L2-A  axisym+pipe")

    r_sat, tau_by_fold = _loo_with_tau_calibration(physics, labels)
    r_casc = _cascade_loo(l1_scores, l2a, labels)

    return ValidationRun(dataset=dataset, physics=physics,
                         results=(r_rules, r_axi, r_sat, r_casc),
                         labels=labels, rule_removal_log=tuple(removal_log),
                         tau_by_fold=tau_by_fold)


# ---------------------------------------------------------------------------
# 렌더링
# ---------------------------------------------------------------------------


def _summary_table(run: ValidationRun) -> str:
    """모델별 LOO 성적 요약."""
    headers = ["모델", "TP", "FP", "FN", "TN", "정확도", "정밀도", "재현율", "MCC",
               "정확도 p", "AUC", "AUC p"]
    aligns = ["left"] + ["right"] * 11
    rows = []
    for r in run.results:
        c = r.confusion
        rows.append([
            r.model, c.tp, c.fp, c.fn, c.tn, f"{c.accuracy:.0%}",
            "-" if c.precision is None else f"{c.precision:.0%}",
            "-" if c.recall is None else f"{c.recall:.0%}",
            "-" if c.mcc is None else f"{c.mcc:+.2f}",
            f"{r.accuracy_p:.3f}",
            "-" if r.auc is None else f"{r.auc:.2f}",
            "-" if r.auc_p is None else f"{r.auc_p:.3f}",
        ])
    return render_table(headers, rows, aligns,
                        "■ LOO 성적 요약 (n=10, 실제 핀홀 5 / 미발생 5)")


def _chance_section(run: ValidationRun) -> str:
    """우연 수준 — 이 표를 보지 않고 정확도를 읽으면 안 된다."""
    lines = ["■ 우연 수준 — n=10 에서 그 정확도는 얼마나 흔한가",
             "",
             "  예측이 라벨과 무관할 때(동전 던지기) 정확도의 정확한 분포.",
             "  실제 양성 5 건, 예측 양성 5 건인 경우:"]
    dist = chance_accuracy_distribution(10, 5, 5)
    cum = 0.0
    for acc in sorted(dist, reverse=True):
        cum += dist[acc]
        lines.append(f"      정확도 {acc:.0%} : 확률 {dist[acc]:6.2%}   (이상 누적 {cum:6.2%})")
    lines += [
        "",
        "  → 무작위로 찍어도 60% 는 약 48%, 80% 는 약 10% 의 확률로 나온다.",
        "    따라서 정확도 70~80% 를 '맞혔다'로 읽으면 안 되고, p-값과 MCC 를 함께 봐야 한다.",
        "    유의수준 5% 를 넘으려면 n=10 에서는 사실상 100% (p=0.004) 가 필요하다.",
    ]
    return "\n".join(lines)


def _fold_table(run: ValidationRun, result: LooResult) -> str:
    """모델 1 개의 폴드별 상세."""
    headers = ["뺀 건", "점수", "임계값(9건 학습)", "예측", "실제", "판정", "비고"]
    aligns = ["left", "right", "right", "center", "center", "center", "left"]
    rows = []
    for f in result.folds:
        rec = run.dataset.by_lt(f.held_out)
        obs = rec.defects.pinhole
        rows.append([
            rec.lt_no,
            f"{f.score:.4f}" if f.score < 10 else f"{f.score:.1f}",
            f"{f.threshold:.4f}" if abs(f.threshold) < 10 else f"{f.threshold:.1f}",
            "발생" if f.predicted else "미발생",
            (obs.raw[:14] if obs.occurred else "·"),
            f.kind + ("" if f.correct else "  ✗"),
            f.note,
        ])
    return render_table(headers, rows, aligns, f"■ 폴드별 상세 — {result.model}")


#: 오분류 건별 해설. 데이터셋 원문과 3 단계 물리 결과에 근거해 사람이 작성한 것으로,
#: 자동 생성이 아니다. 모델을 고치면 함께 갱신한다.
_ERROR_NOTES: Dict[str, str] = {
    "2026-0006":
        "물리 공극비 0.77% 로 미발생 건 2025-0053(1.01%)·2025-0063(0.96%)·2024-0039(0.98%) 보다 낮다. "
        "임계값을 어디에 두어도 이 건을 양성으로 만들면 저 셋이 전부 오탐이 된다. "
        "축방향 위치(하부 1/3)는 정확히 맞혔으나 '발생 여부'를 가르는 신호가 공극 부피에 없다. "
        "원문 원인은 '용기 구조 및 백충전 방식 특성상' — 구조 변수가 입력에 없다.",
    "2026-0005":
        "원문이 지목한 원인이 'KR 용기의 임심부가 없는 구조'인데 임심부는 담당자 지정으로 "
        "입력에서 제외했다. 물리 공극비는 1.007% 로 10 건 중 2 위라 실제로는 양성 쪽 신호인데, "
        "1 위가 미발생 건(2025-0053, 1.012%)이라 임계값이 그 위로 올라가면서 놓쳤다. "
        "임심부를 쓸 수 있었다면 이 건은 Layer 1 에서 잡혔을 건이다.",
    "2026-0042":
        "공극비 0.718% 로 10 건 중 최저에서 두 번째다. 원문의 핵심 관찰이 '충전온도를 "
        "80→85~88℃ 로 올려도 핀홀은 동일'이므로 공정 조건 축에 신호가 없다는 것이 이미 "
        "확인된 건이다. 남은 원인은 벌크 잔존 기포와 용기 구조인데 둘 다 데이터셋에 열이 없다.",
    "2024-0039":
        "공극비 0.984% 로 발생 건 4 개보다 높아 오탐이 되었다. 다만 이 건은 실온 8 분 서냉 후 "
        "-16℃ 급냉이라 10 건 중 유일하게 냉각 이력이 다르고, 물리적으로는 실제로 큰 수축 공극이 "
        "생겼을 수 있다. '핀홀'로 기재되지 않은 것이 공극이 없었기 때문인지, 용기 구조 덕에 "
        "보이지 않았기 때문인지 데이터로 구분할 수 없다.",
    "2025-0053":
        "공극비 1.012% 로 10 건 중 최고인데 실제로는 미발생이다. 이 한 건이 임계값을 끌어올려 "
        "2026-0005·2026-0042 를 함께 놓치게 만드는 주범이다. 용기 깊이 33 mm 로 두 번째로 깊고 "
        "서냉 330 초로 가장 길어 물리적으로는 공극이 크게 나올 조건인데 결함이 없었다 — "
        "용기 구조가 공극을 흡수했을 가능성이 있으나 확인할 열이 없다.",
    "2025-0063":
        "공극비 0.960% 로 높은 편이라 오탐. 용기 재질이 POM(k=0.31)으로 10 건 중 유일하게 "
        "PP 가 아니어서 고화가 빠른데도 공극비가 높게 나왔다. 냉각 210 초로 가장 짧은 것이 원인.",
    "LT25-0065":
        "10 건 중 유일한 무결함 건. 공극비 0.773% 로 발생 건들과 겹친다. 선행 CT 에서 "
        "'충전 투입구가 좁아 핀홀 발생'이 지적되었다가 LT 에서 해소된 건이라(4_관찰사항 R10), "
        "CT→LT 사이 조치 이력이 있었을 것이나 데이터셋에 열이 없다.",
    "2024-0038":
        "축대칭 공극비는 0.609% 로 10 건 중 최저지만, 포화형 f(Δt) 에서는 중심 완전 고화가 "
        "냉각 시간(320 초) 안에 끝나지 않아 Δt 가 정의되지 않고 f=1 로 포화한다. "
        "그 결과 점수가 최고 수준으로 튀어 오탐이 되었다 — 포화형 모델의 구조적 약점이다.",
    "2024-0005":
        "축대칭 공극비 0.748% 로 중간이라 Layer 2 단독으로는 가르지 못한다. "
        "Layer 1 은 PH-02(상온 체류 없는 영하 급냉)로 High 를 주어 맞히므로, "
        "이 건의 신호는 공극 부피가 아니라 냉각 이력에 있다.",
    "2025-0007":
        "Layer 1 PH-01(밀착형)·PH-02(서냉 없는 급냉)가 함께 발동해 High 로 맞힌다. "
        "Layer 2 공극비 0.844% 도 상위권이라 두 계층이 모두 잡는 유일한 건이다.",
}

#: 모델별 총평. 오분류 목록 앞에 붙는다.
_MODEL_NOTES: Dict[str, str] = {
    "L1  rules":
        "3 건 전부 FN 이고 FP 는 0 이다. 규칙은 근거가 분명한 건만 High 로 올리므로 "
        "오탐을 내지 않는 대신 놓치는 건이 생긴다 — 설계 의도대로 동작한 결과다.",
    "L2-A  axisym+pipe":
        "4 건 전부 FP 다. 공극비 임계값을 낮게 잡아야 발생 5 건을 다 잡을 수 있고, "
        "그러면 미발생 건도 함께 딸려 온다. 재현율 100% / 정밀도 56% 는 "
        "두 분포가 겹친다는 사실의 다른 표현일 뿐이다.",
    "L2-B  radial+f(dt)":
        "정확도 20%, MCC −0.60 으로 **우연보다 나쁘다**. 원인은 Δt = t_c − t_s 의 성질이다. "
        "t_c 는 용기가 두껍거나 깊거나 냉각이 짧을수록 길어지는데, 본 데이터셋에서는 그런 건들이 "
        "오히려 핀홀 미발생 쪽에 몰려 있다. 게다가 중심이 냉각 시간 내에 완전 고화하지 않으면 "
        "Δt 가 정의되지 않아 f=1 로 포화해 버려, 가장 느리게 식는 건이 가장 높은 점수를 받는다. "
        "즉 사양이 제시한 초기 형태 f(Δt)=Δt/(Δt+τ) 는 이 자료에서 부호가 반대로 작동한다. "
        "축대칭 + 수축관 배분(Layer 2-A)으로 바꾼 것이 옳았음을 보여주는 대조군이다.",
    "cascade":
        "Layer 1 이 맞히는 2 건은 살리지만 Layer 2 의 오탐 4 건을 그대로 물려받아, "
        "단독 Layer 1 보다 나빠졌다. 판별력 없는 점수를 결합해도 판별력이 생기지 않는다.",
}


def _error_section(run: ValidationRun) -> str:
    """어느 건을 왜 틀렸는가 — 이 절이 보고서의 핵심이다."""
    lines = ["■ 오분류 분석 — 어느 건을, 왜 틀렸는가"]
    for result in run.results:
        errs = result.errors()
        lines.append(f"\n  ── {result.model} — 오분류 {len(errs)} 건 ──")
        overall = _MODEL_NOTES.get(result.short_name)
        if overall:
            lines.append(f"      총평: {overall}")
        if not errs:
            lines.append("      오분류 없음")
            continue
        for f in errs:
            rec = run.dataset.by_lt(f.held_out)
            obs = rec.defects.pinhole
            actual = obs.raw if obs.occurred else "미발생"
            lines.append(f"    {f.kind}  {rec.lt_no:<22} 점수 {f.score:.4f} / 임계 {f.threshold:.4f}"
                         f"  (실제 {actual})")
            note = _ERROR_NOTES.get(f.held_out)
            if note:
                lines.append(f"          {note}")
    return "\n".join(lines)


def _conclusion_section(run: ValidationRun) -> str:
    """검증 결론."""
    best = max(run.results, key=lambda r: (r.confusion.accuracy, r.confusion.mcc or -1))
    c = best.confusion
    axi = next(r for r in run.results if r.short_name.startswith("L2-A"))
    sat = next(r for r in run.results if r.short_name.startswith("L2-B"))
    return "\n".join([
        "■ 결론",
        "",
        f"  가장 성적이 좋은 모델은 '{best.model}' 로 정확도 {c.accuracy:.0%}, "
        f"MCC {c.mcc:+.2f}, p={best.accuracy_p:.3f} 다.",
        f"  그러나 n=10 에서 p={best.accuracy_p:.3f} 는 유의하지 않다 — 우연으로도 나올 수 있는 성적이다.",
        "",
        "  ▸ 물리 모델(Layer 2) 단독의 핀홀 발생 판별력은 사실상 없다.",
        f"    공극 부피비의 AUC = {axi.auc:.2f} (p={axi.auc_p:.3f}) 로, 동전 던지기(0.5)와 구분되지 않는다.",
        "    AUC 는 임계값 선택과 무관한 순위 판별력이므로, 임계값을 바꿔도 개선되지 않는다는 뜻이다.",
        "",
        "  ▸ 사양이 제시한 초기 형태 f(Δt)=Δt/(Δt+τ) 는 이 자료에서 **부호가 반대**로 작동한다.",
        f"    Layer 2-B 정확도 {sat.confusion.accuracy:.0%}, MCC {sat.confusion.mcc:+.2f} 로 우연보다 나쁘다.",
        "    Δt 는 용기가 두껍고 깊고 냉각이 짧을수록 길어지는데 그런 건들이 오히려 미발생 쪽에",
        "    몰려 있고, 중심이 냉각 시간 내 완전 고화하지 않으면 f 가 1 로 포화해 버린다.",
        "    3 단계에서 축대칭 + 수축관 배분으로 바꾼 판단이 옳았음을 이 대조군이 보여준다.",
        "",
        "  ▸ 그럼에도 물리 모델을 버릴 이유는 없다. 3 단계에서 확인했듯",
        "    공극의 **축방향 위치**(2026-0006 하부 1/3)와 **부피 규모**는 정확히 재현한다.",
        "    즉 '공극이 어디에 얼마나 생기는가'는 맞히고, '그것이 핀홀로 기재되는가'를 못 맞힌다.",
        "",
        "  ▸ 판별력이 어디에 있는지는 분명하다. 핀홀 5 건의 LT 원문이 지목한 원인은 전부",
        "    용기 구조다 — 임심부(제외 지정), 밀착형, 충전 투입구 형상. 앞의 둘 중 하나는",
        "    지시로 제외했고 나머지는 데이터셋에 열이 없다.",
        "",
        "  ▸ 다음 트라이얼에서 확보하면 판별력이 바로 올라갈 열 (우선순위 순)",
        "      1. 충전 투입구 내경·깊이 — 상단 자유표면 면적을 정하며, 모델의 t_cut 을 직접 바꾼다",
        "      2. 용기 벽 두께 실측 — 현재 1.2 mm 대입값",
        "      3. 절단면 사진 기반 공극 부피·위치 실측 — 현재 '발생/미발생' 이진 라벨뿐이라",
        "         물리 모델이 내는 연속량을 검증할 대상이 없다",
        "      4. CT→LT 사이 조치 이력 — LT25-0065 오탐의 직접 원인",
        "",
        "  ▸ 보고 방식에 대하여: 이 단계의 결과를 '정확도 70%' 로 요약해 쓰지 않는다.",
        "    위 우연 수준 표에서 보듯 그 숫자는 무작위로도 약 절반의 확률로 나온다.",
    ])


def format_validation_report(run: ValidationRun, plot_path: Optional[str] = None) -> str:
    """4 단계 검수용 전체 보고서."""
    parts = [
        "=" * 104,
        "선스틱 충진 결함 예측 — 4 단계: Leave-One-Out 검증",
        f"데이터: {run.dataset.source_path} (10 건, 핀홀 발생 5 / 미발생 5)",
        "=" * 104, "",
        _summary_table(run), "",
        _chance_section(run), "",
    ]
    for r in run.results:
        parts += [_fold_table(run, r)]
        for n in r.notes:
            parts.append(f"  ※ {n}")
        parts.append("")
    if run.rule_removal_log:
        parts += ["■ Layer 1 누출 처리 — 폴드별로 제거한 규칙",
                  *[f"    · {l}" for l in run.rule_removal_log], ""]
    parts += [_error_section(run), "", _conclusion_section(run), ""]
    if plot_path:
        parts += [f"■ 그림: {plot_path}", ""]
    parts.append("=" * 104)
    return "\n".join(parts)


def save_loo_plot(run: ValidationRun, path: str) -> str:
    """LOO 점수 분포와 폴드별 임계값을 그린다."""
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    axi = next(r for r in run.results if r.model.startswith("Layer 2-A"))
    ax = axes[0]
    keys = [f.held_out for f in axi.folds]
    y = np.arange(len(keys))
    vals = [f.score * 100 for f in axi.folds]
    act = [f.actual for f in axi.folds]
    ax.barh(y[[i for i, a in enumerate(act) if a]], [vals[i] for i, a in enumerate(act) if a],
            color="#d62728", label="pinhole observed")
    ax.barh(y[[i for i, a in enumerate(act) if not a]], [vals[i] for i, a in enumerate(act) if not a],
            color="#7f7f7f", label="no pinhole")
    for i, f in enumerate(axi.folds):
        ax.plot([f.threshold * 100], [i], "k|", ms=16)
    ax.set_yticks(y); ax.set_yticklabels(keys, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("V_void / V_fill [%]   (| = fold threshold from the other 9)")
    ax.set_title(f"Layer 2-A LOO:  AUC = {axi.auc:.2f}  (p = {axi.auc_p:.2f})")
    ax.set_ylabel("held-out L/T")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")

    ax = axes[1]
    names = [r.short_name for r in run.results]
    accs = [r.confusion.accuracy * 100 for r in run.results]
    ax.bar(range(len(names)), accs, color="#1f77b4")
    dist = chance_accuracy_distribution(10, 5, 5)
    median = sorted(dist.items(), key=lambda kv: -kv[1])[0][0] * 100
    ax.axhline(median, color="#d62728", ls="--", lw=1.4,
               label=f"most likely accuracy by chance = {median:.0f}%")
    ax.axhline(50, color="k", ls=":", lw=1.0, label="base rate 50%")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8, rotation=12)
    ax.set_ylabel("LOO accuracy [%]"); ax.set_ylim(0, 100)
    ax.set_title("LOO accuracy vs chance level (n = 10)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
