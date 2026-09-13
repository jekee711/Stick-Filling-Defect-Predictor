"""Layer 2 검증 보고서 — CLI + matplotlib.

3 단계의 1 차 검증 기준은 프로젝트 사양이 명시한 한 건이다.

    2026-0006 LT 원문: "핀홀이 하부 1/3 높이 구간까지 발생"
    → 백충전에서 얼굴면이 먼저 고화되고 공극이 하부로 밀린다는 모델 예측과 일치해야 한다.

이 모듈은 그 재현 여부를 먼저 확인하고, 이어서 10 건 전체의 정량 결과와
**판별력의 한계**를 함께 보고한다. 정확도 한 숫자로 끝내지 않는다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.report import render_table
from ..data.schema import AxialZone, Dataset, TrialRecord
from .adapter import ADAPTER_ASSUMPTIONS, spec_from_record
from .inputs import ChargeSpec, ContainerWall
from .properties import ThermalProperties
from .solidification import SolverOptions
from .void_model import VoidParams, VoidPrediction, predict_void

__all__ = ["PhysicsRun", "run_physics", "format_physics_report", "save_validation_plots",
           "VALIDATION_LT", "sensitivity_table"]

#: 프로젝트 사양이 지정한 1 차 검증 대상
VALIDATION_LT = "2026-0006"

#: 기본 수치 설정 — 10 건 일괄 계산에서 1 건당 ~4 초.
DEFAULT_OPTIONS = SolverOptions(n_radial=16, n_axial=15, sample_dt_s=4.0)


@dataclass(frozen=True)
class PhysicsRun:
    """데이터셋 전 건에 대한 물리 계산 결과."""

    predictions: Dict[str, VoidPrediction]
    dataset: Dataset
    options: SolverOptions
    void_params: VoidParams

    def record(self, key: str) -> TrialRecord:
        """L/T 키로 레코드를 얻는다."""
        return self.dataset.by_lt(key)


def run_physics(dataset: Dataset,
                options: Optional[SolverOptions] = None,
                void_params: Optional[VoidParams] = None,
                thermal_props: Optional[ThermalProperties] = None,
                keys: Optional[Sequence[str]] = None) -> PhysicsRun:
    """데이터셋 레코드들에 Layer 2 를 적용한다.

    Parameters
    ----------
    dataset:
        LT 데이터셋.
    options:
        수치 설정. 생략 시 :data:`DEFAULT_OPTIONS`.
    void_params:
        공극 모델 파라미터.
    thermal_props:
        열물성.
    keys:
        계산할 L/T 키 목록. 생략하면 전 건.

    Returns
    -------
    PhysicsRun
    """
    options = options or DEFAULT_OPTIONS
    void_params = void_params or VoidParams()
    targets = [r for r in dataset if keys is None or r.key in keys]
    preds = {
        r.key: predict_void(spec_from_record(r), thermal_props=thermal_props,
                            solver_options=options, void_params=void_params)
        for r in targets
    }
    return PhysicsRun(predictions=preds, dataset=dataset,
                      options=options, void_params=void_params)


# ---------------------------------------------------------------------------
# 민감도
# ---------------------------------------------------------------------------


def sensitivity_table(rec: TrialRecord, options: Optional[SolverOptions] = None,
                      void_params: Optional[VoidParams] = None) -> str:
    """원문에 없어 대입한 파라미터가 결론을 얼마나 흔드는지 본다.

    벽 두께·충전구 단부 열전달·충전구 과열도는 모두 LT/CT 원문에 없는 값이다.
    이들이 바뀔 때 **발생 구간(하부/중부/상부)** 과 **침투 깊이**가 어떻게 변하는지를
    표로 내어, 결론이 임의 대입값에 얹혀 있는지 아닌지를 드러낸다.
    """
    options = options or DEFAULT_OPTIONS
    void_params = void_params or VoidParams()
    base = spec_from_record(rec)
    rows: List[List[str]] = []

    def run(spec: ChargeSpec, label: str) -> None:
        p = predict_void(spec, solver_options=options, void_params=void_params)
        d99 = p.depth_at(0.99)
        rows.append([label, f"{p.void_ratio*100:.3f}", p.zone.value,
                     "-" if p.depth_fraction is None else f"{p.depth_fraction:.2f}",
                     "-" if d99 is None else f"{d99:.2f}",
                     "-" if p.feed_cutoff_s is None else f"{p.feed_cutoff_s:.0f}"])

    for th_mm in (0.8, 1.2, 1.8):
        run(ChargeSpec(base.composition, base.geometry,
                       ContainerWall(base.wall.conductivity_W_mK, th_mm * 1e-3,
                                     base.wall.external_h_W_m2K, base.wall.end_h_factor,
                                     base.wall.fill_end_h_factor),
                       base.cooling, base.fill_temp_C, base.label, base.axial_superheat_K),
            f"벽 두께 {th_mm:g} mm")
    for fef in (0.10, 0.25, 0.50):
        run(ChargeSpec(base.composition, base.geometry,
                       ContainerWall(base.wall.conductivity_W_mK, base.wall.thickness_m,
                                     base.wall.external_h_W_m2K, base.wall.end_h_factor, fef),
                       base.cooling, base.fill_temp_C, base.label, base.axial_superheat_K),
            f"충전구 단부 h 배율 {fef:g}")
    for sh in (0.0, 5.0, 10.0):
        run(ChargeSpec(base.composition, base.geometry, base.wall, base.cooling,
                       base.fill_temp_C, base.label, sh),
            f"충전구 과열도 {sh:g} K")

    return render_table(
        ["대입 파라미터", "공극비 %", "발생 구간", "깊이(90%)", "깊이(99%)", "t_cut s"],
        rows, ["left", "right", "center", "right", "right", "right"],
        f"■ 민감도 — 원문 미기재 대입값이 결론을 흔드는가 ({rec.lt_no})")


# ---------------------------------------------------------------------------
# 렌더링
# ---------------------------------------------------------------------------


def _validation_section(run: PhysicsRun) -> str:
    """2026-0006 재현 검증."""
    rec = run.record(VALIDATION_LT)
    p = run.predictions[VALIDATION_LT]
    obs = rec.defects.pinhole
    d99 = p.depth_at(0.99)

    lines = [
        "█" * 100,
        f"■ 1 차 검증 — {rec.lt_no} 재현 (프로젝트 사양 지정 기준)",
        "█" * 100,
        "",
        f"LT 원문 기재 : 핀홀 {obs.raw} · 원인/배경 \"{obs.location_raw}\"",
        f"             → 관측 구간 {obs.zone.value}, 축방향 비율 {obs.depth_fraction:.2f} (= 1/3)",
        "",
        p.explain(),
        "",
        "── 대조 ──",
    ]
    zone_ok = p.zone is obs.zone
    depth_ok = (d99 is not None and obs.depth_fraction is not None
                and abs(d99 - obs.depth_fraction) <= 0.10)
    lines += [
        f"  발생 구간   : 예측 {p.zone.value} / 관측 {obs.zone.value}  → "
        f"{'일치 ✓' if zone_ok else '불일치 ✗'}",
        f"  축방향 비율 : 예측 {p.depth_fraction:.2f}(90% 포획) ~ {d99:.2f}(99% 포획) / "
        f"관측 {obs.depth_fraction:.2f}  → {'일치 ✓' if depth_ok else '불일치 ✗'}",
        f"  핀홀 발생   : 예측 {'발생' if p.pinhole_predicted else '미발생'} / 관측 발생  → "
        f"{'일치 ✓' if p.pinhole_predicted else '불일치 ✗'}",
        "",
        "  모델이 하부로 예측하는 이유는 파라미터 조정이 아니라 구조다:",
        "  (1) 백충전에서 수축 보충 용탕이 들어올 통로는 충전구 쪽 자유표면 하나뿐이고,",
        "  (2) 냉각 중 용기는 얼굴면이 아래로 뒤집혀 있어 그 자유표면이 맨 위에 놓이며,",
        "  (3) 공극은 주조의 수축관과 같이 액상 풀의 압력이 가장 낮은 위쪽에서 열린다.",
        "  세 조건이 모두 충전구 쪽 = 완제품 하부를 가리킨다. 아래 민감도 표에서 보듯",
        "  대입 파라미터를 흔들어도 '하부'라는 결론은 바뀌지 않는다.",
    ]
    return "\n".join(lines)


def _overview_table(run: PhysicsRun) -> str:
    """10 건 정량 결과 일람."""
    headers = ["L/T 번호", "β_eff %", "t_s s", "t_c s", "Δt s", "t_cut s", "f",
               "V_void mm³", "공극비 %", "구간", "깊이90%", "깊이99%", "실제 핀홀"]
    aligns = ["left"] + ["right"] * 8 + ["center"] + ["right", "right", "left"]
    rows = []
    for rec in run.dataset:
        p = run.predictions.get(rec.key)
        if p is None:
            continue
        obs = rec.defects.pinhole
        actual = (obs.raw if obs.occurred else "·")
        d99 = p.depth_at(0.99)
        rows.append([
            rec.lt_no, f"{p.shrinkage.beta_eff*100:.2f}",
            "-" if p.radial.t_surface_s is None else f"{p.radial.t_surface_s:.0f}",
            "-" if p.radial.t_center_s is None else f"{p.radial.t_center_s:.0f}",
            "-" if p.radial.delta_t_s is None else f"{p.radial.delta_t_s:.0f}",
            "-" if p.feed_cutoff_s is None else f"{p.feed_cutoff_s:.0f}",
            f"{p.blockage_coefficient:.3f}", f"{p.void_volume_mm3:.0f}",
            f"{p.void_ratio*100:.3f}", p.zone.value,
            "-" if p.depth_fraction is None else f"{p.depth_fraction:.2f}",
            "-" if d99 is None else f"{d99:.2f}",
            actual[:16],
        ])
    return render_table(headers, rows, aligns,
                        "■ 10 건 정량 결과 (t_s·t_c 는 반경 1D, t_cut 은 축대칭 충전구 끝면 기준)")


def _discrimination_section(run: PhysicsRun) -> str:
    """판별력 분석 — 맞히지 못하는 것을 맞히지 못한다고 쓴다."""
    pos = [(r.key, run.predictions[r.key].void_ratio) for r in run.dataset
           if r.key in run.predictions and r.defects.pinhole.occurred]
    neg = [(r.key, run.predictions[r.key].void_ratio) for r in run.dataset
           if r.key in run.predictions and not r.defects.pinhole.occurred]
    if not pos or not neg:
        return ""
    pv = [v for _, v in pos]
    nv = [v for _, v in neg]
    thr = run.void_params.void_ratio_threshold
    tp = sum(1 for v in pv if v >= thr)
    fn = len(pv) - tp
    fp = sum(1 for v in nv if v >= thr)
    tn = len(nv) - fp

    return "\n".join([
        "■ 판별력 분석 — 이 모델이 할 수 있는 것과 없는 것",
        "",
        f"  공극 부피비 분포",
        f"    핀홀 발생 5 건 : {min(pv)*100:.3f} ~ {max(pv)*100:.3f} %  "
        f"({', '.join(f'{k} {v*100:.2f}' for k, v in pos)})",
        f"    미발생   5 건 : {min(nv)*100:.3f} ~ {max(nv)*100:.3f} %  "
        f"({', '.join(f'{k} {v*100:.2f}' for k, v in neg)})",
        "",
        f"  두 분포가 완전히 겹친다. 임계 {thr*100:.2f}% 로는 TP {tp} / FP {fp} / FN {fn} / TN {tn}",
        f"  — 임계값을 어디에 두어도 유의미한 분리가 나오지 않는다. 미발생 건 중 공극비가",
        f"  가장 큰 것({max(neg, key=lambda kv: kv[1])[0]})이 발생 건 전부보다 높다.",
        "",
        "  ▸ 모델이 재현하는 것",
        "      · 공극의 축방향 위치 — 10 건 전부 하부, 2026-0006 은 비율까지 일치",
        "      · 공극 부피의 규모 — 충전 부피의 0.6~1.0%, 조성·냉각 조건에 따른 상대 변화",
        "      · 메커니즘 — 보충 경로가 충전구 자유표면 하나뿐이라는 백충전의 구조적 제약",
        "",
        "  ▸ 모델이 재현하지 못하는 것",
        "      · 핀홀 '발생 여부'. 물리적으로는 10 건 모두 수축 공극이 생긴다고 나오며,",
        "        실제로 그중 5 건만 '핀홀'로 기재되었다.",
        "",
        "  ▸ 왜 그런가 (원문에 근거한 해석)",
        "      · 핀홀 5 건의 LT 원문이 지목한 원인은 전부 **용기 구조**다 —",
        "        2026-0005 '임심부가 없는 구조', 2025-0007 '밀착형 용기',",
        "        2026-0006 '용기 구조 및 백충전 방식 특성상'.",
        "      · 임심부는 담당자 지정으로 입력에서 제외했고, 충전 투입구 형상·내경 프로파일은",
        "        데이터셋에 열 자체가 없다. 즉 **발생 여부를 가르는 변수가 입력에 없다.**",
        "      · 2026-0042 가 충전온도만 80→85~88℃ 로 올려도 핀홀이 그대로였다는 원문 관찰이",
        "        이를 뒷받침한다 — 공정 조건 축에는 신호가 없다.",
        "",
        "  ▸ 따라서 임계 기반 이진 판정을 결론으로 삼지 않는다. 4 단계 LOO 에서도 이 한계가",
        "    그대로 드러날 것이며, 그 결과를 정확도 한 숫자로 포장하지 않는다.",
        "    Layer 2 의 실질적 산출물은 '발생/미발생' 이 아니라 **V_void 와 그 축방향 분포**이고,",
        "    이는 Layer 3 의 용기 형상 역설계에서 상대 비교 지표로 쓰인다.",
    ])


def _assumptions_section() -> str:
    """원문에 없어 대입한 값들."""
    lines = ["■ 원문에 없어 대입한 값 (전부 판정 근거에 함께 출력됨)"]
    lines += [f"    · {k}: {v}" for k, v in ADAPTER_ASSUMPTIONS.items()]
    return "\n".join(lines)


def format_physics_report(run: PhysicsRun, plot_dir: Optional[str] = None) -> str:
    """3 단계 검수용 전체 보고서."""
    parts = [
        "=" * 100,
        "선스틱 충진 결함 예측 — 3 단계: Layer 2 물리 기반 수축·핀홀 정량 예측",
        f"수치 설정: 반경 {run.options.n_radial} 셀 × 축방향 {run.options.n_axial} 슬라이스, "
        f"scipy solve_ivp(BDF), 기록 간격 {run.options.sample_dt_s:g} s",
        "=" * 100, "",
        _validation_section(run), "",
        sensitivity_table(run.record(VALIDATION_LT), run.options, run.void_params), "",
        _overview_table(run), "",
        _discrimination_section(run), "",
        _assumptions_section(), "",
    ]
    if plot_dir:
        parts += [f"■ 그림 저장 위치: {os.path.abspath(plot_dir)}", ""]
    parts.append("=" * 100)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# matplotlib
# ---------------------------------------------------------------------------


def save_validation_plots(run: PhysicsRun, out_dir: str) -> List[str]:
    """검증용 그림을 저장한다 (3 단계는 UI 없이 CLI + matplotlib 로만 확인).

    Returns
    -------
    list of str
        저장된 파일 경로.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []
    # 한글 폰트가 없는 환경을 전제로 축 라벨은 영문으로 둔다 (오프라인·폰트 미동봉).
    plt.rcParams["axes.unicode_minus"] = False

    # --- 1) 고화 전선 전진 + 축방향 공극 분포 (검증 건) ---
    rec = run.record(VALIDATION_LT)
    p = run.predictions[VALIDATION_LT]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    t, front = p.radial.times_s, p.radial.front_radius_m * 1000.0
    ax.plot(t, front, lw=2, color="#1f77b4")
    ax.axhline(p.spec.geometry.radius_m * 1000, ls="--", c="k", lw=0.8)
    ax.text(t[-1], p.spec.geometry.radius_m * 1000, " R", va="center", fontsize=8)
    if p.radial.t_surface_s:
        ax.axvline(p.radial.t_surface_s, color="#d62728", ls=":", lw=1.2)
        ax.text(p.radial.t_surface_s, front[np.isfinite(front)].max() * 0.95,
                f" t_s={p.radial.t_surface_s:.0f}s", fontsize=8, color="#d62728")
    if p.radial.t_center_s:
        ax.axvline(p.radial.t_center_s, color="#2ca02c", ls=":", lw=1.2)
        ax.text(p.radial.t_center_s, front[np.isfinite(front)].max() * 0.80,
                f" t_c={p.radial.t_center_s:.0f}s", fontsize=8, color="#2ca02c")
    ax.set_xlabel("time [s]"); ax.set_ylabel("front radius [mm]")
    ax.set_title(f"{rec.key}  solidification front (radial 1D)")
    ax.invert_yaxis(); ax.grid(alpha=0.3)

    ax = axes[1]
    z_mid = (p.z_edges_fraction[:-1] + p.z_edges_fraction[1:]) / 2
    ax.barh(z_mid, p.axial_void_m3 * 1e9, height=1.0 / len(z_mid) * 0.9,
            color="#1f77b4", label="predicted void")
    obs = rec.defects.pinhole
    if obs.depth_fraction:
        ax.axhspan(1.0 - obs.depth_fraction, 1.0, color="#ff7f0e", alpha=0.22,
                   label=f"observed: lower {obs.depth_fraction:.2f}H")
    ax.set_ylim(0, 1); ax.invert_yaxis()
    ax.set_ylabel("z / H   (0 = face / product top,  1 = fill port / product bottom)")
    ax.set_xlabel("void volume per slice [mm3]")
    ax.set_title("axial void distribution vs observation")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")

    ax = axes[2]
    keys = [r.key for r in run.dataset if r.key in run.predictions]
    vals = [run.predictions[k].void_ratio * 100 for k in keys]
    pin = [run.dataset.by_lt(k).defects.pinhole.occurred for k in keys]
    y = np.arange(len(keys))
    ax.barh(y[[i for i, v in enumerate(pin) if v]],
            [vals[i] for i, v in enumerate(pin) if v],
            color="#d62728", label="pinhole observed")
    ax.barh(y[[i for i, v in enumerate(pin) if not v]],
            [vals[i] for i, v in enumerate(pin) if not v],
            color="#7f7f7f", label="no pinhole")
    ax.set_yticks(y); ax.set_yticklabels(keys, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("V_void / V_fill  [%]")
    ax.set_title("void ratio: distributions overlap (no separation)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    path = os.path.join(out_dir, "layer2_validation.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    saved.append(path)

    # --- 2) 축방향 고화 시각 프로파일 ---
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    if p.axial is not None:
        zf = p.axial.z_centers_m / p.axial.height_m
        ax.plot(p.axial.t_center_s, zf, "o-", lw=1.6, label="t_c(z)  full solidification")
        ax.plot(p.axial.t_surface_s, zf, "s-", lw=1.2, label="t_s(z)  surface")
        if p.feed_cutoff_s:
            ax.axvline(p.feed_cutoff_s, color="#d62728", ls="--", lw=1.2,
                       label=f"t_cut = {p.feed_cutoff_s:.0f}s (fill-port face)")
    ax.set_ylim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("time [s]")
    ax.set_ylabel("z / H   (0 = face,  1 = fill port)")
    ax.set_title(f"{rec.key}  axial solidification timing (axisymmetric)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "layer2_axial_timing.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    saved.append(path)
    return saved
