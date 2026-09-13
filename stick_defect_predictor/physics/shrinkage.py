"""왁스 유효 결정화 수축률 β_eff.

핀홀은 결정화 수축이 만든 부피 결손이 보충되지 못해 남은 것이다. 따라서 공극 예측의
출발점은 "이 처방이 고화되면서 부피가 몇 % 줄어드는가"다.

모델
----
.. math::

    \\beta_{eff} = \\underbrace{\\sum_j \\varphi^{vol}_{wax,j}\\,\\beta_j(T_{m,j})}_{결정화\\ 수축}
                 + \\underbrace{\\varphi^{vol}_{oil}\\,\\alpha_{oil}\\,\\Delta T_{sol}}_{포획\\ 오일\\ 열수축}

* :math:`\\varphi^{vol}` 은 **부피분율**이다. 질량 배합비를 성분 밀도로 나눠 환산한다 —
  수축은 부피 현상이므로 질량비를 그대로 쓰면 파우더(밀도 2.2)가 과대 반영된다.
* :math:`\\beta_j` 는 융점별 왁스의 고액 수축률. 탄화수소계 왁스의 문헌값 10~15 vol%
  범위를 융점에 선형 대응시킨다. 고융점 왁스일수록 사슬이 길고 결정 규칙성이 높아
  액상↔결정상 밀도차가 크다.
* **파우더와 물은 수축에 기여하지 않는다.** 파우더는 비수축 고형분(프로젝트 사양 지정),
  물은 냉각 구간(-5~+4℃, 4~6 분)에서 유화 액적이 과냉 상태로 남아 동결하지 않는 것으로
  본다. 둘 다 부피분율 계산을 통해 '왁스를 희석하는' 효과로만 들어간다.
* 포획 오일 항: 왁스 결정 네트워크에 갇힌 오일은 고화 후에도 함께 식으며 열수축한다.
  보충이 이미 차단된 뒤의 수축이므로 공극에 기여한다.

모든 계수는 :class:`ShrinkageParams` 로 노출되어 캘리브레이션 대상이 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .inputs import MeltComposition
from .properties import volume_fractions

__all__ = ["ShrinkageParams", "ShrinkageResult", "wax_cut_shrinkage", "effective_shrinkage"]


@dataclass(frozen=True)
class ShrinkageParams:
    """수축률 모델 파라미터.

    Attributes
    ----------
    beta_low / beta_high:
        저융점 기준 온도와 고융점 기준 온도에서의 고액 수축률 (부피분율).
        탄화수소계 왁스 문헌 범위 0.10~0.15 를 그대로 쓴다.
    mp_low_C / mp_high_C:
        위 두 수축률에 대응하는 기준 융점 (℃). 그 사이는 선형 보간, 바깥은 고정.
    oil_thermal_expansion_1K:
        오일 체적 열팽창계수 (1/K). 에스터·탄화수소 오일 7~9 ×10⁻⁴.
    solidification_span_K:
        보충 차단 이후 충전물이 더 식는 온도 폭 (K). 포획 오일 열수축 항의 ΔT.
        기본값은 고화 완료 온도(≈80℃)에서 냉각 설정온도 부근(≈0℃)까지의 실효 구간.
    oil_entrapment_fraction:
        오일 중 왁스 결정 네트워크에 갇혀 함께 수축하는 비율 (0~1).
        오일/왁스 비가 3 이상인 본 데이터셋 제형에서는 상당량이 자유 오일로 남아
        보충에 참여하므로 1 보다 작다.
    """

    beta_low: float = 0.10
    beta_high: float = 0.15
    mp_low_C: float = 60.0
    mp_high_C: float = 92.0
    oil_thermal_expansion_1K: float = 8.0e-4
    solidification_span_K: float = 60.0
    oil_entrapment_fraction: float = 0.35


@dataclass(frozen=True)
class ShrinkageResult:
    """β_eff 계산 결과와 그 분해 — 판정 근거로 그대로 출력한다."""

    beta_eff: float                       #: 유효 수축률 (부피분율)
    beta_crystallization: float           #: 결정화 수축 기여분
    beta_oil_thermal: float               #: 포획 오일 열수축 기여분
    volume_fractions: Dict[str, float]    #: 성분군 부피분율
    per_cut: List[Tuple[float, float, float]]  #: (융점, 부피분율, β_j)
    params: ShrinkageParams = field(default_factory=ShrinkageParams)

    def explain(self) -> str:
        """수식과 대입값을 그대로 보여주는 근거 문자열."""
        lines = ["β_eff = Σ_j φ_vol,wax_j · β_j(T_m,j)  +  φ_vol,oil · f_ent · α_oil · ΔT_sol"]
        for mp, phi, beta in self.per_cut:
            lines.append(f"    왁스 {mp:g}℃ : φ_vol={phi:.4f} × β={beta:.3f} = {phi*beta:.5f}")
        lines.append(f"    결정화 수축 소계 = {self.beta_crystallization:.5f} "
                     f"({self.beta_crystallization*100:.2f} vol%)")
        p = self.params
        lines.append(
            f"    포획 오일 : φ_vol,oil={self.volume_fractions['oil']:.4f} × "
            f"f_ent={p.oil_entrapment_fraction:g} × α={p.oil_thermal_expansion_1K:g}/K × "
            f"ΔT={p.solidification_span_K:g}K = {self.beta_oil_thermal:.5f}")
        lines.append(f"    파우더 φ_vol={self.volume_fractions['powder']:.4f} · "
                     f"물 φ_vol={self.volume_fractions['water']:.4f} → 수축 기여 0 (비수축 상)")
        lines.append(f"  β_eff = {self.beta_eff:.5f} = {self.beta_eff*100:.2f} vol%")
        return "\n".join(lines)


def wax_cut_shrinkage(melting_point_C: float, params: ShrinkageParams) -> float:
    """융점에 따른 왁스 고액 수축률 :math:`\\beta_j` (부피분율).

    문헌값 10~15 vol% 를 융점 :data:`ShrinkageParams.mp_low_C` ~
    :data:`ShrinkageParams.mp_high_C` 구간에 선형 대응시키고, 구간 밖은 양끝 값으로 고정한다.

    Parameters
    ----------
    melting_point_C:
        왁스 융점 (℃).
    params:
        모델 파라미터.

    Returns
    -------
    float
        해당 왁스의 고액 수축률.
    """
    lo, hi = params.mp_low_C, params.mp_high_C
    if hi <= lo:
        return params.beta_low
    t = (melting_point_C - lo) / (hi - lo)
    t = min(1.0, max(0.0, t))
    return params.beta_low + (params.beta_high - params.beta_low) * t


def effective_shrinkage(comp: MeltComposition,
                        params: ShrinkageParams | None = None) -> ShrinkageResult:
    """조성으로부터 유효 결정화 수축률 β_eff 를 계산한다.

    Parameters
    ----------
    comp:
        용탕 조성.
    params:
        모델 파라미터. 생략하면 기본값.

    Returns
    -------
    ShrinkageResult
        β_eff 와 그 분해. :meth:`ShrinkageResult.explain` 으로 근거를 출력할 수 있다.

    Examples
    --------
    >>> from stick_defect_predictor.physics.inputs import MeltComposition, WaxCut
    >>> comp = MeltComposition((WaxCut(84, 7.1), WaxCut(88, 3.5), WaxCut(86, 2.0)),
    ...                        oil_pct=50, powder_pct=3, water_pct=28)
    >>> round(effective_shrinkage(comp).beta_eff, 4)
    0.0273
    """
    params = params or ShrinkageParams()
    vf = volume_fractions(comp)
    wax_vf_total = vf["wax"]
    cuts = comp.wax_cut_weights()

    per_cut: List[Tuple[float, float, float]] = []
    beta_cryst = 0.0
    for mp, w_mass in cuts:
        # 왁스 성분 간 밀도차는 무시할 수준이므로 왁스 내 질량분율 = 부피분율로 본다.
        phi = wax_vf_total * w_mass
        beta_j = wax_cut_shrinkage(mp, params)
        beta_cryst += phi * beta_j
        per_cut.append((mp, phi, beta_j))

    beta_oil = (vf["oil"] * params.oil_entrapment_fraction
                * params.oil_thermal_expansion_1K * params.solidification_span_K)

    return ShrinkageResult(
        beta_eff=beta_cryst + beta_oil,
        beta_crystallization=beta_cryst,
        beta_oil_thermal=beta_oil,
        volume_fractions=vf,
        per_cut=per_cut,
        params=params,
    )
