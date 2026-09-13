"""열물성 및 고상분율 모델.

핵심은 :func:`solid_fraction` 이다. 왁스가 단일 융점이 아니라 **융점 분포**를 갖는다는
사실을 그대로 반영해, 각 융점 성분이 자기 융점 부근에서 순차적으로 굳는 것으로 본다.
이 곡선의 미분이 등가 비열법(apparent heat capacity)의 잠열 항이 되므로,
조성이 고화 속도에 직접 들어간다.

.. math::

    \\phi_s(T) = \\sum_j w_j \; \\mathrm{clamp}\\!\\left(
        \\frac{T_{m,j} + \\Delta/2 - T}{\\Delta}, 0, 1 \\right)

    c_{app}(T) = c_p + L_{wax} \\, x_{wax} \\, \\frac{d\\phi_s}{dT}

여기서 :math:`w_j` 는 왁스 내 성분 질량분율, :math:`\\Delta` 는 mushy zone 폭,
:math:`x_{wax}` 는 전체 처방 대비 왁스 질량분율이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .inputs import MeltComposition

__all__ = ["COMPONENT_DENSITY_KG_M3", "ThermalProperties", "solid_fraction",
           "d_solid_fraction_dT", "bulk_density", "volume_fractions", "apparent_heat_capacity",
           "conductivity"]

#: 성분군 밀도 (kg·m⁻³). 데이터 계층의 기하 추정과 같은 값을 쓴다.
COMPONENT_DENSITY_KG_M3 = {
    "wax": 900.0,
    "oil": 870.0,
    "water": 1000.0,
    "powder": 2200.0,
    "other": 1000.0,
}


@dataclass(frozen=True)
class ThermalProperties:
    """충전물 열물성. 전부 공개 물성표 대표값이며 캘리브레이션 파라미터로 노출한다.

    Attributes
    ----------
    k_liquid_W_mK:
        용융 상태 열전도율. 왁스·오일계 0.13~0.17.
    k_solid_W_mK:
        고화 상태 열전도율. 고체 파라핀 0.22~0.27.
    cp_J_kgK:
        현열 비열. 왁스·오일계 2000~2200.
    latent_heat_wax_J_kg:
        왁스 융해 잠열. 파라핀계 190~220 kJ/kg.
    mushy_width_K:
        한 융점 성분이 굳는 온도 폭 :math:`\\Delta`. 상용 왁스는 단일 융점이 아니라
        2~4 K 폭을 갖는다. 원장에 기재된 '녹는점'은 **완전 용융 온도**로 해석한다 —
        현장에서 "융점 이상으로 가온한다"고 말할 때의 그 온도다. 따라서 고화는
        :math:`T_m` 에서 시작해 :math:`T_m - \\Delta` 에서 완료된다.
    solid_fraction_threshold:
        고화 전선(front) 을 정의하는 고상분율 등고선. 관례대로 0.5 를 쓴다.
    feeding_cutoff_solid_fraction:
        **보충 차단 고상분율** (주조공학의 rigidity point). 고상분율이 이 값을 넘으면
        고체 골격이 연결되어 용탕이 더 이상 통과하지 못한다. 금속 주조에서는
        0.7~0.9 로 잡으며, 왁스-오일계도 같은 범위로 본다.
        0.5(coherency, 항복응력 발생)에서는 아직 mass feeding 이 가능하므로
        보충 차단 기준으로 쓰면 차단 시각이 비현실적으로 빨라진다.
    center_solid_threshold:
        중심 '완전 고화' 판정 고상분율.
    """

    k_liquid_W_mK: float = 0.15
    k_solid_W_mK: float = 0.25
    cp_J_kgK: float = 2100.0
    latent_heat_wax_J_kg: float = 200_000.0
    mushy_width_K: float = 3.0
    solid_fraction_threshold: float = 0.5
    feeding_cutoff_solid_fraction: float = 0.8
    center_solid_threshold: float = 0.95


def bulk_density(comp: MeltComposition) -> float:
    """조성으로부터 벌크 밀도 (kg·m⁻³) 를 역수 혼합법칙으로 추정한다.

    .. math:: \\frac{1}{\\rho} = \\sum_i \\frac{w_i}{\\rho_i}
    """
    w = comp.mass_fractions()
    inv = sum(f / COMPONENT_DENSITY_KG_M3[k] for k, f in w.items() if f > 0)
    return 1.0 / inv if inv > 0 else 1000.0


def volume_fractions(comp: MeltComposition) -> dict:
    """성분군별 부피분율. 파우더를 '비수축 고형분'으로 따로 떼어내는 데 쓴다."""
    w = comp.mass_fractions()
    rho = bulk_density(comp)
    return {k: f * rho / COMPONENT_DENSITY_KG_M3[k] for k, f in w.items()}


def solid_fraction(T_C, cuts: Sequence[Tuple[float, float]], mushy_width_K: float = 3.0):
    """온도에서의 **왁스 고상분율** (0~1).

    Parameters
    ----------
    T_C:
        온도 (℃). 스칼라 또는 ndarray.
    cuts:
        ``[(융점 ℃, 왁스 내 질량분율), …]``
        (:meth:`MeltComposition.wax_cut_weights` 의 출력).
    mushy_width_K:
        한 성분이 굳는 온도 폭.

    Returns
    -------
    float or ndarray
        왁스 중 고체인 비율. 전체 처방 기준이 아니라 **왁스 기준**이다.

    Notes
    -----
    융점이 서로 다른 성분이 순차적으로 굳으므로, 곡선은 계단을 완만하게 이은 형태가 된다.
    이것이 단일 융점 가정보다 중요한 이유: 충전온도가 최고 융점보다 낮으면
    (본 데이터셋 10 건 중 8 건이 해당) 충전 시점에 이미 :math:`\\phi_s > 0` 이다.
    """
    T = np.asarray(T_C, dtype=float)
    out = np.zeros_like(T)
    for mp, w in cuts:
        out = out + w * np.clip((mp - T) / mushy_width_K, 0.0, 1.0)
    return float(out) if np.isscalar(T_C) or out.ndim == 0 else out


def d_solid_fraction_dT(T_C, cuts: Sequence[Tuple[float, float]], mushy_width_K: float = 3.0):
    """:func:`solid_fraction` 의 온도 미분 (1/K, 음수).

    등가 비열법의 잠열 항 :math:`L x_{wax} |d\\phi_s/dT|` 에 쓴다.
    """
    T = np.asarray(T_C, dtype=float)
    out = np.zeros_like(T)
    for mp, w in cuts:
        inside = (T > mp - mushy_width_K) & (T < mp)
        out = out + np.where(inside, -w / mushy_width_K, 0.0)
    return float(out) if np.isscalar(T_C) or out.ndim == 0 else out


def apparent_heat_capacity(T_C, comp: MeltComposition, props: ThermalProperties):
    """등가 비열 :math:`c_{app}(T)` (J·kg⁻¹·K⁻¹).

    잠열은 왁스만 방출하므로 전체 처방 대비 왁스 질량분율을 곱한다. 왁스가 12% 인
    제형과 20% 인 제형의 잠열 부하가 크게 다르다는 점이 이 항으로 들어간다.
    """
    cuts = comp.wax_cut_weights()
    x_wax = comp.mass_fractions()["wax"]
    dphi = d_solid_fraction_dT(T_C, cuts, props.mushy_width_K)
    return props.cp_J_kgK + props.latent_heat_wax_J_kg * x_wax * np.abs(dphi)


def conductivity(T_C, comp: MeltComposition, props: ThermalProperties):
    """고상분율로 보간한 열전도율 (W·m⁻¹·K⁻¹)."""
    phi = solid_fraction(T_C, comp.wax_cut_weights(), props.mushy_width_K)
    return props.k_liquid_W_mK + (props.k_solid_W_mK - props.k_liquid_W_mK) * np.asarray(phi)
