"""충전물 기하(직경·부피) 추정.

LT/CT 원문에는 **용기 깊이만** 있고 내경이 없다. 그런데 Layer 2 의 반경 방향
고화 열전달은 반경에 제곱으로 의존하므로 직경을 반드시 확보해야 한다.
여기서는 ``실충전량(g) → 벌크 밀도 → 충전 부피 → 단면적 → 직경`` 순으로 역산한다.

추정이지 측정이 아니다. 따라서
:class:`~stick_defect_predictor.data.schema.StickGeometry` 는 출처를
``DERIVED`` 로 표시하고 계산 근거 문구를 함께 보관한다.
"""

from __future__ import annotations

import math
from typing import Optional

from .schema import Formulation, StickGeometry, ValueSource

__all__ = ["COMPONENT_DENSITY_G_CM3", "estimate_bulk_density", "estimate_geometry"]

#: 성분군별 대표 밀도 (g·cm⁻³, 25℃ 고화 상태 기준).
#:
#: * wax   0.90 — 탄화수소계/에스터계 왁스 고체 밀도 통상 0.88~0.93
#: * oil   0.87 — 에스터·탄화수소 오일 통상 0.85~0.92
#: * water 1.00
#: * powder 2.20 — 무기 자외선차단제(TiO2·ZnO)와 유기 파우더(실리카·나일론) 혼합 대표값.
#:   파우더 비중은 배합 상세가 없어 불확실성이 가장 크지만, 배합비가 3~23% 로 작아
#:   직경 추정에 미치는 영향은 ±1 mm 이내다(:func:`estimate_bulk_density` 주석 참조).
#: * other 1.00 — 계면활성제·활성성분·향 등 잔부
COMPONENT_DENSITY_G_CM3 = {
    "wax": 0.90,
    "oil": 0.87,
    "water": 1.00,
    "powder": 2.20,
    "other": 1.00,
}


def estimate_bulk_density(formulation: Formulation) -> float:
    """조성으로부터 벌크 밀도를 추정한다 (역수 혼합법칙).

    .. math::

        \\frac{1}{\\rho_{bulk}} = \\sum_i \\frac{w_i}{\\rho_i}

    여기서 :math:`w_i` 는 성분군 질량분율, :math:`\\rho_i` 는
    :data:`COMPONENT_DENSITY_G_CM3` 의 대표 밀도다.

    Parameters
    ----------
    formulation:
        제형 조성.

    Returns
    -------
    float
        벌크 밀도 (g·cm⁻³).

    Notes
    -----
    파우더 밀도를 1.8 → 2.6 으로 바꿔도 본 데이터셋 10 건의 추정 직경 변화는
    최대 0.6 mm 다. 반면 파우더 배합비 자체(3~23%)의 차이는 밀도를
    0.95~1.03 범위로 움직이므로, 조성별 상대 비교에는 충분한 해상도를 가진다.
    """
    f = formulation
    fractions = {
        "wax": f.wax.total_pct / 100.0,
        "oil": f.oil_pct / 100.0,
        "powder": f.powder_pct / 100.0,
        "water": f.water_pct / 100.0,
        "other": max(f.balance_pct, 0.0) / 100.0,
    }
    inv = sum(w / COMPONENT_DENSITY_G_CM3[k] for k, w in fractions.items() if w > 0)
    total_w = sum(fractions.values())
    if inv <= 0 or total_w <= 0:
        return 1.0
    # 분율 합이 1 이 아니면(원문 조성 합계 오차) 정규화해 밀도 편향을 막는다.
    return total_w / inv


def estimate_geometry(
    formulation: Formulation,
    fill_mass_g: Optional[float],
    depth_mm: Optional[float],
) -> StickGeometry:
    """충전 질량·깊이·조성으로부터 스틱 기하를 추정한다.

    .. math::

        V = \\frac{m}{\\rho_{bulk}}, \\qquad
        A = \\frac{V}{h}, \\qquad
        d = 2\\sqrt{\\frac{A}{\\pi}}

    단면은 원형으로 가정한다. 실물은 타원·각형도 있으나, 반경 방향 1D 고화
    모델이 요구하는 것은 **등가 반경**이므로 동일 단면적의 원 직경으로 환산하는
    것이 물리적으로 타당하다.

    Parameters
    ----------
    formulation:
        제형 조성 (밀도 추정용).
    fill_mass_g:
        실충전량 (g). ``None`` 이면 직경·부피를 추정하지 않는다.
    depth_mm:
        충전 깊이 (mm). ``None`` 이면 직경을 추정하지 않는다.

    Returns
    -------
    StickGeometry
        추정 결과. 계산 근거 문구를 ``basis`` 에 담는다.
    """
    rho = estimate_bulk_density(formulation)
    if fill_mass_g is None:
        return StickGeometry(
            fill_mass_g=float("nan"), bulk_density_g_cm3=rho,
            fill_volume_cm3=float("nan"), depth_mm=depth_mm, diameter_mm=None,
            source=ValueSource.MISSING, basis="실충전량 미기재 → 기하 추정 불가",
        )

    volume_cm3 = fill_mass_g / rho
    diameter_mm: Optional[float] = None
    basis = (f"ρ={rho:.3f} g/cm³ (혼합법칙), V=m/ρ={volume_cm3:.2f} cm³")
    if depth_mm and depth_mm > 0:
        area_cm2 = volume_cm3 / (depth_mm / 10.0)
        diameter_mm = 2.0 * math.sqrt(area_cm2 / math.pi) * 10.0
        basis += f", A=V/h={area_cm2:.2f} cm², d=2√(A/π)={diameter_mm:.1f} mm (원형 단면 가정)"
    else:
        basis += ", 용기 깊이 미기재 → 직경 추정 불가"

    return StickGeometry(
        fill_mass_g=fill_mass_g,
        bulk_density_g_cm3=rho,
        fill_volume_cm3=volume_cm3,
        depth_mm=depth_mm,
        diameter_mm=diameter_mm,
        source=ValueSource.DERIVED,
        basis=basis,
    )
