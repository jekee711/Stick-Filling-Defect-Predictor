"""공극(핀홀) 부피 정량화와 축방향 분포 — Layer 2 의 최종 산출부.

가설과 그 수정
--------------
출발 가설은 "표면 고화 시각 :math:`t_s` 와 중심 완전 고화 시각 :math:`t_c` 의 시차에서
핀홀이 생긴다"이다. 여기에 백충전 구조가 주는 결정적 단서를 하나 더한다.

**반경 방향 외피가 먼저 굳어도 아직 공극은 생기지 않는다.** 내부 액상이 충전구 쪽
자유표면과 이어져 있는 한, 수축분만큼 자유표면이 가라앉으며 보충되기 때문이다.
그 결과는 내부 공동이 아니라 충전구 쪽 표면의 미세 함몰이다 — 실제로 본 데이터셋의
핀홀 5 건 중 어느 것도 얼굴면 함몰로 기록되지 않았다(함몰 0/10).

따라서 내부 공극이 생기기 시작하는 시점은 **충전구 쪽 끝면이 굳어 축방향 보충 경로가
닫히는 순간** :math:`t_{cut}` 이다. 그 이후의 수축분은 갈 곳이 없어 공극이 된다.

.. math::

    V_{void} = \\sum_{t > t_{cut}} \\beta_{eff}\\, \\Delta V_{solidified}(t)

공극의 위치 — 왜 하부인가
--------------------------
주조의 수축관(shrinkage pipe) 과 같은 원리다. 공극은 액상 풀(pool) 의 **압력이 가장 낮은
쪽**, 즉 자유표면에 가장 가까운 위쪽에서 열린다. 백충전에서 용기는 얼굴면이 아래로
가도록 뒤집힌 채 냉각되므로, 자유표면(충전구) 은 냉각 중 맨 위에 있고 완제품 기준으로는
**하부**다. 그래서 공극은 충전구 쪽 껍질 바로 아래에서 열려 아래로(= 완제품의 위쪽으로)
자라 들어간다.

구현은 매 시간 구간의 수축 결손을 **가장 높은 z(충전구 쪽)의 남은 액체부터** 채워 나가는
방식이다. 슬라이스의 수용 용량은 그 시각의 액체 부피를 넘지 못한다.
이 배분에는 조정 파라미터가 없다 — 위치는 열해석이 정하고, 총량은 β_eff 가 정한다.

보충 차단 계수 f
----------------
프로젝트 사양이 요구한 :math:`V_{void} = V_{fill}\\,\\beta_{eff}\\,f(t_c-t_s)` 형태도
:class:`SaturatingBlockage` 로 그대로 제공한다(반경 1D 만으로 빠르게 평가할 때 쓴다).
축방향 해석을 수행하면 위의 누적 배분이 기본이 되고, 그 결과로부터 역산한 f 를 함께 보고한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Tuple

import numpy as np

from ..data.schema import AxialZone
from .inputs import ChargeSpec
from .properties import ThermalProperties
from .shrinkage import ShrinkageParams, ShrinkageResult, effective_shrinkage
from .solidification import (AxialProfile, SolidificationResult, SolverOptions,
                             solve_axisymmetric, solve_radial)

__all__ = ["BlockageModel", "SaturatingBlockage", "TrappedShrinkageBlockage",
           "VoidParams", "VoidPrediction", "predict_void"]


class BlockageModel(Protocol):
    """보충 차단 계수 :math:`f` 모델 인터페이스 (반경 1D 전용 경로)."""

    name: str

    def coefficient(self, result: SolidificationResult) -> float:
        """고화 해석 결과로부터 차단 계수 (0~1) 를 산출한다."""
        ...

    def explain(self, result: SolidificationResult) -> str:
        """계수 산출 근거 문자열."""
        ...


@dataclass(frozen=True)
class SaturatingBlockage:
    """포화형 차단 계수 — 프로젝트 사양이 지정한 초기값.

    .. math:: f(\\Delta t) = \\frac{\\Delta t}{\\Delta t + \\tau}

    Attributes
    ----------
    tau_s:
        캘리브레이션 파라미터 (초). 시차가 :math:`\\tau` 일 때 f=0.5 가 된다.
        보충이 유지될 수 있는 특성 시간으로 해석한다.
    """

    tau_s: float = 300.0
    name: str = "포화형 f(Δt)=Δt/(Δt+τ)"

    def coefficient(self, result: SolidificationResult) -> float:
        """차단 계수."""
        dt = result.delta_t_s
        if dt is None:
            # 중심 완전 고화 미도달 = 냉각 시간 내내 액상이 남음 → 잔여 수축 전량 갇힘
            return 1.0 if result.t_surface_s is not None else 0.0
        return max(0.0, dt) / (max(0.0, dt) + self.tau_s)

    def explain(self, result: SolidificationResult) -> str:
        """근거 문자열."""
        dt = result.delta_t_s
        if dt is None:
            return (f"f = {self.coefficient(result):.3f} — 냉각 시간 내 중심 완전 고화 미도달 "
                    f"(τ={self.tau_s:g}s)")
        return (f"f = Δt/(Δt+τ) = {dt:.1f}/({dt:.1f}+{self.tau_s:g}) = "
                f"{self.coefficient(result):.3f}")


@dataclass(frozen=True)
class TrappedShrinkageBlockage:
    """갇힌 수축분 비율로 정의한 차단 계수 (자유 파라미터 없음).

    .. math:: f = \\frac{1 - \\bar{\\phi}_s(t_s)}{1 - \\bar{\\phi}_s(0)}

    :math:`t_s` 이전의 수축은 아직 열린 경로로 보충되고, 이후의 수축은 갇힌다.
    """

    name: str = "갇힌 수축분 f=(1−φ̄(t_s))/(1−φ̄(0))"

    @staticmethod
    def _volume_average(result: SolidificationResult, index: int) -> float:
        """부피가중 평균 고상분율 (균일 격자에서 셀 부피 ∝ r)."""
        w = result.radii_m / result.radii_m.sum()
        return float(np.dot(result.solid_fraction[index], w))

    def coefficient(self, result: SolidificationResult) -> float:
        """차단 계수."""
        if result.t_surface_s is None:
            return 0.0
        phi0 = self._volume_average(result, 0)
        idx = int(np.clip(np.searchsorted(result.times_s, result.t_surface_s),
                          0, len(result.times_s) - 1))
        phi_s = self._volume_average(result, idx)
        denom = 1.0 - phi0
        return 1.0 if denom <= 1e-9 else float(np.clip((1.0 - phi_s) / denom, 0.0, 1.0))

    def explain(self, result: SolidificationResult) -> str:
        """근거 문자열."""
        if result.t_surface_s is None:
            return "f = 0.000 — 표면 고화 미도달 (보충 경로가 닫히지 않음)"
        phi0 = self._volume_average(result, 0)
        idx = int(np.clip(np.searchsorted(result.times_s, result.t_surface_s),
                          0, len(result.times_s) - 1))
        phi_s = self._volume_average(result, idx)
        return (f"f = (1−φ̄(t_s))/(1−φ̄(0)) = (1−{phi_s:.3f})/(1−{phi0:.3f}) = "
                f"{self.coefficient(result):.3f}")


@dataclass(frozen=True)
class VoidParams:
    """공극 모델 파라미터.

    Attributes
    ----------
    blockage:
        반경 1D 전용 경로에서 쓸 차단 계수 모델.
    capture_fraction:
        핀홀 침투 깊이를 정의할 공극 질량 비율. 충전구 쪽 끝에서부터 누적해
        이 비율을 담는 깊이를 '핀홀 깊이'로 본다 (LT 원문의 '깊이 1/2' 와 같은 의미).
    significant_density_ratio:
        '발생 구간'으로 볼 공극 밀도 하한 (최대 슬라이스 대비 비율).
        침투 깊이가 임계값 선택에 민감하므로, 임계값에 덜 의존하는 구간 지표를 함께 낸다.
    void_ratio_threshold:
        핀홀 '발생'으로 판정할 공극 부피비 (V_void/V_fill).
        **4 단계 LOO 검증에서 결정하는 캘리브레이션 파라미터**이며,
        여기 기본값은 아직 검증되지 않은 잠정값이다.
    """

    blockage: BlockageModel = field(default_factory=SaturatingBlockage)
    capture_fraction: float = 0.90
    significant_density_ratio: float = 0.05
    void_ratio_threshold: float = 0.004


@dataclass(frozen=True)
class VoidPrediction:
    """공극 예측 결과. 모든 중간값을 보관해 근거를 되짚을 수 있게 한다."""

    spec: ChargeSpec
    shrinkage: ShrinkageResult
    radial: SolidificationResult
    axial: Optional[AxialProfile]
    feed_cutoff_s: Optional[float]
    blockage_coefficient: float
    void_volume_m3: float
    void_ratio: float                     #: V_void / V_fill
    pinhole_predicted: bool
    axial_void_m3: np.ndarray             #: 슬라이스별 공극 부피 (z=0 얼굴면 → z=H 충전구)
    z_edges_fraction: np.ndarray          #: 슬라이스 경계 z/H
    depth_mm: Optional[float]             #: 충전구 끝에서부터의 핀홀 침투 깊이
    depth_fraction: Optional[float]       #: 스틱 높이 대비 비율
    span_fraction: Optional[float]        #: 유의 발생 구간의 길이 비율
    zone: AxialZone
    params: VoidParams
    source: str = "축대칭"                #: '축대칭' 또는 '반경 1D'

    @property
    def void_volume_mm3(self) -> float:
        """공극 부피 (mm³)."""
        return self.void_volume_m3 * 1e9

    def depth_at(self, fraction: float) -> Optional[float]:
        """충전구 끝에서 누적 공극이 ``fraction`` 에 도달하는 깊이 비율.

        침투 깊이가 포획 비율 선택에 얼마나 민감한지 보여주기 위해 노출한다.
        """
        if self.axial_void_m3.size == 0 or self.axial_void_m3.sum() <= 0:
            return None
        rev = self.axial_void_m3[::-1]
        cum = np.cumsum(rev) / rev.sum()
        idx = int(np.argmax(cum >= fraction))
        return (idx + 1) / len(rev)

    def explain(self) -> str:
        """수식·파라미터·중간값을 모두 드러내는 근거 문자열."""
        g = self.spec.geometry
        out = [
            f"■ 입력  {self.spec.summary()}",
            "",
            "■ 1) 유효 수축률 β_eff",
            self.shrinkage.explain(),
            "",
            "■ 2) 반경 방향 고화 (1D Stefan, 등가 비열법, scipy BDF)",
            self.radial.explain(),
            "",
            "■ 3) 보충 경로 차단",
        ]
        if self.feed_cutoff_s is not None:
            out += [
                f"백충전의 보충 경로는 충전구 쪽 자유표면 하나뿐이다. 반경 외피가 굳어도 "
                f"내부 액상은 자유표면과 이어져 보충되며(표면 함몰로 나타난다), 공극은 "
                f"충전구 끝면이 굳는 순간부터 생긴다.",
                f"t_cut (z=H 끝면 φ̄_s ≥ "
                f"{self.radial.props.feeding_cutoff_solid_fraction:g}) = {self.feed_cutoff_s:.1f} s",
            ]
        else:
            out.append(f"모델: {self.params.blockage.name}")
            out.append(self.params.blockage.explain(self.radial))
        out += [
            "",
            "■ 4) 공극 부피",
            f"V_fill = πR²H = π×({g.radius_m*1000:.2f}mm)²×{g.height_m*1000:.2f}mm "
            f"= {g.volume_m3*1e9:.0f} mm³",
        ]
        if self.source == "축대칭":
            out.append(f"V_void = Σ_(t>t_cut) β_eff·ΔV_고화 = {self.void_volume_mm3:.1f} mm³ "
                       f"(β_eff={self.shrinkage.beta_eff:.5f}, 역산 f={self.blockage_coefficient:.3f})")
        else:
            out.append(f"V_void = V_fill × β_eff × f = {g.volume_m3*1e9:.0f} × "
                       f"{self.shrinkage.beta_eff:.5f} × {self.blockage_coefficient:.3f} "
                       f"= {self.void_volume_mm3:.1f} mm³")
        out.append(f"공극 부피비 V_void/V_fill = {self.void_ratio*100:.3f} %  "
                   f"(판정 임계 {self.params.void_ratio_threshold*100:.2f} %) → "
                   f"핀홀 {'발생 예측' if self.pinhole_predicted else '미발생 예측'}")
        if self.depth_fraction is not None:
            out += [
                "",
                "■ 5) 축방향 분포 (z=0 얼굴면/완제품 상부, z=H 충전구/완제품 하부)",
                f"발생 구간 = {self.zone.value}",
                f"침투 깊이 (충전구 끝 기준, 공극의 {self.params.capture_fraction:.0%} 포함) "
                f"= {self.depth_fraction:.2f}·H = {self.depth_mm:.1f} mm "
                f"≈ 1/{1/max(self.depth_fraction,1e-9):.1f}",
                f"유의 발생 구간 길이 (피크 대비 "
                f"{self.params.significant_density_ratio:.0%} 이상) = {self.span_fraction:.2f}·H",
                "포획 비율 민감도: " + ", ".join(
                    f"{q:.0%}→{self.depth_at(q):.2f}H" for q in (0.5, 0.75, 0.9, 0.95, 0.99)
                    if self.depth_at(q) is not None),
            ]
        return "\n".join(out)


def _zone_of(lo: float, hi: float) -> AxialZone:
    """구간 [lo, hi] (0=얼굴면/상부, 1=충전구/하부) 에 대응하는 축방향 구간 라벨."""
    if hi - lo >= 0.75:
        return AxialZone.WHOLE
    center = 0.5 * (lo + hi)
    if center < 1.0 / 3.0:
        return AxialZone.UPPER
    if center < 2.0 / 3.0:
        return AxialZone.MIDDLE
    return AxialZone.LOWER


def _pipe_allocation(axial: AxialProfile, beta_eff: float,
                     cutoff_s: float) -> np.ndarray:
    """수축 결손을 충전구 쪽부터 아래로 채워 넣는 누적 배분 (수축관 모델).

    매 시간 구간에서 고화된 부피 :math:`\\Delta V` 가 만드는 결손
    :math:`\\beta_{eff}\\Delta V` 를, **가장 높은 z(충전구 쪽) 의 남은 액체부터**
    순서대로 채운다. 각 슬라이스가 받을 수 있는 양은 그 시각의 액체 부피를 넘지 못한다.

    Parameters
    ----------
    axial:
        축대칭 해석 결과.
    beta_eff:
        유효 수축률.
    cutoff_s:
        보충 경로 차단 시각. 이 이후의 고화분만 공극이 된다.

    Returns
    -------
    ndarray
        슬라이스별 공극 부피 (m³), 길이 n_z (z=0 얼굴면 → z=H 충전구).
    """
    liq = axial.slice_liquid_volume_m3()            # (n_t, n_z)
    times = axial.times_s
    n_z = liq.shape[1]
    void = np.zeros(n_z)
    start = int(np.searchsorted(times, cutoff_s, side="left"))
    for i in range(max(start, 1), len(times)):
        solidified = float(np.sum(np.clip(liq[i - 1] - liq[i], 0.0, None)))
        if solidified <= 0.0:
            continue
        deficit = beta_eff * solidified
        for j in range(n_z - 1, -1, -1):            # 충전구(z=H) 쪽부터
            capacity = max(0.0, liq[i][j] - void[j])
            take = min(deficit, capacity)
            void[j] += take
            deficit -= take
            if deficit <= 1e-18:
                break
    return void


def predict_void(spec: ChargeSpec,
                 shrinkage_params: Optional[ShrinkageParams] = None,
                 thermal_props: Optional[ThermalProperties] = None,
                 solver_options: Optional[SolverOptions] = None,
                 void_params: Optional[VoidParams] = None,
                 with_axial: bool = True) -> VoidPrediction:
    """공극 부피와 축방향 분포를 예측한다.

    Parameters
    ----------
    spec:
        충전분 사양.
    shrinkage_params, thermal_props, solver_options, void_params:
        각 하위 모델의 파라미터. 생략 시 기본값.
    with_axial:
        축대칭 해석 수행 여부. ``False`` 면 반경 1D 만 풀고
        :attr:`VoidParams.blockage` 모델로 부피만 산출한다 (반복 계산용 빠른 경로).

    Returns
    -------
    VoidPrediction
    """
    void_params = void_params or VoidParams()
    props = thermal_props or ThermalProperties()
    options = solver_options or SolverOptions()

    shrink = effective_shrinkage(spec.composition, shrinkage_params)
    radial = solve_radial(spec.composition, spec.geometry, spec.wall, spec.cooling,
                          spec.fill_temp_C, props=props, options=options)
    v_fill = spec.geometry.volume_m3

    if not with_axial:
        f = void_params.blockage.coefficient(radial)
        v_void = v_fill * shrink.beta_eff * f
        return VoidPrediction(
            spec=spec, shrinkage=shrink, radial=radial, axial=None, feed_cutoff_s=None,
            blockage_coefficient=f, void_volume_m3=v_void,
            void_ratio=v_void / v_fill if v_fill else 0.0,
            pinhole_predicted=(v_void / v_fill if v_fill else 0.0) >= void_params.void_ratio_threshold,
            axial_void_m3=np.zeros(0), z_edges_fraction=np.zeros(0),
            depth_mm=None, depth_fraction=None, span_fraction=None,
            zone=AxialZone.UNKNOWN, params=void_params, source="반경 1D",
        )

    axial = solve_axisymmetric(spec, props=props, options=options)
    cutoff = axial.feeding_cutoff_time_s(props.feeding_cutoff_solid_fraction)

    if cutoff is None:
        # 해석 시간 내에 충전구 끝면이 굳지 않음 → 보충 경로가 끝까지 열려 있었다.
        void = np.zeros(len(axial.slices))
    else:
        void = _pipe_allocation(axial, shrink.beta_eff, cutoff)

    v_void = float(void.sum())
    ratio = v_void / v_fill if v_fill else 0.0
    n_z = len(void)
    z_edges = np.arange(n_z + 1) / n_z

    depth_fraction = depth_mm = span_fraction = None
    zone = AxialZone.UNKNOWN
    if v_void > 0:
        rev = void[::-1]
        cum = np.cumsum(rev) / rev.sum()
        idx = int(np.argmax(cum >= void_params.capture_fraction))
        depth_fraction = (idx + 1) / n_z
        depth_mm = depth_fraction * axial.height_m * 1000.0
        significant = void >= void_params.significant_density_ratio * void.max()
        lo = float(np.argmax(significant)) / n_z
        hi = float(n_z - np.argmax(significant[::-1])) / n_z
        span_fraction = hi - lo
        zone = _zone_of(lo, hi)

    return VoidPrediction(
        spec=spec, shrinkage=shrink, radial=radial, axial=axial, feed_cutoff_s=cutoff,
        blockage_coefficient=(ratio / shrink.beta_eff) if shrink.beta_eff > 0 else 0.0,
        void_volume_m3=v_void, void_ratio=ratio,
        pinhole_predicted=ratio >= void_params.void_ratio_threshold,
        axial_void_m3=void, z_edges_fraction=z_edges,
        depth_mm=depth_mm, depth_fraction=depth_fraction, span_fraction=span_fraction,
        zone=zone, params=void_params, source="축대칭",
    )
