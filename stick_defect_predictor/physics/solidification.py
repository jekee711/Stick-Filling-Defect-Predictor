"""반경 방향 1D 고화 열전달 (Stefan 문제) — 등가 비열법 + scipy 적분.

지배 방정식
-----------
원기둥 좌표에서 반경 방향 1D 열전도. 잠열은 등가 비열법으로 처리한다.

.. math::

    \\rho\\, c_{app}(T)\\, \\frac{\\partial T}{\\partial t}
      = \\frac{1}{r}\\frac{\\partial}{\\partial r}\\!\\left( k(T)\\, r\\, \\frac{\\partial T}{\\partial r} \\right)

경계조건
--------
* :math:`r=0` — 축대칭 (단열)
* :math:`r=R` — 용기 벽 + 외부 냉매 직렬 저항

  .. math::
     -k\\left.\\frac{\\partial T}{\\partial r}\\right|_{R} = U\\,(T_R - T_{env}(t)),
     \\qquad \\frac{1}{U} = \\frac{\\delta_{wall}}{k_{wall}} + \\frac{1}{h_{ext}}

  :math:`T_{env}(t)` 는 냉각 프로파일(실온 서냉 → 영하 챔버)의 계단 함수다.

이산화
------
반경 방향 유한체적(cell-centered). 셀 :math:`i` 의 부피 :math:`V_i = \\pi(r_{i+1/2}^2-r_{i-1/2}^2) dz`,
면적 :math:`A_{i\\pm1/2} = 2\\pi r_{i\\pm1/2} dz`. 면 열전도율은 조화평균으로 잡아
액상–고상 경계에서 열저항이 과소평가되지 않게 한다.

시간 적분은 :func:`scipy.integrate.solve_ivp` 의 BDF (강성 문제용 후진차분) 를 쓴다.
등가 비열이 mushy zone 에서 3~4 배로 치솟아 문제가 강성이 되기 때문이다.

산출물
------
* :math:`t_s` — **표면 고화 시각**. 최외곽 셀의 고상분율이 임계값(기본 0.5)에 도달하는 시각.
  왁스–오일계는 고상분율 0.5 부근에서 항복응력이 생겨 유동이 멈춘다 → 보충 경로 차단 시점.
* :math:`t_c` — **중심 완전 고화 시각**. 중심 셀 고상분율이 임계값(기본 0.95)에 도달하는 시각.
* 고화 전선 :math:`r_f(t)` — 고상분율 0.5 등고선의 반경 위치.

축방향 확장(:func:`solve_axisymmetric`)은 같은 지배 방정식에 축방향 전도항과
양 단부 경계를 더한 2D 축대칭 문제다. 백충전의 축방향 온도 기울기와 얼굴면/충전구의
서로 다른 열전달이 여기서 들어간다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from .inputs import ChargeSpec, CoolingSchedule, ContainerWall, Geometry, MeltComposition
from .properties import (ThermalProperties, apparent_heat_capacity, bulk_density,
                         conductivity, solid_fraction)

__all__ = ["SolverOptions", "SolidificationResult", "AxialSlice", "AxialProfile",
           "solve_radial", "solve_axisymmetric"]


@dataclass(frozen=True)
class SolverOptions:
    """수치 해법 설정.

    Attributes
    ----------
    n_radial:
        반경 방향 셀 수. 24 면 R=15 mm 기준 셀 두께 0.6 mm 로, 고화 전선 추적에 충분하다.
    n_axial:
        축방향 슬라이스 수 (:func:`solve_axial_profile` 전용).
    max_time_s:
        적분 상한. 냉각 프로파일 총 시간에 여유를 더해 잡는다.
    sample_dt_s:
        해를 기록할 간격 (초).
    rtol / atol:
        solve_ivp 허용오차.
    axial_conduction:
        (구버전 호환용 플래그. 2D 축대칭 해석은 축방향 전도를 항상 포함한다.)
    """

    n_radial: int = 24
    n_axial: int = 15
    max_time_s: Optional[float] = None
    sample_dt_s: float = 2.0
    rtol: float = 1e-5
    atol: float = 1e-3
    axial_conduction: bool = True


@dataclass(frozen=True)
class SolidificationResult:
    """반경 방향 1D 고화 해석 결과."""

    times_s: np.ndarray            #: 기록 시각 (n_t,)
    radii_m: np.ndarray            #: 셀 중심 반경 (n_r,)
    temperature_C: np.ndarray      #: 온도장 (n_t, n_r)
    solid_fraction: np.ndarray     #: 고상분율장 (n_t, n_r)
    front_radius_m: np.ndarray     #: 고화 전선 위치 (n_t,) — 미형성 시 NaN
    t_surface_s: Optional[float]   #: 표면 고화 시각 t_s (보충 차단 고상분율 기준)
    t_center_s: Optional[float]    #: 중심 완전 고화 시각 t_c
    initial_solid_fraction: float  #: 충전 시점 고상분율 (충전온도 < 최고 융점이면 > 0)
    density_kg_m3: float
    props: ThermalProperties
    notes: List[str] = field(default_factory=list)

    @property
    def delta_t_s(self) -> Optional[float]:
        """고화 시차 :math:`t_c - t_s`. 둘 중 하나라도 미도달이면 ``None``."""
        if self.t_surface_s is None or self.t_center_s is None:
            return None
        return self.t_center_s - self.t_surface_s

    def explain(self) -> str:
        """근거 출력용 요약."""
        ts = "미도달" if self.t_surface_s is None else f"{self.t_surface_s:.1f} s"
        tc = "미도달" if self.t_center_s is None else f"{self.t_center_s:.1f} s"
        dt = "-" if self.delta_t_s is None else f"{self.delta_t_s:.1f} s"
        out = [
            f"표면 고화 t_s (φ_s≥{self.props.feeding_cutoff_solid_fraction:g} at r=R) = {ts}",
            f"중심 완전 고화 t_c (φ_s≥{self.props.center_solid_threshold:g} at r=0) = {tc}",
            f"고화 시차 Δt = t_c − t_s = {dt}",
            f"충전 시점 고상분율 φ_s(T_fill) = {self.initial_solid_fraction:.3f}",
            f"벌크 밀도 ρ = {self.density_kg_m3:.1f} kg/m³",
        ]
        out.extend(f"※ {n}" for n in self.notes)
        return "\n".join(out)


def _grid(radius_m: float, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """균일 유한체적 격자를 만든다.

    Returns
    -------
    (셀 중심 r, 면 반경 r_face, 셀 두께 dr)
    """
    r_face = np.linspace(0.0, radius_m, n + 1)
    r_cell = 0.5 * (r_face[:-1] + r_face[1:])
    dr = radius_m / n
    return r_cell, r_face, dr


def _first_crossing(times: np.ndarray, values: np.ndarray, threshold: float) -> Optional[float]:
    """``values`` 가 ``threshold`` 를 처음 넘는 시각을 선형 보간으로 찾는다."""
    idx = np.nonzero(values >= threshold)[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(times[0])
    v0, v1 = values[i - 1], values[i]
    if v1 == v0:
        return float(times[i])
    frac = (threshold - v0) / (v1 - v0)
    return float(times[i - 1] + frac * (times[i] - times[i - 1]))


def _front_radius(radii: np.ndarray, phi: np.ndarray, threshold: float) -> float:
    """고상분율 등고선 ``threshold`` 의 반경 위치를 보간으로 찾는다.

    바깥(큰 r)에서 안쪽으로 진행하므로, 바깥이 고체·안쪽이 액체인 경계를 찾는다.
    전 영역 액체면 NaN, 전 영역 고체면 0 을 돌려준다.
    """
    if phi[-1] < threshold:
        return float("nan")           # 표면조차 아직 굳지 않음
    if phi[0] >= threshold:
        return 0.0                    # 중심까지 전부 고화
    for i in range(len(radii) - 1, 0, -1):
        if phi[i] >= threshold > phi[i - 1]:
            f = (threshold - phi[i - 1]) / (phi[i] - phi[i - 1])
            return float(radii[i - 1] + f * (radii[i] - radii[i - 1]))
    return float("nan")


def solve_radial(comp: MeltComposition, geometry: Geometry, wall: ContainerWall,
                 cooling: CoolingSchedule, fill_temp_C: float,
                 props: Optional[ThermalProperties] = None,
                 options: Optional[SolverOptions] = None,
                 extra_end_UA_per_volume: float = 0.0,
                 initial_temp_C: Optional[float] = None) -> SolidificationResult:
    """반경 방향 1D Stefan 문제를 푼다.

    Parameters
    ----------
    comp:
        용탕 조성 (잠열·열전도율·밀도의 근거).
    geometry:
        충전물 기하. 반경만 사용한다 (축방향은 :func:`solve_axial_profile`).
    wall:
        용기 벽 사양 — 총괄 열전달계수 U 를 만든다.
    cooling:
        냉각 프로파일. 환경 온도의 시간 계단 함수.
    fill_temp_C:
        충전온도 (℃).
    props:
        열물성. 생략 시 기본값.
    options:
        수치 설정. 생략 시 기본값.
    extra_end_UA_per_volume:
        축방향 단부 열손실을 부피당 UA (W·m⁻³·K⁻¹) 로 추가하고 싶을 때 쓴다.
        기본 0 (순수 반경 1D). 축방향은 :func:`solve_axisymmetric` 이 제대로 다룬다.
    initial_temp_C:
        초기 온도. 생략하면 ``fill_temp_C``. 축방향 기울기를 줄 때 사용한다.

    Returns
    -------
    SolidificationResult
    """
    props = props or ThermalProperties()
    options = options or SolverOptions()
    cuts = comp.wax_cut_weights()
    rho = bulk_density(comp)
    T0 = fill_temp_C if initial_temp_C is None else initial_temp_C

    n = options.n_radial
    r_cell, r_face, dr = _grid(geometry.radius_m, n)
    # 단위 높이(dz=1 m) 기준 — 부피/면적 비만 쓰이므로 축방향 길이는 상쇄된다.
    vol = np.pi * (r_face[1:] ** 2 - r_face[:-1] ** 2)
    area_in = 2.0 * np.pi * r_face[:-1]      # 내측 면 (i-1/2)
    area_out = 2.0 * np.pi * r_face[1:]      # 외측 면 (i+1/2)

    U = wall.overall_U()
    # 최외곽 셀 중심 ~ 벽면 사이 반 셀의 전도 저항을 직렬로 더한다.
    k_ref = 0.5 * (props.k_liquid_W_mK + props.k_solid_W_mK)
    U_eff = 1.0 / (1.0 / U + (dr / 2.0) / k_ref)

    t_end = options.max_time_s or (cooling.total_s + 60.0)

    def rhs(t: float, T: np.ndarray) -> np.ndarray:
        """반경 방향 에너지 보존식의 우변 (dT/dt)."""
        k = conductivity(T, comp, props)
        # 면 열전도율은 조화평균 — 액/고 경계의 직렬 저항을 옳게 반영한다.
        k_face = 2.0 * k[:-1] * k[1:] / (k[:-1] + k[1:])
        flux_inner = np.zeros(n)                       # i-1/2 면을 통해 들어오는 열
        flux_inner[1:] = area_in[1:] * k_face * (T[:-1] - T[1:]) / dr
        flux_outer = np.zeros(n)                       # i+1/2 면을 통해 나가는 열
        flux_outer[:-1] = area_out[:-1] * k_face * (T[:-1] - T[1:]) / dr
        T_env = cooling.env_temp_at(t)
        flux_outer[-1] = area_out[-1] * U_eff * (T[-1] - T_env)

        q = flux_inner - flux_outer
        if extra_end_UA_per_volume > 0.0:
            q = q - extra_end_UA_per_volume * vol * (T - T_env)

        c_app = apparent_heat_capacity(T, comp, props)
        return q / (rho * c_app * vol)

    t_eval = np.arange(0.0, t_end + options.sample_dt_s, options.sample_dt_s)
    t_eval = t_eval[t_eval <= t_end]
    sol = solve_ivp(rhs, (0.0, t_end), np.full(n, T0), method="BDF",
                    t_eval=t_eval, rtol=options.rtol, atol=options.atol)
    if not sol.success:  # pragma: no cover - 수치 실패는 설정 오류 신호
        raise RuntimeError(f"고화 적분 실패: {sol.message}")

    T_hist = sol.y.T                                   # (n_t, n_r)
    phi = solid_fraction(T_hist, cuts, props.mushy_width_K)
    front = np.array([_front_radius(r_cell, phi[i], props.solid_fraction_threshold)
                      for i in range(phi.shape[0])])

    t_s = _first_crossing(sol.t, phi[:, -1], props.feeding_cutoff_solid_fraction)
    t_c = _first_crossing(sol.t, phi[:, 0], props.center_solid_threshold)

    notes: List[str] = []
    phi0 = float(solid_fraction(T0, cuts, props.mushy_width_K))
    if phi0 > 0.01:
        notes.append(f"충전온도 {T0:.1f}℃ 가 최고 융점 왁스보다 낮아 충전 시점에 "
                     f"이미 왁스의 {phi0*100:.1f}% 가 고체 — 보충 경로가 부분적으로 막힌 채 시작한다")
    if t_c is None:
        notes.append(f"냉각 프로파일 {cooling.total_s:.0f} s 내에 중심이 완전 고화에 도달하지 않음")

    return SolidificationResult(
        times_s=sol.t, radii_m=r_cell, temperature_C=T_hist, solid_fraction=phi,
        front_radius_m=front, t_surface_s=t_s, t_center_s=t_c,
        initial_solid_fraction=phi0, density_kg_m3=rho, props=props, notes=notes,
    )


# ---------------------------------------------------------------------------
# 축방향 확장 — 2D 축대칭
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxialSlice:
    """축방향 슬라이스 1 장의 고화 시각.

    Attributes
    ----------
    z_center_m:
        슬라이스 중심의 축방향 좌표. **z=0 이 얼굴면(상부), z=H 가 충전구(하부)**.
        백충전에서 얼굴면은 캡에 밀착된 닫힌 끝이고, 충전구는 용탕이 마지막으로 들어온 끝이다.
    t_surface_s:
        이 높이에서 최외곽이 고화 임계 고상분율에 도달한 시각.
    t_center_s:
        이 높이에서 중심축이 완전 고화에 도달한 시각.
    initial_temp_C:
        충전 완료 시점의 이 높이 온도.
    """

    index: int
    z_center_m: float
    initial_temp_C: float
    t_surface_s: Optional[float]
    t_center_s: Optional[float]

    @property
    def delta_t_s(self) -> Optional[float]:
        """이 높이의 고화 시차."""
        if self.t_surface_s is None or self.t_center_s is None:
            return None
        return self.t_center_s - self.t_surface_s


@dataclass(frozen=True)
class AxialProfile:
    """2D 축대칭 해의 축방향 고화 시각 분포.

    이 분포가 공극의 축방향 위치를 결정한다. 마지막까지 액체로 남은 구간이
    보충받지 못한 수축분을 떠안기 때문이다.
    """

    slices: Tuple[AxialSlice, ...]
    height_m: float
    slice_volume_m3: float
    times_s: np.ndarray                 #: 기록 시각 (n_t,)
    solid_fraction: np.ndarray          #: 고상분율장 (n_t, n_r, n_z)
    radii_m: np.ndarray
    z_centers_computed_m: np.ndarray
    cell_volume_m3: np.ndarray          #: 셀 부피 (n_r,) — 축방향은 균일

    @property
    def z_centers_m(self) -> np.ndarray:
        """슬라이스 중심 좌표 배열."""
        return np.array([s.z_center_m for s in self.slices])

    @property
    def t_center_s(self) -> np.ndarray:
        """슬라이스별 중심 완전 고화 시각 (미도달은 NaN)."""
        return np.array([np.nan if s.t_center_s is None else s.t_center_s for s in self.slices])

    @property
    def t_surface_s(self) -> np.ndarray:
        """슬라이스별 표면 고화 시각 (미도달은 NaN)."""
        return np.array([np.nan if s.t_surface_s is None else s.t_surface_s for s in self.slices])

    @property
    def delta_t_s(self) -> np.ndarray:
        """슬라이스별 고화 시차 :math:`t_c - t_s`."""
        return self.t_center_s - self.t_surface_s

    def last_to_solidify(self) -> AxialSlice:
        """가장 늦게 고화가 끝나는 슬라이스."""
        tc = self.t_center_s
        finite = np.where(np.isnan(tc), np.inf, tc)
        return self.slices[int(np.argmax(finite))]

    def slice_solid_fraction(self) -> np.ndarray:
        """슬라이스별 부피가중 평균 고상분율의 시계열 (n_t, n_z)."""
        w = self.cell_volume_m3 / self.cell_volume_m3.sum()
        return np.einsum("trz,r->tz", self.solid_fraction, w)

    def slice_liquid_volume_m3(self) -> np.ndarray:
        """슬라이스별 액체 부피의 시계열 (n_t, n_z), 단위 m³."""
        return np.clip(1.0 - self.slice_solid_fraction(), 0.0, None) * self.slice_volume_m3

    def global_solid_fraction(self) -> np.ndarray:
        """전체 부피가중 평균 고상분율의 시계열 (n_t,)."""
        return self.slice_solid_fraction().mean(axis=1)

    def feeding_cutoff_time_s(self, rigid_phi: float) -> Optional[float]:
        """**보충 경로 차단 시각**.

        백충전에서 수축 보충 용탕이 들어올 수 있는 통로는 충전구 쪽 자유표면
        (z=H) 하나뿐이다. 반경 방향 외피가 먼저 굳더라도 내부 액상은 여전히
        자유표면과 이어져 있어, 수축분만큼 자유표면이 가라앉으며 보충된다
        (그 결과는 내부 공극이 아니라 충전구 쪽 표면 함몰이다).
        따라서 내부 공극이 생기기 시작하는 시점은 **충전구 쪽 끝면이 굳어
        축방향 보충 경로가 닫히는 순간**이다.

        Parameters
        ----------
        rigid_phi:
            보충 차단 고상분율
            (:attr:`ThermalProperties.feeding_cutoff_solid_fraction`).

        Returns
        -------
        float or None
            차단 시각 (초). 해석 시간 내에 닫히지 않으면 ``None``.
        """
        top = self.slice_solid_fraction()[:, -1]
        return _first_crossing(self.times_s, top, rigid_phi)


def solve_axisymmetric(spec: ChargeSpec,
                       props: Optional[ThermalProperties] = None,
                       options: Optional[SolverOptions] = None) -> AxialProfile:
    """2D 축대칭 (r, z) 고화 문제를 풀어 축방향 고화 시각 분포를 얻는다.

    반경 1D 모델에 축방향 전도와 양 단부 경계를 더한 것으로, 지배 방정식은 같다.

    .. math::

        \\rho c_{app}(T)\\frac{\\partial T}{\\partial t}
          = \\frac{1}{r}\\frac{\\partial}{\\partial r}\\!\\left(k r \\frac{\\partial T}{\\partial r}\\right)
          + \\frac{\\partial}{\\partial z}\\!\\left(k \\frac{\\partial T}{\\partial z}\\right)

    백충전 구조가 들어오는 지점은 두 곳이다.

    1. **초기 온도의 축방향 기울기** — 얼굴면 쪽 용탕이 먼저 주입되어 기재 충전온도까지
       식어 있고, 마지막에 노즐을 통과한 충전구 쪽은 과열도를 그대로 안고 있다
       (:attr:`ChargeSpec.axial_superheat_K`).
    2. **양 단부의 서로 다른 열전달** — 얼굴면(z=0)은 캡에 밀착되어 측벽과 비슷하게 식고
       (:attr:`ContainerWall.end_h_factor`), 충전구(z=H)는 마지막에 들어온 고온 용탕과
       노즐·접시에 덮여 더 느리다 (:attr:`ContainerWall.fill_end_h_factor`).

    두 효과가 같은 방향이라 고화 완료 시각이 z 를 따라 단조 증가하고, 공극이
    충전구 쪽 — 완제품 기준 하부 — 으로 밀린다.

    Parameters
    ----------
    spec:
        충전분 사양 일체.
    props, options:
        열물성·수치 설정.

    Returns
    -------
    AxialProfile
    """
    props = props or ThermalProperties()
    options = options or SolverOptions()
    comp = spec.composition
    cuts = comp.wax_cut_weights()
    rho = bulk_density(comp)

    nr, nz = options.n_radial, options.n_axial
    R, H = spec.geometry.radius_m, spec.geometry.height_m
    dz = H / nz
    z_centers = (np.arange(nz) + 0.5) * dz

    r_cell, r_face, dr = _grid(R, nr)
    cross = np.pi * (r_face[1:] ** 2 - r_face[:-1] ** 2)       # (nr,) 셀 단면적
    vol = cross * dz                                            # (nr,) 셀 부피
    a_in = 2.0 * np.pi * r_face[:-1] * dz                       # 내측 반경면
    a_out = 2.0 * np.pi * r_face[1:] * dz                       # 외측 반경면

    U = spec.wall.overall_U()
    k_ref = 0.5 * (props.k_liquid_W_mK + props.k_solid_W_mK)
    U_side = 1.0 / (1.0 / U + (dr / 2.0) / k_ref)
    def _end_U(factor: float) -> float:
        """단부 총괄 열전달계수 (반 셀 전도 저항 직렬). factor=0 이면 단열."""
        if factor <= 0.0:
            return 0.0
        return 1.0 / (1.0 / (U * factor) + (dz / 2.0) / k_ref)

    U_face = _end_U(spec.wall.end_h_factor)
    U_fill = _end_U(spec.wall.fill_end_h_factor)

    # 초기 온도: 기재 충전온도를 얼굴면(z=0, 가장 먼저 주입되어 가장 식은 쪽)에 앵커링하고,
    # 마지막에 노즐을 통과한 충전구(z=H) 쪽에 과열도를 더한다.
    T_init = spec.fill_temp_C + spec.axial_superheat_K * (z_centers / H)
    T0 = np.repeat(T_init[None, :], nr, axis=0)                 # (nr, nz)

    vol2 = vol[:, None]
    cross2 = cross[:, None]

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        """2D 축대칭 에너지 보존식의 우변."""
        T = y.reshape(nr, nz)
        k = conductivity(T, comp, props)
        T_env = spec.cooling.env_temp_at(t)

        q = np.zeros_like(T)

        # 반경 방향 (조화평균 면전도율)
        k_rf = 2.0 * k[:-1, :] * k[1:, :] / (k[:-1, :] + k[1:, :])
        flux_r = a_out[:-1, None] * k_rf * (T[:-1, :] - T[1:, :]) / dr   # i → i+1
        q[:-1, :] -= flux_r
        q[1:, :] += flux_r
        q[-1, :] -= a_out[-1] * U_side * (T[-1, :] - T_env)

        # 축방향
        k_zf = 2.0 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
        flux_z = cross2 * k_zf * (T[:, :-1] - T[:, 1:]) / dz             # j → j+1
        q[:, :-1] -= flux_z
        q[:, 1:] += flux_z
        q[:, 0] -= cross * U_face * (T[:, 0] - T_env)                    # 얼굴면 (캡 접촉)
        q[:, -1] -= cross * U_fill * (T[:, -1] - T_env)                  # 충전구

        c_app = apparent_heat_capacity(T, comp, props)
        return (q / (rho * c_app * vol2)).ravel()

    # 5점 스텐실 희소 구조 — 이걸 주지 않으면 BDF 가 조밀 야코비안을 수치미분해 매우 느려진다.
    n = nr * nz
    sparsity = np.zeros((n, n), dtype=np.int8)
    idx = np.arange(n).reshape(nr, nz)
    for di, dj in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        src = idx[max(0, -di):nr - max(0, di), max(0, -dj):nz - max(0, dj)]
        dst = idx[max(0, di):nr - max(0, -di), max(0, dj):nz - max(0, -dj)]
        sparsity[dst.ravel(), src.ravel()] = 1

    t_end = options.max_time_s or (spec.cooling.total_s + 60.0)
    t_eval = np.arange(0.0, t_end + options.sample_dt_s, options.sample_dt_s)
    t_eval = t_eval[t_eval <= t_end]
    sol = solve_ivp(rhs, (0.0, t_end), T0.ravel(), method="BDF", t_eval=t_eval,
                    rtol=options.rtol, atol=options.atol, jac_sparsity=sparsity)
    if not sol.success:  # pragma: no cover
        raise RuntimeError(f"축대칭 고화 적분 실패: {sol.message}")

    n_t = sol.t.size
    T_hist = sol.y.T.reshape(n_t, nr, nz)
    phi = solid_fraction(T_hist, cuts, props.mushy_width_K)

    slices: List[AxialSlice] = []
    for j in range(nz):
        t_s = _first_crossing(sol.t, phi[:, -1, j], props.feeding_cutoff_solid_fraction)
        t_c = _first_crossing(sol.t, phi[:, 0, j], props.center_solid_threshold)
        slices.append(AxialSlice(index=j, z_center_m=float(z_centers[j]),
                                 initial_temp_C=float(T_init[j]),
                                 t_surface_s=t_s, t_center_s=t_c))

    return AxialProfile(
        slices=tuple(slices), height_m=H,
        slice_volume_m3=float(np.pi * R ** 2 * dz),
        times_s=sol.t, solid_fraction=phi, radii_m=r_cell,
        z_centers_computed_m=z_centers, cell_volume_m3=vol,
    )
