"""Layer 3 — 용기 형상 역설계 (격자 탐색).

제형과 공정을 고정한 채 용기 파라미터만 바꿔 가며 :math:`V_{void}` 를 계산하고,
임계값 이하가 되는 **안전 영역**을 찾는다. 학습이 아니라 물리 모델의 전수 평가다.

탐색 축
-------
* 충전 깊이 (mm) — 충전 부피를 유지하려면 직경과 함께 움직여야 한다
* 내경 (mm)
* 벽 두께 (mm)
* 재질 (PP / ABS / POM)

**충전량 보존**: 깊이와 내경을 독립으로 흔들면 충전 부피가 달라져 서로 다른 제품을
비교하게 된다. 그래서 ``preserve_fill_volume=True`` 이면 깊이를 주고 직경을 역산해
표시용량을 유지한다 — 실무에서 용기를 바꾼다는 것은 같은 g 수를 다른 형상에 담는 일이다.

임심부는 담당자 지정으로 탐색 축에서 제외한다.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..data.schema import AxialZone, Material
from ..physics.inputs import ChargeSpec, ContainerWall, Geometry
from ..physics.properties import ThermalProperties
from ..physics.solidification import SolverOptions
from ..physics.void_model import VoidParams, predict_void
from ..rules.features import THERMAL_CONDUCTIVITY_W_MK

__all__ = ["SearchAxes", "GridPoint", "SearchResult", "FAST_OPTIONS", "grid_search"]

#: 역설계 격자 탐색용 성긴 설정. 절대값보다 **상대 비교**가 목적이므로 격자를 줄인다.
#: 16×15 대비 공극비가 약 13% 낮게 나오지만 순위와 발생 구간은 보존된다.
FAST_OPTIONS = SolverOptions(n_radial=10, n_axial=9, sample_dt_s=8.0)


@dataclass(frozen=True)
class SearchAxes:
    """탐색 격자 정의.

    Attributes
    ----------
    depth_mm:
        충전 깊이 후보.
    diameter_mm:
        내경 후보. ``preserve_fill_volume`` 이 True 면 무시하고 깊이에서 역산한다.
    wall_thickness_mm:
        벽 두께 후보.
    materials:
        재질 후보.
    preserve_fill_volume:
        충전 부피를 기준 사양과 동일하게 유지할지.
    """

    depth_mm: Tuple[float, ...] = (22.0, 26.0, 30.0, 34.0, 38.0)
    diameter_mm: Tuple[float, ...] = (24.0, 27.0, 30.0, 33.0)
    wall_thickness_mm: Tuple[float, ...] = (0.8, 1.2, 1.6)
    materials: Tuple[Material, ...] = (Material.PP, Material.ABS, Material.POM)
    preserve_fill_volume: bool = True

    def size(self) -> int:
        """격자점 개수."""
        n_geom = len(self.depth_mm) if self.preserve_fill_volume \
            else len(self.depth_mm) * len(self.diameter_mm)
        return n_geom * len(self.wall_thickness_mm) * len(self.materials)


@dataclass(frozen=True)
class GridPoint:
    """격자점 1 개의 평가 결과."""

    depth_mm: float
    diameter_mm: float
    wall_thickness_mm: float
    material: Material
    void_ratio: float
    void_volume_mm3: float
    depth_fraction: Optional[float]
    zone: AxialZone
    feed_cutoff_s: Optional[float]
    safe: bool
    fill_volume_cm3: float

    @property
    def aspect_ratio(self) -> float:
        """깊이/직경."""
        return self.depth_mm / self.diameter_mm

    def label(self) -> str:
        """색만으로 구분되지 않도록 붙이는 텍스트 라벨 (접근성 요구사항)."""
        return "안전" if self.safe else "위험"


@dataclass(frozen=True)
class SearchResult:
    """격자 탐색 결과."""

    base: ChargeSpec
    points: Tuple[GridPoint, ...]
    axes: SearchAxes
    threshold: float
    baseline: Optional[GridPoint] = None
    options: SolverOptions = field(default_factory=lambda: FAST_OPTIONS)

    @property
    def safe_points(self) -> List[GridPoint]:
        """임계값 이하인 격자점."""
        return [p for p in self.points if p.safe]

    def best(self, n: int = 5) -> List[GridPoint]:
        """공극비가 낮은 순 상위 ``n`` 개."""
        return sorted(self.points, key=lambda p: p.void_ratio)[:n]

    def summary(self) -> str:
        """한 줄 요약."""
        s = len(self.safe_points)
        return (f"격자 {len(self.points)} 점 중 안전 {s} 점 "
                f"(임계 {self.threshold*100:.2f} %), 최소 공극비 "
                f"{min(p.void_ratio for p in self.points)*100:.3f} %")


def _diameter_for_volume(volume_m3: float, depth_mm: float) -> float:
    """충전 부피를 유지하는 내경 (mm)."""
    h = depth_mm / 1000.0
    r = math.sqrt(volume_m3 / (math.pi * h))
    return 2.0 * r * 1000.0


def grid_search(base: ChargeSpec,
                axes: Optional[SearchAxes] = None,
                threshold: float = 0.006,
                options: Optional[SolverOptions] = None,
                thermal_props: Optional[ThermalProperties] = None,
                max_points: int = 120,
                progress: Optional[callable] = None) -> SearchResult:
    """용기 파라미터 격자를 전수 평가해 안전 영역을 찾는다.

    Parameters
    ----------
    base:
        기준 충전분 사양 (제형·공정 고정). 용기 부분만 바뀐다.
    axes:
        탐색 격자. 생략 시 기본 격자.
    threshold:
        안전 판정 공극 부피비. LOO 로 검증된 값이 아니므로 **상대 비교 기준**으로 쓴다.
    options:
        수치 설정. 생략 시 :data:`FAST_OPTIONS`.
    max_points:
        평가 상한. 넘치면 :class:`ValueError`.
    progress:
        ``(i, n, GridPoint)`` 을 받는 콜백 (선택).

    Returns
    -------
    SearchResult

    Raises
    ------
    ValueError
        격자점 수가 ``max_points`` 를 넘을 때.
    """
    axes = axes or SearchAxes()
    options = options or FAST_OPTIONS
    if axes.size() > max_points:
        raise ValueError(f"격자점 {axes.size()} 개는 상한 {max_points} 를 넘습니다. "
                         f"축을 줄이거나 max_points 를 올리세요.")

    target_volume = base.geometry.volume_m3
    diam_axis: Iterable[Optional[float]] = ((None,) if axes.preserve_fill_volume
                                            else axes.diameter_mm)
    combos = list(itertools.product(axes.depth_mm, diam_axis,
                                    axes.wall_thickness_mm, axes.materials))

    points: List[GridPoint] = []
    for i, (depth, diam, th_mm, material) in enumerate(combos):
        d = _diameter_for_volume(target_volume, depth) if diam is None else diam
        geom = Geometry.from_mm(d, depth)
        wall = ContainerWall(
            conductivity_W_mK=THERMAL_CONDUCTIVITY_W_MK[material],
            thickness_m=th_mm / 1000.0,
            external_h_W_m2K=base.wall.external_h_W_m2K,
            end_h_factor=base.wall.end_h_factor,
            fill_end_h_factor=base.wall.fill_end_h_factor,
        )
        spec = ChargeSpec(base.composition, geom, wall, base.cooling,
                          base.fill_temp_C, base.label, base.axial_superheat_K)
        p = predict_void(spec, thermal_props=thermal_props, solver_options=options,
                         void_params=VoidParams(void_ratio_threshold=threshold))
        gp = GridPoint(
            depth_mm=depth, diameter_mm=d, wall_thickness_mm=th_mm, material=material,
            void_ratio=p.void_ratio, void_volume_mm3=p.void_volume_mm3,
            depth_fraction=p.depth_fraction, zone=p.zone, feed_cutoff_s=p.feed_cutoff_s,
            safe=p.void_ratio < threshold, fill_volume_cm3=geom.volume_m3 * 1e6,
        )
        points.append(gp)
        if progress:
            progress(i + 1, len(combos), gp)

    # 기준 사양 자체도 같은 설정으로 평가해 비교 기준을 만든다.
    bp = predict_void(base, thermal_props=thermal_props, solver_options=options,
                      void_params=VoidParams(void_ratio_threshold=threshold))
    baseline = GridPoint(
        depth_mm=base.geometry.height_m * 1000, diameter_mm=base.geometry.radius_m * 2000,
        wall_thickness_mm=base.wall.thickness_m * 1000,
        material=next((m for m, k in THERMAL_CONDUCTIVITY_W_MK.items()
                       if abs(k - base.wall.conductivity_W_mK) < 1e-9), Material.PP),
        void_ratio=bp.void_ratio, void_volume_mm3=bp.void_volume_mm3,
        depth_fraction=bp.depth_fraction, zone=bp.zone, feed_cutoff_s=bp.feed_cutoff_s,
        safe=bp.void_ratio < threshold, fill_volume_cm3=base.geometry.volume_m3 * 1e6,
    )
    return SearchResult(base=base, points=tuple(points), axes=axes,
                        threshold=threshold, baseline=baseline, options=options)
