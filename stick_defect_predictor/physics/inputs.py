"""물리 계층의 입력 자료구조.

:mod:`stick_defect_predictor.physics` 는 FastAPI·pandas·엑셀에 의존하지 않는다.
논문 계산이나 단위 테스트에서 숫자만으로 곧바로 쓸 수 있어야 하므로, 입력을
데이터 계층의 :class:`~stick_defect_predictor.data.schema.TrialRecord` 가 아니라
여기 정의된 순수 dataclass 로 받는다. LT 레코드 → 이 입력으로의 변환은
:mod:`stick_defect_predictor.physics.adapter` 가 담당한다.

단위는 전부 SI 다 (m, s, K 또는 ℃, kg). 현장 단위(mm, 분, g)는 변환 헬퍼로 받는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

__all__ = ["WaxCut", "MeltComposition", "Geometry", "ContainerWall", "CoolingStep",
           "CoolingSchedule", "ChargeSpec"]


@dataclass(frozen=True)
class WaxCut:
    """녹는점별 왁스 1 성분.

    Attributes
    ----------
    melting_point_C:
        융점 (℃).
    mass_pct:
        전체 처방 대비 질량 배합비 (%).
    """

    melting_point_C: float
    mass_pct: float


@dataclass(frozen=True)
class MeltComposition:
    """용탕 조성 (질량 %).

    왁스는 융점별로 나누어 받는다. 융점 분포가 (1) 결정화 수축률 β_eff 의 가중평균과
    (2) 고상분율 곡선 φ_s(T) 의 형태를 동시에 결정하기 때문이다 — 두 계산이 같은
    입력을 공유하는 것이 물리적으로 옳다.
    """

    wax_cuts: Tuple[WaxCut, ...]
    oil_pct: float
    powder_pct: float
    water_pct: float

    @property
    def wax_pct(self) -> float:
        """왁스 총 질량비 (%)."""
        return sum(c.mass_pct for c in self.wax_cuts)

    @property
    def other_pct(self) -> float:
        """왁스·오일·파우더·물로 설명되지 않는 잔부 (%). 계면활성제·활성성분·향 등."""
        return max(0.0, 100.0 - (self.wax_pct + self.oil_pct + self.powder_pct + self.water_pct))

    def mass_fractions(self) -> dict:
        """성분군별 질량분율 (합 1.0 으로 정규화)."""
        raw = {
            "wax": self.wax_pct,
            "oil": self.oil_pct,
            "powder": self.powder_pct,
            "water": self.water_pct,
            "other": self.other_pct,
        }
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()} if total > 0 else raw

    def wax_cut_weights(self) -> List[Tuple[float, float]]:
        """``[(융점 ℃, 왁스 내 질량분율), …]``. 왁스가 없으면 빈 목록."""
        total = self.wax_pct
        if total <= 0:
            return []
        return [(c.melting_point_C, c.mass_pct / total) for c in self.wax_cuts]


@dataclass(frozen=True)
class Geometry:
    """충전물 기하 (원기둥 근사).

    실물 단면이 타원·각형이어도 반경 방향 1D 고화 모델이 요구하는 것은 등가 반경이므로,
    같은 단면적을 갖는 원의 반경으로 환산해 받는다.
    """

    radius_m: float
    height_m: float

    @classmethod
    def from_mm(cls, diameter_mm: float, depth_mm: float) -> "Geometry":
        """mm 단위 직경·깊이로 만든다."""
        return cls(radius_m=diameter_mm / 2000.0, height_m=depth_mm / 1000.0)

    @property
    def volume_m3(self) -> float:
        """충전 부피 (m³)."""
        return math.pi * self.radius_m ** 2 * self.height_m

    @property
    def aspect_ratio(self) -> float:
        """높이/직경."""
        return self.height_m / (2.0 * self.radius_m)


@dataclass(frozen=True)
class ContainerWall:
    """용기 벽 사양 — 외부 냉매와 충전물 사이의 열저항을 만든다.

    Attributes
    ----------
    conductivity_W_mK:
        벽 재질 열전도율. PP 0.22 / ABS 0.17 / POM 0.31 (프로젝트 사양 지정값).
    thickness_m:
        벽 두께.
    external_h_W_m2K:
        외부 냉매(강제 대류 챔버) 열전달계수. 강제 공랭 통상 15~40 W·m⁻²·K⁻¹.
    end_h_factor:
        얼굴면 쪽 단부(캡 접촉면) 열전달 배율 (측벽 대비). 백충전에서 얼굴면은 캡에
        밀착되어 있고 캡 외면은 측벽과 같은 강제 냉기 흐름에 놓이므로 1.0 으로 둔다.
    fill_end_h_factor:
        충전구 쪽 단부 열전달 배율. 충전구는 용기 안으로 들어간 오목한 개구부라
        용탕 자유표면이 안쪽에 놓이고, 강제 냉기가 측벽처럼 쓸어가지 못한다.
        갇힌 공기층을 통한 자연대류·복사가 주 경로이므로 측벽의 1/4 수준으로 둔다.
        **이 값은 공극의 축방향 위치를 좌우하는 가장 민감한 파라미터다** —
        검증 보고서에 민감도를 함께 출력한다.
    """

    conductivity_W_mK: float = 0.22
    thickness_m: float = 1.2e-3
    external_h_W_m2K: float = 25.0
    end_h_factor: float = 1.0
    fill_end_h_factor: float = 0.25

    def overall_U(self) -> float:
        """벽 + 외부 대류를 직렬로 본 총괄 열전달계수 (W·m⁻²·K⁻¹).

        .. math:: \\frac{1}{U} = \\frac{\\delta_{wall}}{k_{wall}} + \\frac{1}{h_{ext}}
        """
        return 1.0 / (self.thickness_m / self.conductivity_W_mK + 1.0 / self.external_h_W_m2K)


@dataclass(frozen=True)
class CoolingStep:
    """냉각 프로파일 1 단계."""

    env_temp_C: float
    duration_s: float
    label: str = ""


@dataclass(frozen=True)
class CoolingSchedule:
    """냉각 프로파일 전체. 실온 단계는 실내온도로 이미 치환되어 들어온다."""

    steps: Tuple[CoolingStep, ...]

    @property
    def total_s(self) -> float:
        """총 냉각 시간 (초)."""
        return sum(s.duration_s for s in self.steps)

    def env_temp_at(self, t: float) -> float:
        """시각 ``t`` (초) 의 환경 온도 (℃). 마지막 단계 이후는 마지막 온도를 유지한다."""
        acc = 0.0
        for s in self.steps:
            acc += s.duration_s
            if t < acc:
                return s.env_temp_C
        return self.steps[-1].env_temp_C if self.steps else 20.0

    def describe(self) -> str:
        """사람이 읽는 한 줄 요약."""
        return " → ".join(f"{s.env_temp_C:g}℃/{s.duration_s:.0f}s" for s in self.steps)


@dataclass(frozen=True)
class ChargeSpec:
    """1 회 충전분에 대한 물리 계산 입력 일체."""

    composition: MeltComposition
    geometry: Geometry
    wall: ContainerWall
    cooling: CoolingSchedule
    fill_temp_C: float
    label: str = ""
    #: 충전구 쪽 용탕의 과열도 (K). 백충전에서는 얼굴면 쪽 용탕이 먼저 주입되어
    #: 충전이 끝날 때쯤에는 기재 충전온도까지 식어 있고, 마지막에 노즐을 통과해
    #: 들어온 충전구 쪽 용탕은 노즐 과열도를 그대로 안고 있다. 따라서 초기 온도를
    #: ``T(z) = fill_temp_C + axial_superheat_K · z/H`` 로 둔다 (z=0 얼굴면).
    #: 기재 충전온도를 **가장 차가운 쪽**에 앵커링하므로, 이 항이 제형을 인위적으로
    #: 고화시키는 일이 없다. 2026-0006 원문의 "85℃ (충전기 88℃, 노즐 95℃)" 가
    #: 이 과열도가 5~10 K 규모임을 뒷받침한다.
    axial_superheat_K: float = 5.0

    def summary(self) -> str:
        """입력 요약 (판정 근거 출력용)."""
        c = self.composition
        cuts = " / ".join(f"{w.melting_point_C:g}℃ {w.mass_pct:g}%" for w in c.wax_cuts)
        return (f"{self.label}: 왁스 {c.wax_pct:g}% [{cuts}], 오일 {c.oil_pct:g}%, "
                f"파우더 {c.powder_pct:g}%, 물 {c.water_pct:g}% | "
                f"R={self.geometry.radius_m*1000:.1f}mm H={self.geometry.height_m*1000:.1f}mm | "
                f"벽 k={self.wall.conductivity_W_mK:g} δ={self.wall.thickness_m*1000:g}mm "
                f"U={self.wall.overall_U():.1f} W/m²K | "
                f"충전 {self.fill_temp_C:g}℃ → {self.cooling.describe()}")
