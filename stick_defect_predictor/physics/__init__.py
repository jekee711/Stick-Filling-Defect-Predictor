"""Layer 2 — 물리 기반 수축·핀홀 정량 예측.

이 패키지는 **FastAPI·pandas·엑셀에 의존하지 않는다.** 단독 임포트로 논문 계산과
단위 테스트에 그대로 쓸 수 있다. LT 데이터와의 접점은
:mod:`stick_defect_predictor.physics.adapter` 하나로 한정된다.

계산 흐름
---------
1. :mod:`~stick_defect_predictor.physics.shrinkage` — 조성 → 유효 수축률 β_eff
2. :mod:`~stick_defect_predictor.physics.solidification` — 1D 반경 Stefan 문제
   (등가 비열법 + scipy BDF) 와 2D 축대칭 확장
3. :mod:`~stick_defect_predictor.physics.void_model` — 보충 경로 차단 시각 →
   공극 부피 V_void → 축방향 분포 → 핀홀 깊이·발생 구간
"""

from .adapter import ADAPTER_ASSUMPTIONS, spec_from_record
from .inputs import (ChargeSpec, ContainerWall, CoolingSchedule, CoolingStep,
                     Geometry, MeltComposition, WaxCut)
from .properties import ThermalProperties, bulk_density, solid_fraction, volume_fractions
from .shrinkage import ShrinkageParams, ShrinkageResult, effective_shrinkage
from .solidification import (AxialProfile, AxialSlice, SolidificationResult, SolverOptions,
                             solve_axisymmetric, solve_radial)
from .void_model import (SaturatingBlockage, TrappedShrinkageBlockage, VoidParams,
                         VoidPrediction, predict_void)

__all__ = [
    "ADAPTER_ASSUMPTIONS", "spec_from_record",
    "ChargeSpec", "ContainerWall", "CoolingSchedule", "CoolingStep", "Geometry",
    "MeltComposition", "WaxCut",
    "ThermalProperties", "bulk_density", "solid_fraction", "volume_fractions",
    "ShrinkageParams", "ShrinkageResult", "effective_shrinkage",
    "AxialProfile", "AxialSlice", "SolidificationResult", "SolverOptions",
    "solve_axisymmetric", "solve_radial",
    "SaturatingBlockage", "TrappedShrinkageBlockage", "VoidParams", "VoidPrediction",
    "predict_void",
]
