"""LT 레코드 → 물리 계층 입력 변환.

:mod:`stick_defect_predictor.physics` 의 나머지 모듈은 데이터 계층을 임포트하지 않는다.
그 경계를 이 파일 하나로 몰아, physics 패키지가 엑셀·pandas 없이 단독으로 쓰일 수 있게 한다.

변환 시 채워 넣는 값
--------------------
원문에 없어 기본값을 대입하는 항목은 :data:`ADAPTER_ASSUMPTIONS` 에 모아 두고,
변환 결과와 함께 근거로 출력한다.

* **용기 벽 두께** — LT/CT 원문에 없다. 선스틱 사출 용기 통상값 1.2 mm 를 쓴다.
* **임심부** — 담당자 지정으로 사용하지 않는다. 충전물을 속이 찬 원기둥으로 본다.
* **외부 열전달계수** — 냉각 챔버 강제 공랭 25 W·m⁻²·K⁻¹.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..data.schema import Material, TrialRecord
from ..rules.features import THERMAL_CONDUCTIVITY_W_MK
from .inputs import (ChargeSpec, ContainerWall, CoolingSchedule, CoolingStep,
                     Geometry, MeltComposition, WaxCut)

__all__ = ["ADAPTER_ASSUMPTIONS", "DEFAULT_WALL_THICKNESS_M", "spec_from_record"]

#: 선스틱 사출 용기 벽 두께 통상값 (m). 원문 미기재 항목.
DEFAULT_WALL_THICKNESS_M = 1.2e-3

ADAPTER_ASSUMPTIONS: Dict[str, str] = {
    "벽 두께": f"{DEFAULT_WALL_THICKNESS_M*1000:g} mm — LT/CT 원문 미기재, 선스틱 사출 용기 통상값",
    "외부 열전달계수": "25 W·m⁻²·K⁻¹ — 냉각 챔버 강제 공랭 통상값",
    "임심부": "미사용 (담당자 지정). 충전물을 속이 찬 원기둥으로 본다",
    "단면 형상": "원형 가정. 실물이 타원·각형이어도 등가 반경으로 환산",
    "충전물 직경": "원문 미기재 → 실충전량·조성밀도·용기 깊이로 역산한 추정값",
    "충전구 과열도": "5 K — 마지막에 노즐을 통과한 용탕이 안고 있는 과열도. "
                     "2026-0006 원문 '85℃ (충전기 88℃, 노즐 95℃)' 가 이 규모를 뒷받침",
}


def spec_from_record(rec: TrialRecord,
                     wall_thickness_m: float = DEFAULT_WALL_THICKNESS_M,
                     external_h_W_m2K: float = 25.0,
                     axial_superheat_K: float = 5.0) -> ChargeSpec:
    """LT 레코드를 :class:`ChargeSpec` 으로 변환한다.

    Parameters
    ----------
    rec:
        LT 레코드.
    wall_thickness_m:
        용기 벽 두께. 원문 미기재이므로 기본값을 쓴다.
    external_h_W_m2K:
        냉각 챔버 외부 열전달계수.
    axial_superheat_K:
        충전구 쪽 용탕 과열도.

    Returns
    -------
    ChargeSpec

    Raises
    ------
    ValueError
        물리 계산에 필수인 값(직경·깊이·충전온도)이 결측일 때.
    """
    f, p, c, g = rec.formulation, rec.process, rec.container, rec.geometry

    if g.diameter_mm is None or c.depth_mm is None:
        raise ValueError(f"{rec.lt_no}: 기하 결측 (직경 {g.diameter_mm}, 깊이 {c.depth_mm})")
    if p.fill_temp_C is None:
        raise ValueError(f"{rec.lt_no}: 충전온도 결측")

    comp = MeltComposition(
        wax_cuts=tuple(WaxCut(w.melting_point_C, w.percent) for w in f.wax.components),
        oil_pct=f.oil_pct, powder_pct=f.powder_pct, water_pct=f.water_pct,
    )

    # 실온 단계는 실내온도로 치환된 상태로 들어온다 (ProcessConditions.effective_stages).
    steps: List[CoolingStep] = []
    for s in p.effective_stages():
        temp = s.temp_C if s.temp_C is not None else 20.0
        steps.append(CoolingStep(env_temp_C=temp, duration_s=s.duration_s, label=s.raw))
    if not steps:
        steps = [CoolingStep(env_temp_C=p.room_temp_C or 20.0, duration_s=300.0, label="기본값")]

    wall = ContainerWall(
        conductivity_W_mK=THERMAL_CONDUCTIVITY_W_MK.get(c.body_material,
                                                        THERMAL_CONDUCTIVITY_W_MK[Material.PP]),
        thickness_m=wall_thickness_m,
        external_h_W_m2K=external_h_W_m2K,
    )

    return ChargeSpec(
        composition=comp,
        geometry=Geometry.from_mm(g.diameter_mm, c.depth_mm),
        wall=wall,
        cooling=CoolingSchedule(tuple(steps)),
        fill_temp_C=p.fill_temp_C,
        label=rec.key,
        axial_superheat_K=axial_superheat_K,
    )
