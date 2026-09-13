"""규칙 엔진이 참조하는 평탄한 특징 공간(feature space).

``rules.yaml`` 의 조건은 :func:`features_from_record` 가 만드는 이름들만 참조할 수 있고,
:class:`RuleSet` 로딩 시 그 사실이 검증된다. 따라서 이 모듈이 **규칙이 볼 수 있는
세계의 전부**이며, 여기에 없는 값은 규칙이 쓸 수 없다.

.. important::

   **임심부(core pin) 는 특징으로 노출하지 않는다.** 담당자 지정 사항이다.
   원문에 임심부가 명시된 건은 10 건 중 1 건(2026-0005 2차)뿐이고 8 건이 미상이라,
   이를 규칙 입력으로 쓰면 판정 근거가 사실상 결측 처리 규칙이 된다.
   데이터 계층(:class:`~stick_defect_predictor.data.schema.ContainerSpec.core_pin`)에는
   원문 보존을 위해 남아 있으나, Layer 1·2 의 입력에서는 제외된다.

특징 이름 규약
--------------
* ``*_pct``   백분율 (%)
* ``*_C``     섭씨 온도
* ``*_s``     초
* ``*_mm``    밀리미터
* ``ct_*``    자재 상용성 시험(CT) 에서 온 **사전 위험 신호**.
  CT 는 LT 보다 먼저 수행되므로 동시점 설명변수가 아니라 선행 지표다
  (근거: 4_관찰사항 R6). 규칙에서도 그 성격에 맞게 쓴다.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from ..data.schema import Material, Series, TrialRecord

__all__ = [
    "THERMAL_CONDUCTIVITY_W_MK",
    "CT_WARNING_PATTERNS",
    "FEATURE_DOCS",
    "features_from_record",
    "EXCLUDED_FEATURES",
]

#: 용기 재질 열전도율 (W·m⁻¹·K⁻¹). PP/ABS/POM 은 프로젝트 사양 지정값이고,
#: POK·TPE 는 공개 물성표 대표값이다. Layer 2 의 벽 열저항에도 동일 표를 쓴다.
THERMAL_CONDUCTIVITY_W_MK: Dict[Material, float] = {
    Material.PP: 0.22,
    Material.ABS: 0.17,
    Material.POM: 0.31,
    Material.POK: 0.20,
    Material.TPE: 0.20,
    Material.NBR: 0.25,
    Material.UNKNOWN: 0.22,
}

#: CT 종합의견에서 결함별 사전 경고를 인식하는 문구.
#: 오탐을 줄이려고 부위어(얼굴면/옆면)와 현상어를 함께 요구한다.
#: 예) 2026-0005 의 '내용물 긁힘 전량' 은 부위가 옆면이 아니므로 옆면 경고로 세지 않는다.
CT_WARNING_PATTERNS: Dict[str, tuple[str, ...]] = {
    "ct_warn_pinhole": ("핀홀",),
    "ct_warn_face_tear": ("얼굴면 뜯김", "얼굴면 중앙 뜯김", "얼굴면 자국",
                          "얼굴면 충전점", "얼굴면 홈집"),
    "ct_warn_side_scuff": ("옆면 긁힘", "옆면 균열", "옆면 쓸림", "옆면 뜯김"),
    "ct_warn_bubble": ("기포",),
    "ct_warn_burr": ("이바리",),
}

#: 데이터 계층에는 있으나 규칙 입력에서 의도적으로 제외한 항목과 그 사유.
EXCLUDED_FEATURES: Dict[str, str] = {
    "core_pin": "임심부 — 담당자 지정으로 미적용 (10 건 중 8 건 미상, 규칙 근거로 쓰기 부적절)",
}

#: 특징 이름 → 설명. 보고서·API 문서·규칙셋 검증에 함께 쓴다.
FEATURE_DOCS: Dict[str, str] = {
    # --- 제형 ---
    "series": "계열 ('유화' / '유분산')",
    "is_emulsion": "유화 제형 여부 (물 상 포함)",
    "wax_total_pct": "왁스 총 배합비 (%)",
    "wax_le80_pct": "융점 ≤80℃ 왁스 배합비 (%)",
    "wax_84_86_pct": "융점 84~86℃ 왁스 배합비 (%)",
    "wax_88_92_pct": "융점 88~92℃ 왁스 배합비 (%)",
    "wax_le80_share": "왁스 중 저융점(≤80℃) 비중 (0~1)",
    "wax_high_share": "왁스 중 고융점(88~92℃) 비중 (0~1)",
    "wax_mp_weighted": "배합비 가중 평균 융점 (℃)",
    "wax_mp_max": "최고 융점 왁스 (℃)",
    "wax_mp_min": "최저 융점 왁스 (℃)",
    "wax_mp_span": "융점 분포 폭 = 최고 − 최저 (℃)",
    "oil_pct": "오일 총량 (%)",
    "powder_pct": "파우더 총량 (%)",
    "water_pct": "물 총량 (%)",
    "solids_pct": "고형분 = 왁스 + 파우더 (%)",
    "oil_wax_ratio": "오일/왁스 비",
    "powder_wax_ratio": "파우더/왁스 비",
    "hardness": "경도 (LT 실측 기준)",
    # --- 공정 ---
    "fill_temp_C": "LT 충전온도 (℃)",
    "fill_temp_margin_C": "충전온도 − 최고 융점 왁스 (℃). 음수면 충전 시점에 "
                          "고융점 왁스가 완전 용융되지 않아 결정핵이 잔류할 수 있다.",
    "slow_cool_s": "LT 서냉 시간 (초). 미기재는 0.",
    "ambient_dwell_s": "냉각 전 상온 체류 총 시간 (초) = 서냉 + 냉각 프로파일의 실온 단계. "
                       "표면과 중심의 온도차를 줄여 수축 보충 경로를 여는 구간이다.",
    "chill_temp_C": "냉각 설정온도 (℃)",
    "chill_s": "설정온도 구간 체류 시간 (초)",
    "total_thermal_s": "상온 체류 + 냉각 총 시간 (초)",
    "room_temp_C": "실내온도 (℃)",
    "room_humidity_pct": "실내습도 (%)",
    # --- 용기 · 구조 ---
    "container_material": "용기 본체 재질",
    "wall_k_W_mK": "용기 본체 열전도율 (W·m⁻¹·K⁻¹)",
    "depth_mm": "충전 깊이 (mm)",
    "diameter_mm": "충전물 등가 직경 (mm, 질량·밀도·깊이 역산 추정값)",
    "aspect_ratio": "충전 깊이 / 직경",
    "fill_volume_cm3": "충전 부피 (cm³)",
    "fill_mass_g": "실충전량 (g)",
    "structure_raw": "용기·충전 방식 원문 (contains 연산 대상)",
    "back_fill": "백충전 여부",
    "descending_fill": "하강 충전 여부",
    "protective_cap": "필캡·보호캡 충전 타입 여부",
    "direct_fill": "용기 직접 충전 타입 여부",
    "tight_fit": "밀착형(용기 벽에 밀착 충전) 구조 여부",
    "release_agent": "이형제 도포 여부",
    # --- CT 사전 위험 신호 ---
    "ct_warn_pinhole": "CT 종합의견에 핀홀 지적 (선행 경고)",
    "ct_warn_face_tear": "CT 종합의견에 얼굴면 뜯김·충전점·홈집 지적",
    "ct_warn_side_scuff": "CT 종합의견에 옆면 긁힘·균열 지적",
    "ct_warn_bubble": "CT 종합의견에 기포 지적",
    "ct_warn_burr": "CT 종합의견에 이바리 지적",
    "ct_verdict": "CT 최종 판정",
    "cap_removal_kgf": "캡 탈리 강도 (kgf)",
    "cap_spec_ok": "캡 탈리 강도 사내 기준(0.8~3.0 kgf) 충족 여부",
}


def _safe(value: Optional[float]) -> Optional[float]:
    """NaN 을 ``None`` 으로 정규화한다 (조건 DSL 의 결측 처리와 맞추기 위함)."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    return value


def _ct_flag(notes: str, patterns: tuple[str, ...]) -> bool:
    """CT 종합의견에서 경고 문구를 찾는다."""
    return any(p in (notes or "") for p in patterns)


def features_from_record(rec: TrialRecord) -> Dict[str, Any]:
    """:class:`TrialRecord` 를 규칙 엔진용 특징 매핑으로 변환한다.

    Parameters
    ----------
    rec:
        LT 레코드.

    Returns
    -------
    dict
        :data:`FEATURE_DOCS` 의 키와 정확히 일치하는 특징 매핑.

    Notes
    -----
    임심부는 :data:`EXCLUDED_FEATURES` 에 따라 포함하지 않는다.
    """
    f, p, c, g = rec.formulation, rec.process, rec.container, rec.geometry
    wax = f.wax
    mps = [w.melting_point_C for w in wax.components]
    binned = wax.binned()
    wax_total = wax.total_pct

    ambient = (p.slow_cool_s or 0.0) + sum(
        s.duration_s for s in p.cooling_stages if s.is_ambient)
    chill_stages = [s for s in p.cooling_stages if not s.is_ambient]
    chill_s = sum(s.duration_s for s in chill_stages)

    structure = f"{c.structure_raw} {p.container_method_raw}"
    ct_notes = f"{c.ct_notes} {rec.defects.lt_notes}" if c.ct_notes else c.ct_notes

    feats: Dict[str, Any] = {
        # 제형
        "series": f.series.value,
        "is_emulsion": f.series is Series.EMULSION,
        "wax_total_pct": wax_total,
        "wax_le80_pct": binned["le80"],
        "wax_84_86_pct": binned["mid84_86"],
        "wax_88_92_pct": binned["high88_92"],
        "wax_le80_share": binned["le80"] / wax_total if wax_total else None,
        "wax_high_share": binned["high88_92"] / wax_total if wax_total else None,
        "wax_mp_weighted": wax.weighted_melting_point_C(),
        "wax_mp_max": max(mps) if mps else None,
        "wax_mp_min": min(mps) if mps else None,
        "wax_mp_span": (max(mps) - min(mps)) if mps else None,
        "oil_pct": f.oil_pct,
        "powder_pct": f.powder_pct,
        "water_pct": f.water_pct,
        "solids_pct": f.solids_pct,
        "oil_wax_ratio": f.oil_wax_ratio,
        "powder_wax_ratio": f.powder_wax_ratio,
        "hardness": _safe(f.hardness_lt),
        # 공정
        "fill_temp_C": p.fill_temp_C,
        "fill_temp_margin_C": (p.fill_temp_C - max(mps))
                              if (p.fill_temp_C is not None and mps) else None,
        "slow_cool_s": p.slow_cool_s or 0.0,
        "ambient_dwell_s": ambient,
        "chill_temp_C": p.cooling_setpoint_C,
        "chill_s": chill_s,
        "total_thermal_s": ambient + chill_s,
        "room_temp_C": p.room_temp_C,
        "room_humidity_pct": p.room_humidity_pct,
        # 용기 · 구조
        "container_material": c.body_material.value,
        "wall_k_W_mK": THERMAL_CONDUCTIVITY_W_MK[c.body_material],
        "depth_mm": c.depth_mm,
        "diameter_mm": g.diameter_mm,
        "aspect_ratio": (c.depth_mm / g.diameter_mm)
                        if (c.depth_mm and g.diameter_mm) else None,
        "fill_volume_cm3": _safe(g.fill_volume_cm3),
        "fill_mass_g": _safe(g.fill_mass_g),
        "structure_raw": structure,
        "back_fill": "백충전" in structure or c.fill_method.value == "백충전",
        "descending_fill": "하강 충전" in structure,
        "protective_cap": ("필캡" in structure) or ("보호캡" in structure),
        "direct_fill": "직접 충전" in structure,
        "tight_fit": c.tight_fit,
        "release_agent": c.release_agent,
        # CT 사전 위험 신호
        "ct_verdict": c.ct_verdict,
        "cap_removal_kgf": c.cap_removal_kgf,
        "cap_spec_ok": c.cap_removal_spec_ok,
    }
    for name, patterns in CT_WARNING_PATTERNS.items():
        feats[name] = _ct_flag(c.ct_notes, patterns)

    missing = set(FEATURE_DOCS) - set(feats)
    extra = set(feats) - set(FEATURE_DOCS)
    if missing or extra:  # pragma: no cover - 개발 중 계약 위반 방지
        raise AssertionError(f"특징 계약 불일치 — 누락 {sorted(missing)}, 초과 {sorted(extra)}")
    return feats


def describe_features(features: Mapping[str, Any]) -> str:
    """특징 매핑을 사람이 읽을 수 있는 여러 줄 문자열로 만든다."""
    lines = []
    for name in FEATURE_DOCS:
        v = features.get(name)
        shown = "미기재" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))
        lines.append(f"  {name:<22} = {shown:<22} {FEATURE_DOCS[name]}")
    return "\n".join(lines)
