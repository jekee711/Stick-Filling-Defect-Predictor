"""엑셀 데이터셋(선스틱_LT_결함예측_데이터셋.xlsx) → :class:`Dataset` 로더.

시트 구성
---------
====================  ==========================================================
시트                   내용
====================  ==========================================================
1_결함예측_데이터셋     제형 / 공정 / 자재 상용성 / 결함 결과 (70 열, 10 행) — 주 소스
2_LT_전체요약           LT 보고서 요약 — 교차 검증용
3_결함_매트릭스         결함 항목별 발생 현황 + 집계 — 교차 검증용
4_관찰사항              종합 관찰사항 — Layer 1 규칙 도출 근거 (rules.yaml)
5_제형원장_원본         왁스 융점대별 배합비, 경도 — 제형 보강
6_자재상용성_CT         용기 재질·깊이·중량, 캡 탈리, 내온도 — 용기 사양 보강
====================  ==========================================================

시트1 이 이미 시트5·6 의 값을 대부분 흡수하고 있으나, **용기 깊이만은 시트6 에만**
존재한다. 용기 깊이는 Layer 2 의 필수 입력이므로 시트6 을 제형코드로 조인한다.

로더는 값을 읽는 데서 끝내지 않고 :class:`DatasetIntegrity` 에 정합성 점검 결과를
쌓는다. 표본이 10 건뿐이라 한 건의 오독이 결론을 바꾸기 때문이다.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import load_workbook

from . import parsers as P
from .geometry import estimate_geometry
from .schema import (
    AxialZone,
    ContainerSpec,
    CorePin,
    Dataset,
    DatasetIntegrity,
    DefectObservation,
    DefectOutcome,
    DefectType,
    FillMethod,
    Formulation,
    Material,
    PinholeObservation,
    ProcessConditions,
    Series,
    TrialRecord,
    ValueSource,
    WaxComponent,
    WaxComposition,
)

__all__ = ["DEFAULT_DATASET_PATH", "load_dataset", "SHEET_MAIN", "SHEET_CT", "SHEET_LEDGER"]

SHEET_MAIN = "1_결함예측_데이터셋"
SHEET_SUMMARY = "2_LT_전체요약"
SHEET_MATRIX = "3_결함_매트릭스"
SHEET_OBSERVATIONS = "4_관찰사항"
SHEET_LEDGER = "5_제형원장_원본"
SHEET_CT = "6_자재상용성_CT"

#: 리포지토리 기준 기본 경로. 사내 데이터는 커밋하지 않으므로(.gitignore) 사용자가 직접 둔다.
DEFAULT_DATASET_PATH = os.path.join("data", "raw", "선스틱_LT_결함예측_데이터셋.xlsx")

#: 시트1 헤더 행 / 데이터 시작 행 (1-based)
_MAIN_HEADER_ROW = 4
_MAIN_FIRST_DATA_ROW = 5
_MAIN_LAST_DATA_ROW = 14

#: 시트1 결함 열 → 결함 유형
_DEFECT_COLUMNS: Dict[str, DefectType] = {
    "크랙": DefectType.CRACK,
    "기포": DefectType.BUBBLE,
    "얼굴면 뜯김·충전점": DefectType.FACE_TEAR,
    "얼굴면 오목": DefectType.FACE_DENT,
    "옆면 쓸림·뜯김": DefectType.SIDE_SCUFF,
    "함몰": DefectType.COLLAPSE,
    "핀홀": DefectType.PINHOLE,
    "이바리": DefectType.BURR,
    "기타 (이격·층생김 등)": DefectType.OTHER,
}

#: 본체 재질이 원문 미기재일 때 대입할 기본값.
#: 본 데이터셋에서 본체 재질이 특정된 7 건 중 6 건이 PP 이며, 전 건 백충전 선스틱 용기라
#: PP 가 업계 표준이다. 대입 시 출처를 ``DEFAULT`` 로 남겨 근거 출력에 드러낸다.
_DEFAULT_BODY_MATERIAL = Material.PP


def _norm(v: Any) -> str:
    """셀 값을 공백 정리된 문자열로 만든다."""
    if v is None:
        return ""
    return str(v).strip()


def _header_index(ws, row: int) -> Dict[str, int]:
    """헤더 행을 읽어 ``{헤더명: 열번호}`` 를 만든다."""
    idx: Dict[str, int] = {}
    for c in range(1, ws.max_column + 1):
        name = _norm(ws.cell(row, c).value)
        if name:
            idx[name] = c
    return idx


class _Row:
    """헤더명으로 셀에 접근하는 얇은 래퍼."""

    def __init__(self, ws, row: int, index: Dict[str, int]):
        self._ws, self._row, self._idx = ws, row, index

    def raw(self, header: str) -> str:
        """헤더명으로 셀의 문자열 값을 얻는다. 없는 헤더는 빈 문자열."""
        c = self._idx.get(header)
        return _norm(self._ws.cell(self._row, c).value) if c else ""

    def value(self, header: str) -> Any:
        """헤더명으로 셀의 원 값을 얻는다."""
        c = self._idx.get(header)
        return self._ws.cell(self._row, c).value if c else None

    def number(self, header: str) -> Optional[float]:
        """헤더명으로 셀의 수치를 얻는다."""
        v = self.value(header)
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        return P.parse_number(str(v))


# ---------------------------------------------------------------------------
# 부분 파서
# ---------------------------------------------------------------------------


def _parse_wax_composition(raw: str, row: _Row) -> WaxComposition:
    """``'84도7.1% / 88도3.5% / 86도2%'`` 형태의 왁스 조성을 해석한다."""
    import re

    comps: List[WaxComponent] = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*도\s*(\d+(?:\.\d+)?)\s*%", raw or ""):
        comps.append(WaxComponent(float(m.group(1)), float(m.group(2))))
    return WaxComposition(
        components=tuple(comps),
        raw=raw,
        sheet_pct_le80=row.number("왁스 ≤80℃(%)") or 0.0,
        sheet_pct_84_86=row.number("왁스 84~86℃(%)") or 0.0,
        sheet_pct_88_92=row.number("왁스 88~92℃(%)") or 0.0,
        sheet_total_pct=row.number("왁스 총량(%)") or 0.0,
    )


def _parse_series(raw: str) -> Series:
    """계열 문자열을 :class:`Series` 로 변환한다."""
    return Series.EMULSION if "유화" in raw else Series.OIL_DISPERSION


def _parse_core_pin(structure_raw: str, cause_text: str) -> Tuple[CorePin, ValueSource, str, bool]:
    """용기 구조 서술에서 임심부 유무와 밀착 충전 여부를 판정한다.

    판정 규칙
    ---------
    1. ``'임심부 없음'`` 이 명시되면 :data:`CorePin.ABSENT` (출처 ``ORIGINAL``).
    2. ``'밀착형'`` 은 용기 벽에 밀착 충전하는 구조로, 별도 심봉 없이 충전 공동 전체를
       채운다 → :data:`CorePin.ABSENT` (출처 ``INFERRED``).
       근거: 4_관찰사항 R7 — "전부 백충전·KR·밀착형 등 임심부가 없거나 용기에
       밀착 충전하는 구조".
    3. 그 외는 :data:`CorePin.UNKNOWN`. **추정으로 채우지 않는다** — 임심부는
       핀홀의 1 차 구조 인자라, 미상을 '있음'으로 낙관하면 위험을 과소평가한다.

    Returns
    -------
    (임심부, 출처, 판정 근거, 밀착형 여부)
    """
    text = f"{structure_raw} {cause_text}"
    tight = "밀착" in text
    if "임심부 없음" in text or "임심부가 없" in text:
        return CorePin.ABSENT, ValueSource.ORIGINAL, "원문에 '임심부 없음' 명시", tight
    if tight:
        return (CorePin.ABSENT, ValueSource.INFERRED,
                "'밀착형' 구조 → 심봉 없이 충전 공동 전체 충전으로 해석 (근거 4_관찰사항 R7)", tight)
    return CorePin.UNKNOWN, ValueSource.MISSING, "원문에 임심부 관련 기재 없음", tight


def _parse_defects(row: _Row) -> DefectOutcome:
    """시트1 의 결함 열들을 :class:`DefectOutcome` 으로 만든다."""
    cause = row.raw("원인 / 배경 (원문)")
    notes = row.raw("CT 특이사항")  # 시트1 에서는 LT 종합의견 특이사항이 이 열에 담긴다
    obs: Dict[DefectType, DefectObservation] = {}

    for header, dtype in _DEFECT_COLUMNS.items():
        raw = row.raw(header)
        occurred = bool(raw) and not P.is_missing(raw)
        ratio, note = P.parse_percent_ratio(raw)
        if dtype is DefectType.PINHOLE:
            obs[dtype] = _parse_pinhole(raw, occurred, ratio, note, cause)
        else:
            obs[dtype] = DefectObservation(dtype, occurred, ratio, raw, note)

    return DefectOutcome(
        observations=obs,
        n_defect_items=row.number("불량 항목 수"),
        n_full_rate_items=row.number("100% 발생 항목 수"),
        final_verdict=row.raw("최종 판정"),
        cause_text=cause,
        action_text=row.raw("조치 및 후속 (원문)"),
        lt_notes=notes,
    )


def _parse_pinhole(raw: str, occurred: bool, ratio: Optional[float],
                   note: str, cause_text: str) -> PinholeObservation:
    """핀홀 열 + 원인 서술에서 축방향 위치·깊이 비율까지 읽는다.

    Layer 2 의 검증 기준이 되는 2026-0006 의 '하부 1/3 구간' 기재는 결함 열이 아니라
    '원인 / 배경' 열에 있다. 따라서 두 열을 모두 훑는다.

    해석 규칙
    ---------
    * 결함 열의 ``'(깊이 1/2)'`` → :attr:`depth_fraction` 0.5, 구간은 미상.
      원문이 '깊이'라고만 하므로 얼굴면(상단)에서부터의 침투 깊이로 해석하지 않고
      구간 미상으로 남긴다.
    * 원인 열의 ``'핀홀(하부 1/3 구간)'`` → :attr:`depth_fraction` 1/3,
      :attr:`zone` = ``LOWER``.
    """
    if not occurred:
        return PinholeObservation(DefectType.PINHOLE, False, None, raw, note)

    depth_fraction = P.parse_fraction(note) or P.parse_fraction(raw)
    zone = AxialZone.UNKNOWN
    location_raw = note

    # 원인/배경 서술에서 '핀홀' 인접 구간 표현을 찾는다.
    if "핀홀" in cause_text:
        import re

        for m in re.finditer(r"핀홀[^.。·]{0,20}", cause_text):
            frag = m.group()
            z = P.parse_axial_zone(frag)
            fr = P.parse_fraction(frag)
            if z is not AxialZone.UNKNOWN or fr is not None:
                zone = z if z is not AxialZone.UNKNOWN else zone
                depth_fraction = fr if fr is not None else depth_fraction
                location_raw = (location_raw + " / " + frag.strip()).strip(" /")
                break

    return PinholeObservation(
        DefectType.PINHOLE, True, ratio, raw, note,
        depth_fraction=depth_fraction, zone=zone, location_raw=location_raw,
    )


def _parse_container(row: _Row, ct: Optional[_Row], integrity: DatasetIntegrity,
                     lt_no: str) -> ContainerSpec:
    """시트1 보라 열 + 시트6 CT 행으로 용기 사양을 구성한다."""
    material_raw = row.raw("용기 재질")
    body, part_map, basis = P.parse_materials(material_raw)
    body_source = ValueSource.ORIGINAL
    if body is Material.UNKNOWN:
        body = _DEFAULT_BODY_MATERIAL
        body_source = ValueSource.DEFAULT
        basis = (f"{basis} → 데이터셋 대표 재질 {_DEFAULT_BODY_MATERIAL.value} 대입 "
                 f"(본체 특정 7 건 중 6 건 PP)")
        integrity.add_note(lt_no, f"용기 본체 재질 미기재 → {_DEFAULT_BODY_MATERIAL.value} 대입")

    depth_raw = ct.raw("용기 깊이") if ct else ""
    depth_mm, total_len, depth_basis = P.parse_depth_mm(depth_raw)
    depth_source = ValueSource.ORIGINAL if depth_mm is not None else ValueSource.MISSING
    if total_len is not None:
        depth_source = ValueSource.INFERRED
    if depth_mm is None:
        integrity.add_issue(lt_no, "CT 용기 깊이 결측 → Layer 2 기하 추정 불가")

    structure_raw = row.raw("용기·충전 방식")
    core_pin, core_src, core_basis, tight = _parse_core_pin(
        structure_raw, row.raw("원인 / 배경 (원문)"))

    cap_kgf = row.number("캡 탈리 강도(kgf)")
    cap_ok: Optional[bool] = None
    cap_spec_raw = row.raw("캡탈리 기준(0.8~3.0)")
    if cap_spec_raw:
        cap_ok = "충족" in cap_spec_raw

    fill_type_raw = row.raw("CT 충전 타입")
    fill_method = FillMethod.BACK_FILL if "백충전" in fill_type_raw else FillMethod.UNKNOWN

    return ContainerSpec(
        ct_test_no=row.raw("CT Test No."),
        ct_verdict=row.raw("CT 최종 판정"),
        vendor=row.raw("용기 업체"),
        material_raw=material_raw,
        body_material=body,
        body_material_source=body_source,
        part_materials=part_map,
        depth_mm=depth_mm,
        depth_source=depth_source,
        total_length_mm=total_len,
        depth_raw=f"{depth_raw} ({depth_basis})" if depth_raw else "원문 미기재",
        fill_method=fill_method,
        core_pin=core_pin,
        core_pin_source=core_src,
        core_pin_basis=core_basis,
        tight_fit=tight,
        release_agent="이형제" in structure_raw,
        structure_raw=structure_raw,
        container_weight_g=P.parse_range_midpoint(row.raw("용기 중량(g)")),
        cap_removal_kgf=cap_kgf,
        cap_removal_spec_ok=cap_ok,
        drop_test_raw=row.raw("낙하 Test"),
        content_compat_raw=row.raw("내내용물"),
        thermal_test_raw=row.raw("내온도"),
        weight_loss_pct=row.number("감량(%)"),
        ct_notes=(ct.raw("CT 종합의견 특이사항") if ct else ""),
    )


def _parse_process(row: _Row) -> ProcessConditions:
    """시트1 주황 열로 공정 조건을 구성한다."""
    fill_raw = row.raw("LT 충전온도")
    fill_temp, fill_notes = P.parse_temperature(fill_raw)
    cooling_raw = row.raw("LT 냉각조건")
    stages, cool_notes = P.parse_cooling_profile(cooling_raw)
    slow_raw = row.raw("LT 서냉")

    return ProcessConditions(
        fill_temp_C=fill_temp,
        fill_temp_source=ValueSource.ORIGINAL if fill_temp is not None else ValueSource.MISSING,
        fill_temp_raw=fill_raw,
        cooling_stages=tuple(stages),
        cooling_raw=cooling_raw + ((" | 부기: " + "; ".join(cool_notes)) if cool_notes else ""),
        cooling_setpoint_C=row.number("LT 냉각 설정온도(℃)"),
        slow_cool_s=P.parse_duration(slow_raw),
        slow_cool_raw=slow_raw or "-",
        preheat_raw=row.raw("LT 예열") or "-",
        postheat_raw=row.raw("LT 후열") or "-",
        room_temp_C=row.number("실내온도(℃)"),
        room_humidity_pct=row.number("실내습도(%)"),
        line=row.raw("LINE / 설비"),
        lab_fill_temp_raw=row.raw("연구소 충진온도(℃)"),
        lab_cooling_raw=row.raw("연구소 냉각조건"),
        container_method_raw=row.raw("용기·충전 방식"),
    )


def _parse_formulation(row: _Row, ledger: Optional[_Row]) -> Formulation:
    """시트1 녹색 열 + 시트5 제형원장으로 제형을 구성한다."""
    wax = _parse_wax_composition(row.raw("왁스 조성 (녹는점별)"), row)
    hardness_lt = row.number("경도 (LT 기준)")
    spec_raw = row.raw("경도 Spec")
    # 2024-0039 만 LT 원문에 수치가 없어 원장값을 대입했다 (4_관찰사항 R11).
    src = ValueSource.ORIGINAL
    if "수치 미기재" in spec_raw or (ledger and "대입" in ledger.raw("경도 (LT 기준)")):
        src = ValueSource.DEFAULT

    return Formulation(
        code=int(row.number("제형코드") or 0),
        ledger_name=row.raw("제품명 (제형 원장)"),
        series=_parse_series(row.raw("계열")),
        wax=wax,
        oil_pct=row.number("오일 총량(%)") or 0.0,
        powder_pct=row.number("파우더 총량(%)") or 0.0,
        water_pct=row.number("물 총량(%)") or 0.0,
        hardness_lt=hardness_lt if hardness_lt is not None else float("nan"),
        hardness_lt_source=src,
        hardness_spec_raw=spec_raw,
        hardness_ledger=row.number("참고: 제형원장 경도"),
        hardness_ct=row.number("CT 경도"),
    )


# ---------------------------------------------------------------------------
# 정합성 점검
# ---------------------------------------------------------------------------


def _check_integrity(rec: TrialRecord, row: _Row, integrity: DatasetIntegrity) -> None:
    """레코드 내부 값들의 모순을 점검한다.

    파싱 성공 여부가 아니라 **값들 사이의 정합**을 본다. 표본이 10 건이라
    한 건의 오독이 결론을 뒤집기 때문에, 조용히 넘어가지 않고 전부 보고한다.
    """
    lt = rec.lt_no
    f = rec.formulation

    # 1) 왁스 융점 구간 재집계 vs 시트 기재 구간
    mismatch = f.wax.band_mismatch()
    if mismatch:
        detail = ", ".join(f"{k} {v:+.2f}%p" for k, v in mismatch.items())
        integrity.add_issue(lt, f"왁스 융점 구간 불일치 (원문 재집계 - 시트 기재): {detail}")

    # 2) 고형분 = 왁스 + 파우더
    sheet_solids = row.number("고형분(왁스+파우더,%)")
    if sheet_solids is not None and abs(sheet_solids - f.solids_pct) > 0.05:
        integrity.add_issue(lt, f"고형분 불일치: 계산 {f.solids_pct:.1f}% vs 시트 {sheet_solids:.1f}%")

    # 3) 오일/왁스 · 파우더/왁스 비
    for header, calc in (("오일/왁스 비", f.oil_wax_ratio), ("파우더/왁스 비", f.powder_wax_ratio)):
        sheet_v = row.number(header)
        if sheet_v is not None and calc is not None and abs(sheet_v - calc) > 0.01:
            integrity.add_issue(lt, f"{header} 불일치: 계산 {calc:.3f} vs 시트 {sheet_v:.3f}")

    # 4) 조성 합계 (잔부가 음수면 입력 오류)
    if f.balance_pct < -0.05:
        integrity.add_issue(lt, f"조성 합계가 100% 초과 (잔부 {f.balance_pct:.1f}%)")

    # 5) 냉각 설정온도 vs 파싱된 마지막 단계 온도
    if rec.process.cooling_setpoint_C is not None and rec.process.cooling_stages:
        last = rec.process.cooling_stages[-1].temp_C
        if last is not None and abs(last - rec.process.cooling_setpoint_C) > 0.01:
            integrity.add_issue(
                lt, f"냉각 설정온도 불일치: 시트 {rec.process.cooling_setpoint_C}℃ vs "
                    f"프로파일 마지막 단계 {last}℃")

    # 6) 결함 항목 수
    occurred = [d for d, o in rec.defects.observations.items() if o.occurred]
    if rec.defects.n_defect_items is not None and len(occurred) != int(rec.defects.n_defect_items):
        integrity.add_issue(
            lt, f"불량 항목 수 불일치: 파싱 {len(occurred)} vs 시트 {int(rec.defects.n_defect_items)}")
    n_full = sum(1 for d in occurred if rec.defects.observations[d].ratio == 1.0)
    if rec.defects.n_full_rate_items is not None and n_full != int(rec.defects.n_full_rate_items):
        integrity.add_note(
            lt, f"100% 발생 항목 수 차이: 파싱 {n_full} vs 시트 {int(rec.defects.n_full_rate_items)}")

    # 7) 기하 추정 타당성 — 선스틱 통상 직경 범위
    d = rec.geometry.diameter_mm
    if d is not None and not (20.0 <= d <= 40.0):
        integrity.add_issue(lt, f"추정 직경 {d:.1f} mm 이 선스틱 통상 범위(20~40mm)를 벗어남")

    # 8) 충전온도 - 최고 융점 왁스 (충전 시 전 왁스가 녹아 있어야 한다)
    if rec.process.fill_temp_C is not None and f.wax.components:
        top_mp = max(c.melting_point_C for c in f.wax.components)
        if rec.process.fill_temp_C < top_mp:
            integrity.add_note(
                lt, f"충전온도 {rec.process.fill_temp_C:.0f}℃ 가 최고 융점 왁스 {top_mp:.0f}℃ 미만 "
                    f"→ 미용융 잔류 가능")


# ---------------------------------------------------------------------------
# 공개 API
# ---------------------------------------------------------------------------


def load_dataset(path: str = DEFAULT_DATASET_PATH) -> Dataset:
    """엑셀 데이터셋을 읽어 :class:`Dataset` 을 만든다.

    Parameters
    ----------
    path:
        엑셀 파일 경로. 기본값은 :data:`DEFAULT_DATASET_PATH`.

    Returns
    -------
    Dataset
        10 건의 :class:`TrialRecord` 와 정합성 점검 결과.

    Raises
    ------
    FileNotFoundError
        파일이 없을 때. 사내 데이터는 리포지토리에 커밋하지 않으므로
        ``data/raw/`` 에 직접 두어야 한다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"데이터셋을 찾을 수 없습니다: {path}\n"
            f"사내 처방 데이터는 DRM 대상이라 리포지토리에 포함하지 않습니다. "
            f"원본 엑셀을 '{DEFAULT_DATASET_PATH}' 에 두고 다시 실행하세요.")

    wb = load_workbook(path, data_only=True, read_only=False)
    ws = wb[SHEET_MAIN]
    main_idx = _header_index(ws, _MAIN_HEADER_ROW)

    ws_ct = wb[SHEET_CT]
    ct_idx = _header_index(ws_ct, 4)
    ct_by_code: Dict[int, _Row] = {}
    for r in range(5, ws_ct.max_row + 1):
        row = _Row(ws_ct, r, ct_idx)
        code = row.number("제형코드")
        if code is not None:
            ct_by_code[int(code)] = row

    ws_lg = wb[SHEET_LEDGER]
    lg_idx = _header_index(ws_lg, 4)
    ledger_by_code: Dict[int, _Row] = {}
    for r in range(5, ws_lg.max_row + 1):
        row = _Row(ws_lg, r, lg_idx)
        code = row.number("제형코드")
        if code is not None:
            ledger_by_code[int(code)] = row

    integrity = DatasetIntegrity()
    records: List[TrialRecord] = []

    for r in range(_MAIN_FIRST_DATA_ROW, _MAIN_LAST_DATA_ROW + 1):
        row = _Row(ws, r, main_idx)
        lt_no = row.raw("L/T 번호")
        if not lt_no:
            continue
        code = int(row.number("제형코드") or 0)
        formulation = _parse_formulation(row, ledger_by_code.get(code))
        process = _parse_process(row)
        container = _parse_container(row, ct_by_code.get(code), integrity, lt_no)
        defects = _parse_defects(row)
        fill_mass = P.parse_mass_g(row.raw("실충전량"))
        geometry = estimate_geometry(formulation, fill_mass, container.depth_mm)

        rec = TrialRecord(
            no=int(row.number("No") or 0),
            lt_no=lt_no,
            stage=row.raw("차수"),
            customer=row.raw("고객사"),
            product_name=row.raw("제품명 (LT)"),
            trial_date=row.raw("시행일"),
            formulation=formulation,
            process=process,
            container=container,
            defects=defects,
            geometry=geometry,
            declared_mass_raw=row.raw("표시용량"),
            fill_mass_raw=row.raw("실충전량"),
            quantity_raw=row.raw("L/T 수량"),
            owners=row.raw("담당"),
        )
        _check_integrity(rec, row, integrity)
        records.append(rec)

    integrity.n_records = len(records)
    if len(records) != 10:
        integrity.add_issue("데이터셋", f"기대 10 건, 실제 {len(records)} 건")

    _cross_check_matrix(wb, records, integrity)
    wb.close()
    return Dataset(tuple(records), integrity, os.path.abspath(path))


def _cross_check_matrix(wb, records: List[TrialRecord], integrity: DatasetIntegrity) -> None:
    """시트3 '결함 항목별 발생 건수' 집계와 로딩 결과를 대조한다.

    시트1(원천)과 시트3(집계)은 서로 다른 사람이 정리했을 수 있으므로,
    양쪽이 어긋나면 어느 쪽이든 오독이 있다는 신호다.
    """
    from .schema import defect_counts

    if SHEET_MATRIX not in wb.sheetnames:
        return
    ws = wb[SHEET_MATRIX]
    header_row, count_row = 17, 18
    header_to_col = {}
    for c in range(1, ws.max_column + 1):
        name = _norm(ws.cell(header_row, c).value)
        if name in _DEFECT_COLUMNS:
            header_to_col[name] = c
    if not header_to_col:
        return

    counts = defect_counts(records)
    for name, col in header_to_col.items():
        sheet_n = ws.cell(count_row, col).value
        if sheet_n is None:
            continue
        parsed_n = counts[_DEFECT_COLUMNS[name]]
        if int(sheet_n) != parsed_n:
            integrity.add_issue(
                "시트3 대조", f"'{name}' 발생 건수 불일치: 파싱 {parsed_n} vs 시트3 {int(sheet_n)}")
