"""로딩 결과를 CLI 표로 렌더링한다.

한글은 터미널에서 2 칸을 차지하므로 :mod:`unicodedata` 의 East Asian Width 로
실제 표시 폭을 계산해 정렬한다. 외부 테이블 라이브러리에 의존하지 않는다
(완전 오프라인 · 무빌드 원칙).
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, List, Optional, Sequence

from .schema import Dataset, DefectType, TrialRecord, ValueSource, defect_counts

__all__ = ["display_width", "render_table", "format_dataset_report"]


def display_width(text: str) -> int:
    """터미널 표시 폭 (전각 문자는 2 칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    """표시 폭 기준으로 문자열을 채운다."""
    gap = max(0, width - display_width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def render_table(headers: Sequence[str], rows: Iterable[Sequence[str]],
                 aligns: Optional[Sequence[str]] = None, title: str = "") -> str:
    """박스 문자 없이 읽히는 단순 표를 만든다.

    Parameters
    ----------
    headers:
        열 제목.
    rows:
        행 데이터 (문자열 시퀀스).
    aligns:
        열별 정렬 ``'left'|'right'|'center'``. 생략 시 전부 왼쪽.
    title:
        표 위에 붙일 제목.
    """
    rows = [[str(c) for c in r] for r in rows]
    aligns = list(aligns or ["left"] * len(headers))
    widths = [display_width(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], display_width(c))

    sep = "─" * (sum(widths) + 3 * (len(widths) - 1))
    out: List[str] = []
    if title:
        out.append(title)
    out.append(sep)
    out.append("   ".join(_pad(h, w, "center") for h, w in zip(headers, widths)))
    out.append(sep)
    for r in rows:
        out.append("   ".join(_pad(c, w, a) for c, w, a in zip(r, widths, aligns)))
    out.append(sep)
    return "\n".join(out)


def _fmt(v, spec: str = ".1f", dash: str = "-") -> str:
    """수치를 포맷하되 ``None``/NaN 은 대시로 표시한다."""
    if v is None:
        return dash
    try:
        if v != v:  # NaN
            return dash
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def _defect_mark(rec: TrialRecord, d: DefectType) -> str:
    """결함 발생 여부를 짧은 마크로 표시한다 (색 없이 라벨로 구분)."""
    o = rec.defects.observations.get(d)
    if not o or not o.occurred:
        return "·"
    if o.ratio is None:
        return "O"
    return f"{o.ratio * 100:.0f}%"


def _identity_table(ds: Dataset) -> str:
    """표 1 — 식별 및 제형 조성."""
    headers = ["No", "L/T 번호", "차수", "고객사", "제품명(LT)", "계열",
               "왁스≤80", "84~86", "88~92", "왁스계", "오일", "파우더", "물", "고형분", "경도"]
    aligns = ["right", "left", "left", "left", "left", "left"] + ["right"] * 9
    rows = []
    for r in ds:
        f = r.formulation
        b = f.wax.binned()
        name = r.product_name if display_width(r.product_name) <= 26 else r.product_name[:12] + "…"
        cust = r.customer if display_width(r.customer) <= 16 else r.customer[:7] + "…"
        hard = _fmt(f.hardness_lt, ".0f")
        if f.hardness_lt_source is ValueSource.DEFAULT:
            hard += "*"
        rows.append([r.no, r.lt_no, r.stage, cust, name, f.series.value,
                     _fmt(b["le80"], ".1f"), _fmt(b["mid84_86"], ".1f"),
                     _fmt(b["high88_92"], ".1f"), _fmt(f.wax.total_pct, ".1f"),
                     _fmt(f.oil_pct, ".0f"), _fmt(f.powder_pct, ".1f"),
                     _fmt(f.water_pct, ".0f"), _fmt(f.solids_pct, ".1f"), hard])
    return render_table(headers, rows, aligns,
                        "■ 표 1 — 식별 · 제형 조성 (왁스는 원문 융점별 배합비를 재집계, 단위 %)")


def _process_table(ds: Dataset) -> str:
    """표 2 — 공정 조건."""
    headers = ["L/T 번호", "충전온도℃", "서냉 s", "냉각 프로파일 (파싱 결과)",
               "총냉각 s", "실온℃", "습도%", "LINE"]
    aligns = ["left", "right", "right", "left", "right", "right", "right", "left"]
    rows = []
    for r in ds:
        p = r.process
        prof = " → ".join(
            f"{'실온' if s.is_ambient else format(s.temp_C, '.0f') + '℃'}/{s.duration_s:.0f}s"
            for s in p.cooling_stages) or "-"
        line = p.line.split("/")[0].strip() or "-"
        rows.append([r.lt_no, _fmt(p.fill_temp_C, ".1f"), _fmt(p.slow_cool_s, ".0f"),
                     prof, _fmt(p.total_cooling_s, ".0f"), _fmt(p.room_temp_C, ".1f"),
                     _fmt(p.room_humidity_pct, ".0f"), line])
    return render_table(headers, rows, aligns, "■ 표 2 — 공정 조건 (LT 실행 기준, 연구소 조건은 참고용)")


def _container_table(ds: Dataset) -> str:
    """표 3 — 용기 사양 및 추정 기하."""
    headers = ["L/T 번호", "본체재질", "깊이mm", "전장mm", "충전g", "밀도g/cc",
               "부피cc", "추정직경mm", "임심부†", "밀착", "이형제", "캡탈리kgf", "CT판정"]
    aligns = ["left", "left", "right", "right", "right", "right", "right", "right",
              "left", "center", "center", "right", "left"]
    rows = []
    for r in ds:
        c, g = r.container, r.geometry
        mat = c.body_material.value + ("*" if c.body_material_source is ValueSource.DEFAULT else "")
        core = c.core_pin.value + ("*" if c.core_pin_source is ValueSource.INFERRED else "")
        rows.append([r.lt_no, mat, _fmt(c.depth_mm), _fmt(c.total_length_mm),
                     _fmt(g.fill_mass_g, ".2f"), _fmt(g.bulk_density_g_cm3, ".3f"),
                     _fmt(g.fill_volume_cm3, ".2f"), _fmt(g.diameter_mm),
                     core, "Y" if c.tight_fit else "·", "Y" if c.release_agent else "·",
                     _fmt(c.cap_removal_kgf, ".1f"), c.ct_verdict or "-"])
    table = render_table(headers, rows, aligns,
                         "■ 표 3 — 용기 사양 · 추정 기하 (직경은 질량·밀도·깊이 역산값 = 추정치)")
    return (table + "\n† 임심부는 원문 보존용 참고 열이다. 담당자 지정에 따라 Layer 1 규칙 입력과 "
            "Layer 2 물리 입력에서 제외한다 (rules/features.py EXCLUDED_FEATURES).")


def _defect_table(ds: Dataset) -> str:
    """표 4 — 결함 결과 (Y)."""
    predicted = DefectType.predicted()
    headers = ["L/T 번호"] + [d.value for d in predicted] + ["항목수", "최종판정", "핀홀 위치·깊이"]
    aligns = ["left"] + ["center"] * len(predicted) + ["right", "left", "left"]
    rows = []
    for r in ds:
        ph = r.defects.pinhole
        loc = "-"
        if ph.occurred:
            parts = []
            if ph.zone.value != "미상":
                parts.append(ph.zone.value)
            if ph.depth_fraction is not None:
                parts.append(f"{ph.depth_fraction:.2f} (≈{ph.location_raw})")
            loc = " ".join(parts) if parts else "구간 미기재"
        rows.append([r.lt_no] + [_defect_mark(r, d) for d in predicted]
                    + [_fmt(r.defects.n_defect_items, ".0f"),
                       r.defects.final_verdict or "-", loc])
    table = render_table(headers, rows, aligns,
                         "■ 표 4 — 결함 결과 Y (· = 미발생/미시험, 숫자 = 원문 기재 발생 비율)")

    counts = defect_counts(list(ds))
    summary = "   ".join(f"{d.value} {counts[d]}/10" for d in predicted)
    return table + "\n합계: " + summary


def _integrity_section(ds: Dataset) -> str:
    """정합성 점검 결과 출력."""
    out = ["■ 정합성 점검"]
    ig = ds.integrity
    out.append(f"  레코드 수 : {ig.n_records} 건 (기대 10 건)")
    out.append(f"  치명 불일치: {len(ig.issues)} 건")
    for i in ig.issues:
        out.append(f"    ✗ {i}")
    if not ig.issues:
        out.append("    ✓ 왁스 융점 구간 재집계 · 고형분 · 오일/왁스비 · 파우더/왁스비 ·")
        out.append("      냉각 설정온도 · 불량 항목 수 · 시트3 발생 건수 대조 · 추정 직경 범위 — 전부 일치")
    out.append(f"  참고 사항  : {len(ig.notes)} 건")
    for n in ig.notes:
        out.append(f"    · {n}")
    return "\n".join(out)


def _provenance_section(ds: Dataset) -> str:
    """추정·대입으로 채운 값의 출처를 한데 모아 보여준다."""
    out = ["■ 원문이 아닌 값 (추정 · 대입) — 상위 계층 판정 시 근거에 함께 표기해야 함"]
    for r in ds:
        lines: List[str] = []
        if r.formulation.hardness_lt_source is not ValueSource.ORIGINAL:
            lines.append(f"경도 {r.formulation.hardness_lt:.0f} ← {r.formulation.hardness_lt_source.value} "
                         f"(원장값 대입, 근거 4_관찰사항 R11)")
        if r.container.body_material_source is not ValueSource.ORIGINAL:
            lines.append(f"본체 재질 {r.container.body_material.value} ← {r.container.body_material_source.value}")
        if r.container.core_pin_source in (ValueSource.INFERRED, ValueSource.MISSING):
            lines.append(f"임심부 {r.container.core_pin.value} ← {r.container.core_pin_source.value}: "
                         f"{r.container.core_pin_basis}")
        if r.container.depth_source is ValueSource.INFERRED:
            lines.append(f"용기 깊이 {r.container.depth_mm} mm ← {r.container.depth_raw}")
        if r.geometry.diameter_mm is not None:
            lines.append(f"직경 {r.geometry.diameter_mm:.1f} mm ← 계산: {r.geometry.basis}")
        if lines:
            out.append(f"  [{r.lt_no}]")
            out.extend(f"      - {l}" for l in lines)
    return "\n".join(out)


def format_dataset_report(ds: Dataset) -> str:
    """1 단계 검수용 전체 보고서 문자열을 만든다."""
    parts = [
        "=" * 100,
        "선스틱 충진 결함 예측 — 1 단계: 데이터 로더 + 스키마 검수 보고서",
        f"소스: {ds.source_path}",
        "=" * 100,
        "",
        _identity_table(ds), "",
        _process_table(ds), "",
        _container_table(ds), "",
        _defect_table(ds), "",
        _integrity_section(ds), "",
        _provenance_section(ds), "",
        "범례: * = 원문값이 아닌 대입/추정 값",
        "=" * 100,
    ]
    return "\n".join(parts)
