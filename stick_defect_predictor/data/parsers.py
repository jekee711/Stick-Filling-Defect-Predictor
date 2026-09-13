"""LT/CT 보고서 원문 문자열을 수치로 변환하는 파서 모음.

현장 보고서는 자유 서술이라 ``'85~88℃ (연구소 80℃)'``, ``'실온 8분 → -16℃ 5분20초'``,
``'100% (깊이 1/2)'`` 같은 표기가 섞여 있다. 이 모듈의 함수들은 모두

* 실패 시 예외 대신 ``None`` 을 돌려주고,
* 해석 규칙을 docstring 에 명시하며,
* 괄호 안 부대 정보는 **버리지 않고** 별도로 돌려준다

는 원칙을 따른다. 조용한 오해석이 표본 10 건짜리 프로젝트에서 가장 위험하기 때문이다.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .schema import AxialZone, CoolingStage, Material

__all__ = [
    "strip_parentheticals",
    "parse_number",
    "parse_range_midpoint",
    "parse_temperature",
    "parse_duration",
    "parse_cooling_profile",
    "parse_mass_g",
    "parse_percent_ratio",
    "parse_fraction",
    "parse_axial_zone",
    "parse_depth_mm",
    "parse_materials",
    "is_missing",
]

#: 원문에서 '값 없음'을 뜻하는 표기들
_MISSING_TOKENS = {"", "-", "–", "—", "없음", "미기재", "원문 미기재", "미정", "n/a", "N/A"}

_NUM = r"[-+]?\d+(?:\.\d+)?"


def is_missing(text: Optional[str]) -> bool:
    """원문 값이 '없음/미기재' 계열인지 판정한다."""
    if text is None:
        return True
    t = str(text).strip()
    if t in _MISSING_TOKENS:
        return True
    return "미기재" in t or "확인 요청" in t


def strip_parentheticals(text: str) -> Tuple[str, List[str]]:
    """괄호(``()``, ``[]``) 내용을 본문에서 분리한다.

    현장 표기는 괄호 안에 연구소 조건·부대 조건을 덧붙이는 일이 잦다
    (``'89℃ (연구소 75~80℃)'``). 본문만 수치화하고 괄호 내용은 근거 보존용으로 돌려준다.

    Returns
    -------
    (본문, 괄호내용 리스트)

    Examples
    --------
    >>> strip_parentheticals('85℃ (충전기 88℃, 노즐 95℃)')
    ('85℃', ['충전기 88℃, 노즐 95℃'])
    """
    if not text:
        return "", []
    inner = re.findall(r"[(\[]([^)\]]*)[)\]]", text)
    body = re.sub(r"[(\[][^)\]]*[)\]]", " ", text)
    return re.sub(r"\s+", " ", body).strip(), [s.strip() for s in inner if s.strip()]


def parse_number(text: Optional[str]) -> Optional[float]:
    """문자열에서 첫 번째 수치를 뽑는다."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    m = re.search(_NUM, str(text))
    return float(m.group()) if m else None


def parse_range_midpoint(text: str) -> Optional[float]:
    """``'85~88'`` / ``'75-80'`` / ``'10-20'`` 형태 범위의 중앙값을 반환한다.

    범위가 아니면 첫 수치를 그대로 돌려준다. 음수 부호와 범위 구분자 ``-`` 의
    혼동을 피하기 위해, ``-`` 를 범위 구분자로 인정하는 것은 **앞 숫자 바로 뒤에
    붙어 있고 뒤에 숫자가 이어질 때**로 한정한다.
    """
    if not text:
        return None
    t = str(text).strip()
    m = re.search(rf"({_NUM})\s*[~∼]\s*({_NUM})", t)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    m = re.search(rf"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", t)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    return parse_number(t)


def parse_temperature(text: Optional[str]) -> Tuple[Optional[float], List[str]]:
    """온도 표기를 ℃ 값으로 변환한다.

    해석 규칙
    ---------
    1. 괄호 내용은 제외한다 (연구소/충전기/노즐 등 부대 온도).
    2. 남은 본문이 범위면 중앙값을 취한다 (``'85~88℃'`` → 86.5).
    3. ``'실온'`` 은 ``None`` 을 돌려준다 — 호출부에서 실내온도로 치환한다.

    Returns
    -------
    (온도 ℃ 또는 None, 괄호 내용 리스트)

    Examples
    --------
    >>> parse_temperature('85~88℃ (연구소 80℃)')
    (86.5, ['연구소 80℃'])
    >>> parse_temperature('-5℃')
    (-5.0, [])
    """
    if is_missing(text):
        return None, []
    body, notes = strip_parentheticals(str(text))
    if "실온" in body:
        return None, notes
    body = body.replace("도", "℃")
    m = re.search(rf"({_NUM})\s*[~∼]\s*({_NUM})\s*℃", body)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0, notes
    m = re.search(rf"({_NUM})\s*℃", body)
    if m:
        return float(m.group(1)), notes
    return parse_range_midpoint(body), notes


def parse_duration(text: Optional[str]) -> Optional[float]:
    """``'5분20초'`` / ``'4분'`` / ``'10-20분'`` / ``'6분00초'`` 를 초로 변환한다.

    범위 표기는 중앙값을 취한다 (``'10-20분'`` → 900 s).

    Examples
    --------
    >>> parse_duration('5분20초')
    320.0
    >>> parse_duration('10-20분')
    900.0
    """
    if is_missing(text):
        return None
    t = str(text)
    m = re.search(rf"({_NUM})\s*[~∼-]\s*({_NUM})\s*분", t)
    if m:
        minutes = (float(m.group(1)) + float(m.group(2))) / 2.0
        return minutes * 60.0
    total = 0.0
    found = False
    m = re.search(rf"({_NUM})\s*분", t)
    if m:
        total += float(m.group(1)) * 60.0
        found = True
    m = re.search(rf"({_NUM})\s*초", t)
    if m:
        total += float(m.group(1))
        found = True
    return total if found else None


def parse_cooling_profile(text: Optional[str]) -> Tuple[List[CoolingStage], List[str]]:
    """냉각 조건 원문을 단계 목록으로 변환한다.

    지원 표기
    ---------
    * ``'실온 8분 → -16℃ 5분20초'``  (다단)
    * ``'-5℃ / 4분30초'``            (단일, 슬래시 구분)
    * ``'-18℃ 15분'``                (단일, 공백 구분)
    * ``'-5℃ / 5분 (연구소 -16℃/15분)'`` (괄호 안 연구소 조건은 분리 보관)

    Returns
    -------
    (단계 리스트, 괄호 내용 리스트)

    Notes
    -----
    ``'실온'`` 단계의 :attr:`CoolingStage.temp_C` 는 ``None`` 으로 남긴다.
    실내온도 치환은 :meth:`ProcessConditions.effective_stages` 가 담당한다 —
    파서가 다른 열(실내온도)을 참조하지 않도록 책임을 분리한 것이다.
    """
    if is_missing(text):
        return [], []
    body, notes = strip_parentheticals(str(text))
    stages: List[CoolingStage] = []
    for seg in re.split(r"→|->", body):
        seg = seg.strip()
        if not seg or seg == "-":
            continue
        dur = parse_duration(seg)
        if dur is None:
            continue
        temp = None if "실온" in seg else parse_temperature(seg)[0]
        stages.append(CoolingStage(temp_C=temp, duration_s=dur, raw=seg))
    return stages, notes


def parse_mass_g(text: Optional[str]) -> Optional[float]:
    """충전 질량 표기를 g 으로 변환한다.

    해석 규칙
    ---------
    1. 괄호 안에 ``AVR`` 평균값이 있으면 **그 값을 우선**한다
       (``'24.2~24.5 g (AVR 24.4)'`` → 24.4).
    2. 범위면 중앙값 (``'16.1~16.2 g'`` → 16.15).
    3. 단일 값이면 그대로.
    """
    if is_missing(text):
        return None
    body, notes = strip_parentheticals(str(text))
    for n in notes:
        if "AVR" in n.upper():
            v = parse_number(n)
            if v is not None:
                return v
    return parse_range_midpoint(body)


def parse_percent_ratio(text: Optional[str]) -> Tuple[Optional[float], str]:
    """결함 발생 비율 표기를 0~1 비율로 변환한다.

    ``'100%'`` → 1.0, ``'약 10%'`` → 0.1, ``'3%'`` → 0.03.
    수치가 없는 서술형(``'80℃ 조건 시 얼굴면 미성형'``)은 ``None`` 을 돌려준다 —
    발생은 했으나 비율이 기재되지 않은 경우다.

    Returns
    -------
    (비율 0~1 또는 None, 괄호 안 부대 조건 문구)
    """
    if is_missing(text):
        return None, ""
    body, notes = strip_parentheticals(str(text))
    note = " / ".join(notes)
    m = re.search(rf"({_NUM})\s*%", body)
    if m:
        return float(m.group(1)) / 100.0, note
    return None, note


def parse_fraction(text: Optional[str]) -> Optional[float]:
    """``'1/2'``, ``'1/3'`` 같은 분수 표기를 실수로 변환한다.

    ``'100% (깊이 1/2)'`` 처럼 백분율과 섞여 있어도 분수만 골라낸다
    (``'100%'`` 의 ``100`` 은 분모·분자 패턴이 아니므로 걸리지 않는다).
    """
    if not text:
        return None
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text))
    if not m:
        return None
    num, den = float(m.group(1)), float(m.group(2))
    if den == 0:
        return None
    return num / den


def parse_axial_zone(text: Optional[str]) -> AxialZone:
    """원문 서술에서 축방향 구간을 읽는다 (얼굴면 = 상부 기준)."""
    if not text:
        return AxialZone.UNKNOWN
    t = str(text)
    if "하부" in t or "하단" in t or "바닥" in t:
        return AxialZone.LOWER
    if "상부" in t or "상단" in t or "얼굴면" in t:
        return AxialZone.UPPER
    if "중앙" in t or "중부" in t or "중단" in t:
        return AxialZone.MIDDLE
    if "전체" in t or "전량" in t:
        return AxialZone.WHOLE
    return AxialZone.UNKNOWN


def parse_depth_mm(text: Optional[str]) -> Tuple[Optional[float], Optional[float], str]:
    """CT '용기 깊이' 표기를 (충전 깊이, 용기 전장) 으로 분해한다.

    해석 규칙
    ---------
    * ``'25.1±0.1mm'`` → (25.1, None). 단일 값은 충전 깊이로 본다.
    * ``'34.8 / 47.4±0.1mm'`` → (34.8, 47.4). 두 값이면 앞이 충전 깊이, 뒤가 전장이다.

    두 값 표기의 해석 근거
    ----------------------
    앞 값을 충전 깊이로 두고 실충전량·추정 밀도로 직경을 역산하면 10 건 모두
    25~32 mm 범위(선스틱 통상 직경)에 들어온다. 뒤 값을 깊이로 쓰면 직경이
    비현실적으로 작아지므로 앞 값이 충전 공동(cavity) 깊이라고 판단했다.
    이 해석은 :class:`ValueSource.INFERRED` 로 표시된다.

    Returns
    -------
    (충전 깊이 mm, 용기 전장 mm 또는 None, 해석 근거 문구)
    """
    if is_missing(text):
        return None, None, "원문 미기재"
    t = str(text)
    # ±공차는 값이 아니므로 제거
    t_clean = re.sub(r"±\s*\d+(?:\.\d+)?", " ", t)
    nums = [float(x) for x in re.findall(_NUM, t_clean)]
    if not nums:
        return None, None, "수치 없음"
    if len(nums) == 1:
        return nums[0], None, "단일 값 → 충전 깊이"
    return nums[0], nums[-1], "두 값 표기 → 앞=충전 깊이, 뒤=용기 전장 (추정)"


#: 부품명 → 캡/외장 여부. 본체 재질 판정에서 후순위로 밀어낸다.
_CAP_WORDS = ("캡", "오버캡", "내캡", "외캡", "충진캡", "보호캡", "밑받침", "받침", "오링", "라벨")
#: 본체로 볼 수 있는 부품명 (우선순위 순)
_BODY_WORDS = ("용기", "하우징", "본체")


def parse_materials(text: Optional[str]) -> Tuple[Material, dict, str]:
    """용기 재질 원문에서 부품별 재질과 본체 재질을 읽는다.

    지원 표기
    ---------
    * ``'PP'``, ``'올 PP'``                       → 전 부품 PP
    * ``'용기&캡 PP'``                            → 용기 PP
    * ``'캡·용기·다이얼 PP / 접시 POM'``           → 그룹별 단일 재질
    * ``'용기·접시·다이얼 POM·PP·ABS / 캡 ABS'``   → 부품 수 = 재질 수이면 **위치 대응**

    Returns
    -------
    (본체 재질, {부품명: 재질}, 판정 근거 문구)

    Notes
    -----
    본체 재질은 열전도율을 통해 Layer 2 의 고화 속도에 직접 들어간다. 원문에
    본체가 특정되지 않으면 :data:`Material.UNKNOWN` 을 돌려주고, 기본값 대입 여부는
    로더가 출처를 남기며 결정한다 — 파서가 조용히 채우지 않는다.
    """
    if is_missing(text):
        return Material.UNKNOWN, {}, "원문 미기재"
    t = str(text)
    known = {m.value: m for m in Material if m is not Material.UNKNOWN}
    part_map: dict = {}

    for group in re.split(r"[/,]", t):
        group = group.strip()
        if not group:
            continue
        mats = [known[tok] for tok in re.findall(r"[A-Z]{2,4}", group) if tok in known]
        if not mats:
            continue
        # 재질 토큰을 제거하고 남은 부분이 부품명 목록
        names_part = re.sub(r"[A-Z+·]{2,}", " ", group)
        names = [n.strip(" ()·&") for n in re.split(r"[·&,]| ", names_part) if n.strip(" ()·&")]
        names = [n for n in names if n not in ("올", "사양")]
        if not names:
            part_map.setdefault("전체", mats[0])
            continue
        if len(names) == len(mats):
            for n, m in zip(names, mats):
                part_map[n] = m
        else:
            for n in names:
                part_map[n] = mats[0]

    if not part_map:
        return Material.UNKNOWN, {}, "재질 토큰 없음"

    for word in _BODY_WORDS:
        for name, mat in part_map.items():
            if word in name:
                return mat, part_map, f"부품명 '{name}' 을 본체로 보고 {mat.value} 적용"
    if "전체" in part_map:
        return part_map["전체"], part_map, f"전 부품 단일 재질 {part_map['전체'].value}"
    for name, mat in part_map.items():
        if not any(w in name for w in _CAP_WORDS):
            return mat, part_map, f"캡류를 제외한 첫 부품 '{name}' 기준 {mat.value} 적용"
    return Material.UNKNOWN, part_map, "본체 부품을 특정할 수 없음 (캡류만 기재)"
