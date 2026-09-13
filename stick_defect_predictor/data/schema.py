"""LT(Line Trial) 데이터셋의 도메인 스키마 정의.

이 모듈은 **순수 dataclass + Enum 만** 사용한다. pandas / openpyxl / pydantic /
FastAPI 에 의존하지 않으므로 physics·rules·validation 계층이 자유롭게 임포트할 수 있다.

스키마 설계 원칙
----------------
* 원문(raw) 문자열을 항상 함께 보존한다. 파싱 결과가 의심스러울 때 근거를 되짚기 위함이며,
  "모든 판정에 근거를 출력한다"는 프로젝트 제약을 데이터 계층에서부터 지키기 위함이다.
* 원문에 값이 없으면 ``None`` 으로 두고, 추정으로 채운 값은 별도의 ``*_source`` 필드에
  출처(:class:`ValueSource`)를 남긴다. 결측을 조용히 기본값으로 덮지 않는다.
* 단위는 SI 를 기본으로 하되, 현장 보고서 관행상 mm / ℃ / g / % 를 그대로 쓰는 필드는
  필드명에 단위를 명시한다(``depth_mm``, ``fill_temp_C`` 등).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 열거형
# ---------------------------------------------------------------------------


class ValueSource(str, Enum):
    """필드 값이 어디서 왔는지 나타내는 출처 표시.

    Layer 1·2 의 판정 근거 출력에서 "이 값은 원문이 아니라 추정치"임을 드러내는 데 쓴다.
    """

    ORIGINAL = "원문"          #: LT/CT 보고서 원문에 직접 기재된 값
    DERIVED = "계산"           #: 원문 값들로부터 결정론적으로 계산한 값
    INFERRED = "추정"          #: 원문 서술을 해석해 추정한 값 (해석 여지 있음)
    DEFAULT = "기본값"         #: 원문에 없어 데이터셋 대표값을 대입한 값
    MISSING = "미기재"         #: 원문에 없고 대입도 하지 않은 값


class Series(str, Enum):
    """제형 계열."""

    EMULSION = "유화"          #: 물 상(相)을 포함하는 유화 제형
    OIL_DISPERSION = "유분산"  #: 물 없이 오일에 분산시킨 제형

    @property
    def contains_water(self) -> bool:
        """유화 제형은 물 상을 포함한다."""
        return self is Series.EMULSION


class Material(str, Enum):
    """용기 부품 재질.

    열전도율은 :mod:`stick_defect_predictor.physics` 에서 사용한다
    (PP 0.22 / ABS 0.17 / POM 0.31 W·m⁻¹·K⁻¹ — 프로젝트 사양 지정값).
    """

    PP = "PP"
    ABS = "ABS"
    POM = "POM"
    POK = "POK"
    TPE = "TPE"
    NBR = "NBR"
    UNKNOWN = "미상"


class CorePin(str, Enum):
    """임심부(중심 심봉, core pin) 유무.

    임심부가 있으면 충전물이 환형(annulus)으로 채워져 두께가 얇아지고,
    없으면 원기둥 전체가 한꺼번에 고화되어 중심부 고화가 늦어진다.
    핀홀 발생의 1차 구조 인자다.
    """

    PRESENT = "있음"
    ABSENT = "없음"
    UNKNOWN = "미상"


class FillMethod(str, Enum):
    """충전 방식. 본 데이터셋은 전 건 백충전이며, 하위 구조가 세부 인자가 된다."""

    BACK_FILL = "백충전"
    FRONT_FILL = "프론트충전"
    UNKNOWN = "미상"


class DefectType(str, Enum):
    """결함 항목. Layer 1 이 위험도를 산출하는 대상은 앞의 5 종이다.

    프론트 충전 3 건이 분석 범위에서 제외되면서 크랙·얼굴면 오목·함몰은
    데이터셋 내 발생 건수가 0 이 되었다(4_관찰사항 R5). 열은 유지하되
    규칙 계층의 예측 대상에서는 제외한다.
    """

    PINHOLE = "핀홀"
    FACE_TEAR = "얼굴면 뜯김·충전점"
    SIDE_SCUFF = "옆면 쓸림·뜯김"
    BUBBLE = "기포"
    BURR = "이바리"
    # --- 아래 4 종은 본 데이터셋 내 발생 0 건 (범위 제외 효과) ---
    CRACK = "크랙"
    FACE_DENT = "얼굴면 오목"
    COLLAPSE = "함몰"
    OTHER = "기타"

    @classmethod
    def predicted(cls) -> tuple["DefectType", ...]:
        """Layer 1 규칙 엔진이 위험도를 출력하는 결함 5 종."""
        return (cls.PINHOLE, cls.FACE_TEAR, cls.SIDE_SCUFF, cls.BUBBLE, cls.BURR)


class AxialZone(str, Enum):
    """스틱 축방향 구간. 핀홀 발생 위치 기술에 쓴다 (얼굴면 = 상단 기준)."""

    UPPER = "상부"
    MIDDLE = "중부"
    LOWER = "하부"
    WHOLE = "전체"
    UNKNOWN = "미상"


# ---------------------------------------------------------------------------
# 제형
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WaxComponent:
    """녹는점별 왁스 1 성분.

    Attributes
    ----------
    melting_point_C:
        원문 기재 녹는점 (℃). 예) ``'84도6%'`` → 84.0
    percent:
        전체 처방 대비 배합비 (%). 예) ``'84도6%'`` → 6.0
    """

    melting_point_C: float
    percent: float


@dataclass(frozen=True)
class WaxComposition:
    """제형의 왁스 조성 전체.

    원문은 ``'84도7.1% / 88도3.5% / 86도2%'`` 형태의 문자열이며,
    데이터셋 시트에는 이를 3 개 융점대(≤80 / 84~86 / 88~92)로 재집계한 열이 따로 있다.
    두 값을 모두 보존하고 :meth:`band_mismatch` 로 상호 검증한다.

    Notes
    -----
    물리 계층(β_eff 가중평균)은 ``components`` 의 개별 융점을 그대로 쓰는 편이
    3 구간 재집계보다 정보 손실이 적다. 시트의 구간 열은 규칙 계층과 교차 검증용으로 둔다.
    """

    components: tuple[WaxComponent, ...]
    raw: str
    #: 시트 기재 구간별 배합비 (%)
    sheet_pct_le80: float
    sheet_pct_84_86: float
    sheet_pct_88_92: float
    sheet_total_pct: float

    # -- 구간 경계 (프로젝트 사양 지정) --
    BAND_LOW_MAX: float = 80.0
    BAND_MID_MIN: float = 84.0
    BAND_MID_MAX: float = 86.0
    BAND_HIGH_MIN: float = 88.0

    @property
    def total_pct(self) -> float:
        """개별 성분 배합비 합계 (%)."""
        return sum(c.percent for c in self.components)

    def binned(self) -> Dict[str, float]:
        """개별 성분을 3 융점 구간으로 재집계한다.

        Returns
        -------
        dict
            ``{'le80': …, 'mid84_86': …, 'high88_92': …}`` (%).
            구간 사이(예: 81~83℃)에 걸리는 성분이 있으면 가장 가까운 구간으로 넣지 않고
            ``'unbinned'`` 키에 모아 둔다 — 조용한 오분류를 막기 위함이다.
        """
        out = {"le80": 0.0, "mid84_86": 0.0, "high88_92": 0.0, "unbinned": 0.0}
        for c in self.components:
            if c.melting_point_C <= self.BAND_LOW_MAX:
                out["le80"] += c.percent
            elif self.BAND_MID_MIN <= c.melting_point_C <= self.BAND_MID_MAX:
                out["mid84_86"] += c.percent
            elif c.melting_point_C >= self.BAND_HIGH_MIN:
                out["high88_92"] += c.percent
            else:
                out["unbinned"] += c.percent
        return out

    def band_mismatch(self, tol: float = 0.05) -> Dict[str, float]:
        """시트 기재 구간 배합비와 원문 재집계 결과의 차이를 반환한다.

        Parameters
        ----------
        tol:
            무시할 절대 오차 (%). 반올림 표기 차이를 걸러낸다.

        Returns
        -------
        dict
            ``tol`` 을 초과하는 항목만 담은 ``{항목: 차이}``. 비어 있으면 일치.
        """
        b = self.binned()
        diffs = {
            "le80": b["le80"] - self.sheet_pct_le80,
            "mid84_86": b["mid84_86"] - self.sheet_pct_84_86,
            "high88_92": b["high88_92"] - self.sheet_pct_88_92,
            "total": self.total_pct - self.sheet_total_pct,
            "unbinned": b["unbinned"],
        }
        return {k: v for k, v in diffs.items() if abs(v) > tol}

    def weighted_melting_point_C(self) -> Optional[float]:
        """배합비 가중 평균 융점 (℃). 성분이 없으면 ``None``."""
        total = self.total_pct
        if total <= 0:
            return None
        return sum(c.melting_point_C * c.percent for c in self.components) / total


@dataclass(frozen=True)
class Formulation:
    """제형 조성 및 물성 (시트1 녹색 열 + 시트5 제형원장)."""

    code: int                      #: 제형코드 1~10 (재부여된 번호)
    ledger_name: str               #: 제형 원장 기재 제품명
    series: Series
    wax: WaxComposition
    oil_pct: float
    powder_pct: float
    water_pct: float
    hardness_lt: float             #: 기준 경도 — LT 보고서 실측값 (담당자 지정 기준)
    hardness_lt_source: ValueSource
    hardness_spec_raw: str         #: 경도 Spec 원문 ('145~205', '미정' 등)
    hardness_ledger: Optional[float] = None   #: 제형 원장 기재 경도 (참고)
    hardness_ct: Optional[float] = None       #: CT 성적서 기재 경도 (참고)

    @property
    def solids_pct(self) -> float:
        """고형분 = 왁스 + 파우더 (%)."""
        return self.wax.total_pct + self.powder_pct

    @property
    def oil_wax_ratio(self) -> Optional[float]:
        """오일/왁스 비."""
        w = self.wax.total_pct
        return self.oil_pct / w if w > 0 else None

    @property
    def powder_wax_ratio(self) -> Optional[float]:
        """파우더/왁스 비."""
        w = self.wax.total_pct
        return self.powder_pct / w if w > 0 else None

    @property
    def balance_pct(self) -> float:
        """왁스·오일·파우더·물로 설명되지 않는 잔부 (%).

        원문 제형원장은 주요 4 군만 기재하므로 계면활성제·활성성분·향 등이 잔부로 남는다.
        음수가 나오면 조성 입력 오류를 뜻한다.
        """
        return 100.0 - (self.wax.total_pct + self.oil_pct + self.powder_pct + self.water_pct)


# ---------------------------------------------------------------------------
# 공정 조건
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoolingStage:
    """냉각 프로파일의 1 단계.

    Attributes
    ----------
    temp_C:
        해당 단계의 환경 온도 (℃). ``None`` 이면 '실온' 표기이며
        :attr:`ProcessConditions.room_temp_C` 를 대입해 쓴다.
    duration_s:
        지속 시간 (초). 원문이 범위('10-20분')면 중앙값.
    raw:
        해당 단계의 원문 조각.
    """

    temp_C: Optional[float]
    duration_s: float
    raw: str

    @property
    def is_ambient(self) -> bool:
        """'실온' 단계 여부."""
        return self.temp_C is None


@dataclass(frozen=True)
class ProcessConditions:
    """LT 현장 공정 조건 (시트1 주황 열).

    연구소(lab) 조건은 참고용이며, 기준은 LT 실행 조건이다.
    """

    fill_temp_C: Optional[float]        #: LT 충전온도 (℃), 범위 표기는 중앙값
    fill_temp_source: ValueSource
    fill_temp_raw: str
    cooling_stages: tuple[CoolingStage, ...]   #: LT 냉각 프로파일
    cooling_raw: str
    cooling_setpoint_C: Optional[float]        #: LT 냉각 설정온도 (시트 기재값)
    slow_cool_s: Optional[float] = None        #: LT 서냉 시간 (초), 없으면 None
    slow_cool_raw: str = "-"
    preheat_raw: str = "-"                     #: LT 예열
    postheat_raw: str = "-"                    #: LT 후열 (IR 등)
    room_temp_C: Optional[float] = None        #: 실내온도 (℃)
    room_humidity_pct: Optional[float] = None  #: 실내습도 (%)
    line: str = ""                             #: LINE / 설비
    lab_fill_temp_raw: str = ""                #: 연구소 충진온도 원문
    lab_cooling_raw: str = ""                  #: 연구소 냉각조건 원문
    container_method_raw: str = ""             #: 용기·충전 방식 원문

    @property
    def total_cooling_s(self) -> float:
        """LT 냉각 프로파일 총 시간 (초). 서냉은 포함하지 않는다."""
        return sum(s.duration_s for s in self.cooling_stages)

    def effective_stages(self) -> List[CoolingStage]:
        """서냉 단계를 앞에 붙이고 '실온'을 실내온도로 치환한 실효 프로파일.

        물리 계층(Stefan 문제)의 경계조건으로 바로 쓸 수 있는 형태다.
        서냉 시간이 기재되어 있으면 실내온도 단계로 선행시킨다.
        """
        stages: List[CoolingStage] = []
        if self.slow_cool_s:
            stages.append(CoolingStage(self.room_temp_C, self.slow_cool_s,
                                       f"서냉 {self.slow_cool_raw}"))
        for s in self.cooling_stages:
            stages.append(CoolingStage(self.room_temp_C if s.is_ambient else s.temp_C,
                                       s.duration_s, s.raw))
        return stages


# ---------------------------------------------------------------------------
# 용기 / 자재 상용성
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContainerSpec:
    """용기 사양 및 자재 상용성(CT) 결과 (시트1 보라 열 + 시트6).

    Notes
    -----
    시험 순서가 CT → LT 이므로 CT 지적사항은 LT 시점에 이미 조치되었을 수 있다
    (4_관찰사항 R6). 따라서 CT 결과는 **동시점 설명변수가 아니라 사전 위험 신호**로
    다루어야 하며, 필드명에 ``ct_`` 접두어를 붙여 구분한다.
    """

    ct_test_no: str
    ct_verdict: str                   #: CT 최종 판정
    vendor: str                       #: 용기 업체
    material_raw: str                 #: 용기 재질 원문
    body_material: Material           #: 본체(용기) 재질
    body_material_source: ValueSource
    part_materials: Dict[str, Material]   #: 부품명 → 재질
    depth_mm: Optional[float]         #: 충전 깊이 (mm) — CT '용기 깊이' 첫 값
    depth_source: ValueSource
    total_length_mm: Optional[float]  #: 용기 전장 (mm) — 두 값이 기재된 경우의 두 번째 값
    depth_raw: str
    fill_method: FillMethod
    core_pin: CorePin
    core_pin_source: ValueSource
    core_pin_basis: str               #: 임심부 판정 근거 문구
    tight_fit: bool                   #: 밀착형(용기 벽에 밀착 충전) 구조 여부
    release_agent: bool               #: 이형제 도포 여부
    structure_raw: str                #: 용기·충전 방식 원문
    container_weight_g: Optional[float] = None
    cap_removal_kgf: Optional[float] = None      #: 캡 탈리 강도 (kgf)
    cap_removal_spec_ok: Optional[bool] = None   #: 사내 기준 0.8~3.0 kgf 충족 여부
    drop_test_raw: str = ""
    content_compat_raw: str = ""      #: 내내용물
    thermal_test_raw: str = ""        #: 내온도
    weight_loss_pct: Optional[float] = None
    ct_notes: str = ""                #: CT 종합의견 특이사항

    #: 사내 캡 탈리 강도 기준 (kgf)
    CAP_SPEC_MIN: float = 0.8
    CAP_SPEC_MAX: float = 3.0


# ---------------------------------------------------------------------------
# 결함 결과 (Y)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefectObservation:
    """결함 1 항목의 관측 결과 (시트1 진녹색 열).

    원문 '시험결과'란 기재값을 그대로 옮긴 것이며, 빈칸은 '이상 없음' 또는
    '해당 시험항목 없음'을 뜻한다. 두 경우가 원문에서 구분되지 않으므로
    빈칸은 :attr:`occurred` ``False`` 로 처리하되 ``raw`` 를 빈 문자열로 남긴다.
    """

    defect: DefectType
    occurred: bool
    ratio: Optional[float]   #: 발생 비율 (0~1). 원문에 수치가 없으면 None
    raw: str
    note: str = ""           #: 괄호 안 부대 조건 ('이형제 미도포 시' 등)


@dataclass(frozen=True)
class PinholeObservation(DefectObservation):
    """핀홀 관측 결과. Layer 2 물리 모델의 검증 대상이므로 위치·깊이를 추가로 갖는다.

    Attributes
    ----------
    depth_fraction:
        스틱 전체 높이 대비 핀홀이 차지하는 축방향 비율 (0~1).
        예) '깊이 1/2' → 0.5, '하부 1/3 구간' → 0.333.
    zone:
        발생 구간 (:class:`AxialZone`). 얼굴면(상단) 기준.
    location_raw:
        위치·깊이 근거 원문 조각.
    """

    depth_fraction: Optional[float] = None
    zone: AxialZone = AxialZone.UNKNOWN
    location_raw: str = ""


@dataclass(frozen=True)
class DefectOutcome:
    """1 개 LT 의 결함 결과 전체."""

    observations: Dict[DefectType, DefectObservation]
    n_defect_items: Optional[int]      #: 불량 항목 수 (시트 기재)
    n_full_rate_items: Optional[int]   #: 100% 발생 항목 수 (시트 기재)
    final_verdict: str                 #: 최종 판정 ('적합' / '부적합' / '협의 필요' …)
    cause_text: str                    #: 원인 / 배경 (원문)
    action_text: str                   #: 조치 및 후속 (원문)
    lt_notes: str = ""                 #: LT 종합의견 특이사항

    @property
    def pinhole(self) -> PinholeObservation:
        """핀홀 관측 결과 (항상 존재하도록 로더가 보장한다)."""
        obs = self.observations[DefectType.PINHOLE]
        assert isinstance(obs, PinholeObservation)
        return obs

    def occurred(self, defect: DefectType) -> bool:
        """해당 결함 발생 여부."""
        o = self.observations.get(defect)
        return bool(o and o.occurred)

    def occurred_types(self) -> List[DefectType]:
        """발생한 결함 항목 목록."""
        return [d for d, o in self.observations.items() if o.occurred]


# ---------------------------------------------------------------------------
# 기하 (파생)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StickGeometry:
    """충전물 기하. 원문에 직경이 없어 질량·밀도·깊이로부터 역산한 **파생 값**이다.

    Warnings
    --------
    :attr:`diameter_mm` 는 원문 기재값이 아니라 추정값이다. Layer 2 의 반경 방향
    열전달 계산이 직경에 직접 의존하므로, 값의 출처를 :attr:`source` 로 명시하고
    보고서에도 추정임을 반드시 표기한다.
    """

    fill_mass_g: float
    bulk_density_g_cm3: float
    fill_volume_cm3: float
    depth_mm: Optional[float]
    diameter_mm: Optional[float]
    source: ValueSource = ValueSource.DERIVED
    basis: str = ""        #: 계산 근거 문구

    @property
    def radius_m(self) -> Optional[float]:
        """반경 (m)."""
        return self.diameter_mm / 2000.0 if self.diameter_mm else None

    @property
    def height_m(self) -> Optional[float]:
        """충전 높이 (m)."""
        return self.depth_mm / 1000.0 if self.depth_mm else None


# ---------------------------------------------------------------------------
# 최상위 레코드
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialRecord:
    """LT 1 건 = 제형 × 공정 × 용기 × 결함결과.

    데이터셋은 백충전 10 건으로 구성된다(프론트 충전 3 건은 담당자 지정으로 제외).
    """

    no: int                     #: 데이터셋 일련번호 1~10
    lt_no: str                  #: L/T 번호 (원문 표기 그대로)
    stage: str                  #: 차수 ('1차' / '2차')
    customer: str
    product_name: str           #: 제품명 (LT)
    trial_date: str             #: 시행일 (원문 표기)
    formulation: Formulation
    process: ProcessConditions
    container: ContainerSpec
    defects: DefectOutcome
    geometry: StickGeometry
    declared_mass_raw: str = ""     #: 표시용량 원문
    fill_mass_raw: str = ""         #: 실충전량 원문
    quantity_raw: str = ""          #: L/T 수량
    owners: str = ""                #: 담당

    @property
    def key(self) -> str:
        """LOO 검증·보고서에서 사용하는 짧은 식별자."""
        return self.lt_no.split(" ")[0]


@dataclass
class DatasetIntegrity:
    """로딩 시 수행한 정합성 점검 결과.

    10 건이 '제대로 읽혔는지'를 사람이 확인할 수 있도록, 파싱 실패가 아니라
    **값들 사이의 모순**을 모아 보고한다.
    """

    n_records: int = 0
    issues: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def add_issue(self, lt_no: str, message: str) -> None:
        """정합성 위반을 기록한다."""
        self.issues.append(f"[{lt_no}] {message}")

    def add_note(self, lt_no: str, message: str) -> None:
        """정합성 위반은 아니지만 알아야 할 사항을 기록한다."""
        self.notes.append(f"[{lt_no}] {message}")

    @property
    def ok(self) -> bool:
        """치명적 정합성 위반이 없으면 True."""
        return not self.issues


@dataclass(frozen=True)
class Dataset:
    """로딩된 데이터셋 전체."""

    records: tuple[TrialRecord, ...]
    integrity: DatasetIntegrity
    source_path: str

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def by_lt(self, lt_no: str) -> TrialRecord:
        """L/T 번호(접두 일치)로 레코드를 찾는다."""
        for r in self.records:
            if r.lt_no == lt_no or r.key == lt_no:
                return r
        raise KeyError(f"L/T 번호를 찾을 수 없음: {lt_no}")

    def pinhole_labels(self) -> Dict[str, bool]:
        """LOO 검증용 핀홀 발생 라벨 ``{LT키: 발생여부}``."""
        return {r.key: r.defects.pinhole.occurred for r in self.records}

    def exclude(self, lt_no: str) -> "Dataset":
        """1 건을 제외한 새 데이터셋을 반환한다 (Leave-One-Out 용)."""
        kept = tuple(r for r in self.records if r.key != lt_no and r.lt_no != lt_no)
        return Dataset(kept, self.integrity, self.source_path)


def defect_counts(records: Sequence[TrialRecord]) -> Dict[DefectType, int]:
    """결함 항목별 발생 건수를 센다 (시트3 집계와 대조용)."""
    counts: Dict[DefectType, int] = {d: 0 for d in DefectType}
    for r in records:
        for d, o in r.defects.observations.items():
            if o.occurred:
                counts[d] += 1
    return counts
