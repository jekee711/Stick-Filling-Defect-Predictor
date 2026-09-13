"""FastAPI 요청·응답 pydantic 스키마.

설계 원칙
---------
* **근거가 스키마의 1급 구성요소다.** 규칙 판정에는 규칙 ID·조건 충족 근거·근거 LT·한계가,
  물리 판정에는 수식·파라미터·중간값이 응답 본문에 반드시 담긴다.
  프로젝트 제약 3 "모든 판정에는 반드시 근거를 함께 출력하라" 를 타입으로 강제한 것이다.
* **이진 판정을 전면에 두지 않는다.** 4 단계 LOO 에서 핀홀 발생 여부 판별력이 우연 수준임이
  확인되었으므로, 물리 응답의 본체는 ``void_ratio`` 와 축방향 분포이고
  ``pinhole_predicted`` 는 임계값 기반 참고값임을 필드 설명에 명시한다.
* 단위는 필드명에 넣는다 (``_mm``, ``_C``, ``_s``, ``_pct``).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "WaxCutIn", "FormulationIn", "CoolingStepIn", "ProcessIn", "ContainerIn", "ChargeIn",
    "RuleHitOut", "DefectRiskOut", "SimilarCaseOut", "DiagnoseResponse",
    "ShrinkageOut", "SolidificationOut", "AxialBinOut", "PredictResponse",
    "InverseRequest", "GridPointOut", "InverseResponse",
    "TrialSummary", "TrialDetail", "MetaResponse", "RunRecordOut", "HealthResponse",
]


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------


class WaxCutIn(BaseModel):
    """녹는점별 왁스 1 성분."""

    model_config = ConfigDict(extra="forbid")
    melting_point_C: float = Field(..., ge=20, le=140, description="왁스 융점 (℃)")
    mass_pct: float = Field(..., ge=0, le=100, description="전체 처방 대비 질량 배합비 (%)")


class FormulationIn(BaseModel):
    """제형 조성."""

    model_config = ConfigDict(extra="forbid")
    series: str = Field("유화", description="계열 — '유화' 또는 '유분산'")
    wax_cuts: List[WaxCutIn] = Field(..., min_length=1, description="녹는점별 왁스 배합")
    oil_pct: float = Field(..., ge=0, le=100, description="오일 총량 (%)")
    powder_pct: float = Field(0.0, ge=0, le=100, description="파우더 총량 (%) — 비수축 고형분")
    water_pct: float = Field(0.0, ge=0, le=100, description="물 총량 (%)")
    hardness: Optional[float] = Field(None, ge=0, description="경도 (LT 실측 기준)")


class CoolingStepIn(BaseModel):
    """냉각 프로파일 1 단계."""

    model_config = ConfigDict(extra="forbid")
    env_temp_C: float = Field(..., ge=-40, le=60, description="환경 온도 (℃)")
    duration_s: float = Field(..., gt=0, le=7200, description="지속 시간 (초)")
    label: str = Field("", description="원문 표기")


class ProcessIn(BaseModel):
    """공정 조건."""

    model_config = ConfigDict(extra="forbid")
    fill_temp_C: float = Field(..., ge=40, le=120, description="충전온도 (℃)")
    cooling: List[CoolingStepIn] = Field(..., min_length=1,
                                         description="냉각 프로파일. '실온' 단계는 실내온도로 치환해 보낼 것")
    axial_superheat_K: float = Field(5.0, ge=0, le=30,
                                     description="충전구 쪽 용탕 과열도 (K). 노즐을 마지막에 통과한 용탕이 안고 있는 과열")


class ContainerIn(BaseModel):
    """용기 사양.

    임심부는 담당자 지정으로 입력에서 제외한다 — 필드 자체를 두지 않는다.
    """

    model_config = ConfigDict(extra="forbid")
    depth_mm: float = Field(..., gt=0, le=200, description="충전 깊이 (mm)")
    diameter_mm: float = Field(..., gt=0, le=120, description="충전물 등가 직경 (mm)")
    material: str = Field("PP", description="본체 재질 — PP / ABS / POM / POK / TPE")
    wall_thickness_mm: float = Field(1.2, gt=0, le=10, description="벽 두께 (mm)")
    external_h_W_m2K: float = Field(25.0, gt=0, le=500,
                                    description="냉각 챔버 외부 열전달계수 (W·m⁻²·K⁻¹)")
    fill_end_h_factor: float = Field(0.25, ge=0, le=3,
                                     description="충전구 단부 열전달 배율 (측벽 대비)")
    structure_note: str = Field("", description="용기·충전 방식 원문 (규칙의 문자열 조건에 쓰임)")
    release_agent: bool = Field(False, description="이형제 도포 여부")
    tight_fit: bool = Field(False, description="밀착형 구조 여부")


class ChargeIn(BaseModel):
    """1 회 충전분 — 진단·예측 요청의 공통 입력."""

    model_config = ConfigDict(extra="forbid")
    label: str = Field("사용자 입력", description="식별용 이름")
    formulation: FormulationIn
    process: ProcessIn
    container: ContainerIn
    fill_mass_g: Optional[float] = Field(None, gt=0,
                                         description="실충전량 (g). 없으면 기하로부터 역산")
    ct_warnings: Dict[str, bool] = Field(
        default_factory=dict,
        description="CT 사전 경고 — ct_warn_pinhole / ct_warn_face_tear / "
                    "ct_warn_side_scuff / ct_warn_bubble / ct_warn_burr")


# ---------------------------------------------------------------------------
# Layer 1 응답
# ---------------------------------------------------------------------------


class RuleHitOut(BaseModel):
    """발동한 규칙 1 건과 그 근거 일체."""

    rule_id: str = Field(..., description="규칙 ID (예: PH-02)")
    name: str
    kind: str = Field(..., description="risk / mitigation / info")
    severity: Optional[str] = Field(None, description="risk 규칙의 위험 수준")
    steps: Optional[int] = Field(None, description="mitigation 규칙이 낮추는 단계 수")
    trace: List[str] = Field(..., description="조건 충족 근거 — 값 수준 비교식")
    rationale: str = Field(..., description="물리적·공정적 메커니즘 설명")
    evidence_lt: List[str] = Field(..., description="근거 L/T 번호 (비어 있을 수 없음)")
    evidence_source: str = Field("", description="근거 출처 (시트·열 위치)")
    evidence_strength: str = Field("moderate", description="strong / moderate / weak")
    caveat: str = Field("", description="이 규칙의 반례와 통계적 한계")
    countermeasure: str = Field("", description="권고 조치")


class DefectRiskOut(BaseModel):
    """결함 1 종의 위험도 판정."""

    defect: str
    level: str = Field(..., description="High / Mid / Low")
    base_level: str = Field(..., description="완화 적용 전 수준")
    reason: str
    applied_rules: List[str]
    evidence_lt: List[str]
    escalated: bool = False
    hits: List[RuleHitOut] = Field(default_factory=list)
    mitigations: List[RuleHitOut] = Field(default_factory=list)
    notes: List[RuleHitOut] = Field(default_factory=list, description="위험도에 영향 없는 참고 소견")


class SimilarCaseOut(BaseModel):
    """유사 LT 사례."""

    lt_no: str
    product_name: str
    distance: float = Field(..., description="가중 정규화 거리 (0 이 동일)")
    pinhole: bool
    defects: Dict[str, str] = Field(..., description="결함명 → 원문 기재값 ('·' = 미발생)")
    top_axes: List[str] = Field(..., description="거리 기여가 큰 축")


class DiagnoseResponse(BaseModel):
    """Layer 1 진단 응답."""

    subject: str
    risks: List[DefectRiskOut]
    similar_cases: List[SimilarCaseOut]
    features: Dict[str, object] = Field(..., description="규칙이 참조한 특징 매핑 전체")
    excluded_inputs: Dict[str, str] = Field(
        ..., description="의도적으로 제외한 입력과 그 사유 (임심부 등)")
    ruleset_version: int
    run_id: Optional[int] = Field(None, description="SQLite 에 저장된 실행 ID")


# ---------------------------------------------------------------------------
# Layer 2 응답
# ---------------------------------------------------------------------------


class ShrinkageOut(BaseModel):
    """유효 수축률 β_eff 와 그 분해."""

    beta_eff: float = Field(..., description="유효 수축률 (부피분율)")
    beta_crystallization: float = Field(..., description="왁스 결정화 수축 기여분")
    beta_oil_thermal: float = Field(..., description="포획 오일 열수축 기여분")
    volume_fractions: Dict[str, float] = Field(..., description="성분군 부피분율")
    formula: str = Field(..., description="수식과 대입값 전문")


class SolidificationOut(BaseModel):
    """고화 해석 결과."""

    t_surface_s: Optional[float] = Field(None, description="표면 고화 시각 t_s (반경 1D)")
    t_center_s: Optional[float] = Field(None, description="중심 완전 고화 시각 t_c")
    delta_t_s: Optional[float] = Field(None, description="고화 시차 t_c − t_s")
    feed_cutoff_s: Optional[float] = Field(
        None, description="보충 경로 차단 시각 — 충전구 쪽 끝면이 굳는 순간")
    initial_solid_fraction: float = Field(..., description="충전 시점 왁스 고상분율")
    density_kg_m3: float
    front_times_s: List[float] = Field(default_factory=list, description="고화 전선 기록 시각")
    front_radius_mm: List[Optional[float]] = Field(
        default_factory=list, description="고화 전선 반경 (미형성 구간은 null)")
    notes: List[str] = Field(default_factory=list)


class AxialBinOut(BaseModel):
    """축방향 슬라이스 1 개의 공극."""

    z_from: float = Field(..., description="슬라이스 시작 z/H (0=얼굴면/상부)")
    z_to: float = Field(..., description="슬라이스 끝 z/H (1=충전구/하부)")
    void_mm3: float
    void_fraction_of_slice: float = Field(..., description="슬라이스 부피 대비 국소 공극률")


class PredictResponse(BaseModel):
    """Layer 2 물리 예측 응답.

    응답의 **본체는 ``void_ratio`` 와 ``axial_bins``** 다. ``pinhole_predicted`` 는
    임계값 기반 참고값이며, LOO 검증에서 발생 여부 판별력이 우연 수준(AUC 0.36)임이
    확인되었으므로 단독 판정 근거로 쓰지 말 것.
    """

    subject: str
    fill_volume_mm3: float
    shrinkage: ShrinkageOut
    solidification: SolidificationOut
    blockage_coefficient: float = Field(..., description="보충 차단 계수 f (역산값)")
    void_volume_mm3: float
    void_ratio: float = Field(..., description="V_void / V_fill")
    pinhole_predicted: bool = Field(
        ..., description="임계값 기반 참고 판정 — LOO 판별력 우연 수준, 단독 사용 금지")
    void_ratio_threshold: float
    zone: str = Field(..., description="발생 구간 — 상부/중부/하부/전체")
    depth_mm: Optional[float] = Field(None, description="충전구 끝 기준 핀홀 침투 깊이")
    depth_fraction: Optional[float] = Field(None, description="스틱 높이 대비 비율")
    depth_sensitivity: Dict[str, float] = Field(
        default_factory=dict, description="포획 비율별 침투 깊이 (임계 선택 민감도)")
    axial_bins: List[AxialBinOut]
    geometry_mm: Dict[str, float] = Field(..., description="반경·높이 등 기하")
    assumptions: Dict[str, str] = Field(..., description="원문에 없어 대입한 값과 근거")
    evidence_text: str = Field(..., description="수식·파라미터·중간값 전문")
    run_id: Optional[int] = None


# ---------------------------------------------------------------------------
# Layer 3 응답
# ---------------------------------------------------------------------------


class InverseRequest(BaseModel):
    """용기 형상 역설계 요청."""

    model_config = ConfigDict(extra="forbid")
    charge: ChargeIn
    depth_mm: List[float] = Field(default=[22.0, 26.0, 30.0, 34.0, 38.0],
                                  min_length=1, max_length=12, description="충전 깊이 후보")
    wall_thickness_mm: List[float] = Field(default=[0.8, 1.2, 1.6],
                                           min_length=1, max_length=6, description="벽 두께 후보")
    materials: List[str] = Field(default=["PP", "ABS", "POM"], min_length=1, max_length=5)
    diameter_mm: List[float] = Field(default_factory=list, max_length=12,
                                     description="내경 후보. preserve_fill_volume 이 true 면 무시")
    preserve_fill_volume: bool = Field(
        True, description="충전 부피를 기준과 동일하게 유지하고 직경을 역산할지")
    threshold: float = Field(0.006, gt=0, lt=1,
                             description="안전 판정 공극 부피비 — 절대 기준이 아니라 상대 비교 기준")


class GridPointOut(BaseModel):
    """격자점 1 개."""

    depth_mm: float
    diameter_mm: float
    wall_thickness_mm: float
    material: str
    aspect_ratio: float
    fill_volume_cm3: float
    void_ratio: float
    void_volume_mm3: float
    depth_fraction: Optional[float] = None
    zone: str
    safe: bool
    label: str = Field(..., description="'안전' / '위험' — 색만으로 구분되지 않게 하는 텍스트 라벨")


class InverseResponse(BaseModel):
    """역설계 응답."""

    subject: str
    threshold: float
    baseline: Optional[GridPointOut] = None
    points: List[GridPointOut]
    safe_count: int
    best: List[GridPointOut]
    summary: str
    note: str = Field(..., description="해석 시 주의 사항")
    run_id: Optional[int] = None


# ---------------------------------------------------------------------------
# 데이터셋 · 메타 · 저장
# ---------------------------------------------------------------------------


class TrialSummary(BaseModel):
    """LT 요약."""

    lt_no: str
    key: str
    product_name: str
    customer: str
    series: str
    trial_date: str
    pinhole: bool
    defects: Dict[str, str]
    final_verdict: str


class TrialDetail(TrialSummary):
    """LT 상세 — 3D 뷰어가 실측 사례를 불러올 때 쓴다."""

    charge: ChargeIn
    cause_text: str
    action_text: str
    pinhole_zone: str
    pinhole_depth_fraction: Optional[float] = None
    geometry_basis: str = Field(..., description="직경 추정 근거 (원문 미기재)")


class MetaResponse(BaseModel):
    """메타 정보 — 프런트가 폼과 라벨을 구성하는 데 쓴다."""

    version: str
    ruleset_version: int
    defect_types: List[str]
    rules: List[Dict[str, object]]
    feature_docs: Dict[str, str]
    excluded_inputs: Dict[str, str]
    materials: Dict[str, float] = Field(..., description="재질 → 열전도율 (W·m⁻¹·K⁻¹)")
    assumptions: Dict[str, str]
    validation_note: str


class RunRecordOut(BaseModel):
    """SQLite 에 저장된 실행 이력."""

    id: int
    kind: str = Field(..., description="diagnose / predict / inverse")
    subject: str
    created_at: str
    summary: str


class HealthResponse(BaseModel):
    """헬스 체크."""

    status: str
    version: str
    dataset_loaded: bool
    n_trials: int
    offline: bool = Field(True, description="외부 네트워크 호출 없음")
