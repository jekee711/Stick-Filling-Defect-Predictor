"""FastAPI 애플리케이션 — 127.0.0.1 바인딩, 완전 오프라인.

외부 네트워크 호출이 전혀 없다. Three.js 를 포함한 모든 정적 자산은
``ui/static/`` 에서 :class:`~fastapi.staticfiles.StaticFiles` 로 서빙한다.

엔드포인트
----------
=========================  ==================================================
``GET  /api/health``        헬스 체크
``GET  /api/meta``          규칙 목록·특징 문서·제외 입력·재질 물성
``GET  /api/trials``        LT 10 건 요약
``GET  /api/trials/{lt}``   LT 상세 (뷰어가 실측 사례를 불러올 때)
``POST /api/diagnose``      Layer 1 규칙 진단 + 유사 사례
``POST /api/predict``       Layer 2 물리 예측 (V_void, 축방향 분포, 근거)
``POST /api/inverse``       Layer 3 용기 형상 격자 탐색
``GET  /api/runs``          SQLite 실행 이력
``GET  /api/runs/{id}``     실행 1 건 전문
``GET  /``                  3D 뷰어 (ui/index.html)
=========================  ==================================================
"""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..data import DEFAULT_DATASET_PATH, load_dataset
from ..data.schema import Dataset, DefectType, Material
from ..inverse.search import FAST_OPTIONS, SearchAxes, grid_search
from ..physics.adapter import ADAPTER_ASSUMPTIONS
from ..physics.solidification import SolverOptions
from ..physics.void_model import VoidParams, predict_void
from ..rules.engine import RuleEngine
from ..rules.features import EXCLUDED_FEATURES, FEATURE_DOCS, THERMAL_CONDUCTIVITY_W_MK
from ..rules.ruleset import load_ruleset
from ..rules.similarity import SimilarityIndex
from .convert import (charge_from_record, charge_to_features, charge_to_spec,
                      diagnosis_to_risks, gridpoint_to_out, prediction_to_parts,
                      similar_to_out)
from .schemas import (ChargeIn, DiagnoseResponse, HealthResponse, InverseRequest,
                      InverseResponse, MetaResponse, PredictResponse, RunRecordOut,
                      TrialDetail, TrialSummary)
from .store import DEFAULT_DB_PATH, RunStore

__all__ = ["create_app", "VALIDATION_NOTE"]

_UI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "ui")

#: 4 단계 LOO 검증 결과를 API 소비자에게 전달하는 고정 문구.
#: 이진 판정을 단독 근거로 쓰지 않도록 메타와 응답에 함께 싣는다.
VALIDATION_NOTE = (
    "LOO 검증(n=10) 결과 핀홀 '발생 여부' 판별력은 우연 수준이다 "
    "(공극 부피비 AUC 0.36, p=0.79). 물리 모델이 재현하는 것은 공극의 "
    "축방향 위치(2026-0006 하부 1/3 일치)와 부피 규모이며, "
    "pinhole_predicted 는 임계값 기반 참고값이므로 단독 판정 근거로 쓰지 말 것. "
    "판별에 필요한 용기 구조 변수(충전 투입구 형상 등)가 데이터셋에 없고, "
    "임심부는 담당자 지정으로 입력에서 제외되어 있다."
)

#: API 기본 수치 설정 — 응답 지연을 2 초 이내로 유지한다.
API_OPTIONS = SolverOptions(n_radial=14, n_axial=13, sample_dt_s=5.0)


def create_app(dataset_path: str = DEFAULT_DATASET_PATH,
               db_path: str = DEFAULT_DB_PATH,
               rules_path: Optional[str] = None) -> FastAPI:
    """애플리케이션을 만든다.

    Parameters
    ----------
    dataset_path:
        엑셀 데이터셋 경로. 없으면 LT 관련 엔드포인트만 비활성화되고 나머지는 동작한다
        (사내 데이터 없이도 물리 계산은 써야 하기 때문).
    db_path:
        SQLite 경로.
    rules_path:
        규칙셋 YAML 경로.
    """
    ruleset = load_ruleset(rules_path) if rules_path else load_ruleset()
    engine = RuleEngine(ruleset)
    store = RunStore(db_path)

    dataset: Optional[Dataset] = None
    similarity: Optional[SimilarityIndex] = None
    if os.path.exists(dataset_path):
        dataset = load_dataset(dataset_path)
        similarity = SimilarityIndex(dataset)

    app = FastAPI(
        title="스틱 충진 결함 예측 및 용기 형상 설계",
        version=__version__,
        description="완전 오프라인 로컬 실행. 규칙 기반 진단 + 물리 기반 공극 예측 + 용기 역설계.",
    )

    # -- 메타 ---------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        """서비스 상태."""
        return HealthResponse(status="ok", version=__version__,
                              dataset_loaded=dataset is not None,
                              n_trials=len(dataset) if dataset else 0)

    @app.get("/api/meta", response_model=MetaResponse, tags=["meta"])
    def meta() -> MetaResponse:
        """규칙 목록·특징 문서·제외 입력·재질 물성. 프런트가 폼을 구성하는 데 쓴다."""
        return MetaResponse(
            version=__version__, ruleset_version=ruleset.version,
            defect_types=[d.value for d in DefectType.predicted()],
            rules=[{
                "id": r.id, "defect": r.defect.value, "name": r.name, "kind": r.kind.value,
                "severity": r.severity.value, "evidence_lt": list(r.evidence_lt),
                "evidence_strength": r.evidence_strength.value,
                "rationale": r.rationale, "caveat": r.caveat,
                "countermeasure": r.countermeasure,
            } for r in ruleset.rules],
            feature_docs=FEATURE_DOCS, excluded_inputs=EXCLUDED_FEATURES,
            materials={m.value: k for m, k in THERMAL_CONDUCTIVITY_W_MK.items()
                       if m is not Material.UNKNOWN},
            assumptions=ADAPTER_ASSUMPTIONS, validation_note=VALIDATION_NOTE)

    # -- 데이터셋 -----------------------------------------------------------

    def _require_dataset() -> Dataset:
        """데이터셋이 없으면 503."""
        if dataset is None:
            raise HTTPException(
                503, f"데이터셋이 없습니다. 사내 데이터는 커밋되지 않으므로 "
                     f"'{dataset_path}' 에 원본 엑셀을 두고 다시 시작하세요.")
        return dataset

    @app.get("/api/trials", response_model=List[TrialSummary], tags=["dataset"])
    def trials() -> List[TrialSummary]:
        """LT 10 건 요약."""
        ds = _require_dataset()
        return [TrialSummary(
            lt_no=r.lt_no, key=r.key, product_name=r.product_name, customer=r.customer,
            series=r.formulation.series.value, trial_date=r.trial_date,
            pinhole=r.defects.pinhole.occurred,
            defects={d.value: (o.raw if o.occurred else "·")
                     for d, o in r.defects.observations.items() if d in DefectType.predicted()},
            final_verdict=r.defects.final_verdict) for r in ds]

    @app.get("/api/trials/{lt_no}", response_model=TrialDetail, tags=["dataset"])
    def trial_detail(lt_no: str) -> TrialDetail:
        """LT 상세 — 뷰어가 실측 사례를 그대로 불러올 수 있게 입력 형태로 되돌린다."""
        ds = _require_dataset()
        try:
            r = ds.by_lt(lt_no)
        except KeyError:
            raise HTTPException(404, f"L/T 번호를 찾을 수 없습니다: {lt_no}")
        ph = r.defects.pinhole
        return TrialDetail(
            lt_no=r.lt_no, key=r.key, product_name=r.product_name, customer=r.customer,
            series=r.formulation.series.value, trial_date=r.trial_date,
            pinhole=ph.occurred,
            defects={d.value: (o.raw if o.occurred else "·")
                     for d, o in r.defects.observations.items() if d in DefectType.predicted()},
            final_verdict=r.defects.final_verdict, charge=charge_from_record(r),
            cause_text=r.defects.cause_text, action_text=r.defects.action_text,
            pinhole_zone=ph.zone.value, pinhole_depth_fraction=ph.depth_fraction,
            geometry_basis=r.geometry.basis)

    # -- Layer 1 ------------------------------------------------------------

    @app.post("/api/diagnose", response_model=DiagnoseResponse, tags=["layer1"])
    def diagnose(charge: ChargeIn, save: bool = Query(True, description="실행 이력 저장 여부")
                 ) -> DiagnoseResponse:
        """Layer 1 — 규칙 기반 결함 5 종 위험도 진단.

        모든 판정에 규칙 ID·조건 충족 근거·근거 L/T 번호·그 규칙의 한계가 함께 실린다.
        """
        feats = charge_to_features(charge)
        dx = engine.diagnose(feats, subject=charge.label)
        similar = similar_to_out(similarity.find(feats, k=3)) if similarity else []
        body = DiagnoseResponse(
            subject=charge.label, risks=diagnosis_to_risks(dx), similar_cases=similar,
            features=feats, excluded_inputs=EXCLUDED_FEATURES,
            ruleset_version=ruleset.version)
        if save:
            levels = ", ".join(f"{r.defect} {r.level}" for r in body.risks)
            body.run_id = store.save("diagnose", charge.label, levels,
                                     charge.model_dump(), body.model_dump())
        return body

    # -- Layer 2 ------------------------------------------------------------

    @app.post("/api/predict", response_model=PredictResponse, tags=["layer2"])
    def predict(charge: ChargeIn,
                threshold: float = Query(0.004, gt=0, lt=1,
                                         description="핀홀 발생 참고 판정 임계 공극 부피비"),
                save: bool = Query(True)) -> PredictResponse:
        """Layer 2 — 물리 기반 공극 부피·축방향 분포 예측.

        응답 본체는 ``void_ratio`` 와 ``axial_bins`` 다. ``pinhole_predicted`` 는
        임계값 기반 참고값이며 LOO 판별력이 우연 수준임에 주의할 것
        (:data:`VALIDATION_NOTE`).
        """
        spec = charge_to_spec(charge)
        p = predict_void(spec, solver_options=API_OPTIONS,
                         void_params=VoidParams(void_ratio_threshold=threshold))
        parts = prediction_to_parts(p)
        body = PredictResponse(
            subject=charge.label,
            fill_volume_mm3=spec.geometry.volume_m3 * 1e9,
            shrinkage=parts["shrinkage"], solidification=parts["solidification"],
            blockage_coefficient=p.blockage_coefficient,
            void_volume_mm3=p.void_volume_mm3, void_ratio=p.void_ratio,
            pinhole_predicted=p.pinhole_predicted, void_ratio_threshold=threshold,
            zone=p.zone.value, depth_mm=p.depth_mm, depth_fraction=p.depth_fraction,
            depth_sensitivity=parts["depth_sensitivity"], axial_bins=parts["axial_bins"],
            geometry_mm={"radius_mm": spec.geometry.radius_m * 1000,
                         "height_mm": spec.geometry.height_m * 1000,
                         "diameter_mm": spec.geometry.radius_m * 2000},
            assumptions=ADAPTER_ASSUMPTIONS, evidence_text=p.explain())
        if save:
            body.run_id = store.save(
                "predict", charge.label,
                f"V_void {p.void_volume_mm3:.1f} mm³ ({p.void_ratio*100:.3f}%), {p.zone.value}",
                charge.model_dump(), body.model_dump())
        return body

    # -- Layer 3 ------------------------------------------------------------

    @app.post("/api/inverse", response_model=InverseResponse, tags=["layer3"])
    def inverse(req: InverseRequest, save: bool = Query(True)) -> InverseResponse:
        """Layer 3 — 용기 파라미터 격자 탐색으로 안전 영역을 찾는다.

        임심부는 담당자 지정으로 탐색 축에서 제외한다.
        """
        base = charge_to_spec(req.charge)
        axes = SearchAxes(
            depth_mm=tuple(req.depth_mm),
            diameter_mm=tuple(req.diameter_mm) if req.diameter_mm else (30.0,),
            wall_thickness_mm=tuple(req.wall_thickness_mm),
            materials=tuple(Material(m) if m in {x.value for x in Material} else Material.PP
                            for m in req.materials),
            preserve_fill_volume=req.preserve_fill_volume)
        try:
            result = grid_search(base, axes, threshold=req.threshold, options=FAST_OPTIONS)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        body = InverseResponse(
            subject=req.charge.label, threshold=req.threshold,
            baseline=gridpoint_to_out(result.baseline) if result.baseline else None,
            points=[gridpoint_to_out(p) for p in result.points],
            safe_count=len(result.safe_points),
            best=[gridpoint_to_out(p) for p in result.best(5)],
            summary=result.summary(),
            note="격자 탐색은 성긴 수치 설정을 쓰므로 공극비 절대값이 정밀 계산보다 "
                 "약 13% 낮게 나온다. 안전/위험 판정은 절대 기준이 아니라 "
                 "같은 설정 안에서의 상대 비교로 읽을 것. " + VALIDATION_NOTE)
        if save:
            body.run_id = store.save("inverse", req.charge.label, result.summary(),
                                     req.model_dump(), {"summary": result.summary(),
                                                        "safe_count": body.safe_count})
        return body

    # -- 실행 이력 ----------------------------------------------------------

    @app.get("/api/runs", response_model=List[RunRecordOut], tags=["runs"])
    def runs(kind: Optional[str] = None, limit: int = Query(50, ge=1, le=500)
             ) -> List[RunRecordOut]:
        """최근 실행 이력."""
        return [RunRecordOut(id=r.id, kind=r.kind, subject=r.subject,
                             created_at=r.created_at, summary=r.summary)
                for r in store.list(kind, limit)]

    @app.get("/api/runs/{run_id}", tags=["runs"])
    def run_detail(run_id: int) -> dict:
        """실행 1 건의 입력·출력 전문."""
        row = store.get(run_id)
        if row is None:
            raise HTTPException(404, f"실행 이력을 찾을 수 없습니다: {run_id}")
        return row

    # -- 정적 자산 ----------------------------------------------------------

    static_dir = os.path.join(_UI_DIR, "static")
    if os.path.isdir(static_dir):
        # Three.js 를 포함한 모든 자산을 로컬에서 서빙한다 (CDN 금지).
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        """3D 뷰어."""
        path = os.path.join(_UI_DIR, "index.html")
        if not os.path.exists(path):
            raise HTTPException(404, "뷰어가 아직 설치되지 않았습니다 (6 단계).")
        return FileResponse(path)

    return app
