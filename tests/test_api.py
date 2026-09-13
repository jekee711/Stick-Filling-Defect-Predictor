"""API 계층 테스트.

검사 대상은 (1) pydantic 스키마의 계약, (2) **근거가 응답에 반드시 실리는가**,
(3) 오프라인 원칙, (4) SQLite 저장이다.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from stick_defect_predictor.api import create_app
from stick_defect_predictor.api.store import RunStore

SAMPLE = {
    "label": "테스트 제형",
    "formulation": {"series": "유화",
                    "wax_cuts": [{"melting_point_C": 84, "mass_pct": 7.1},
                                 {"melting_point_C": 88, "mass_pct": 3.5},
                                 {"melting_point_C": 86, "mass_pct": 2.0}],
                    "oil_pct": 50, "powder_pct": 3, "water_pct": 28, "hardness": 160},
    "process": {"fill_temp_C": 85,
                "cooling": [{"env_temp_C": 21.4, "duration_s": 270, "label": "서냉"},
                            {"env_temp_C": -5, "duration_s": 360, "label": "냉각"}],
                "axial_superheat_K": 5.0},
    "container": {"depth_mm": 25.1, "diameter_mm": 29.6, "material": "PP",
                  "wall_thickness_mm": 1.2, "structure_note": "백충전 / 하강 충전"},
    "fill_mass_g": 16.15,
    "ct_warnings": {"ct_warn_face_tear": True},
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """데이터셋이 있으면 함께 올린 앱 (없으면 물리·규칙만)."""
    from stick_defect_predictor.data import DEFAULT_DATASET_PATH
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db = tmp_path_factory.mktemp("api") / "runs.sqlite"
    return TestClient(create_app(dataset_path=os.path.join(root, DEFAULT_DATASET_PATH),
                                 db_path=str(db)))


class TestMeta:
    def test_health(self, client):
        b = client.get("/api/health").json()
        assert b["status"] == "ok" and b["offline"] is True

    def test_meta_lists_rules_with_evidence(self, client):
        b = client.get("/api/meta").json()
        assert b["rules"] and all(r["evidence_lt"] for r in b["rules"])

    def test_meta_declares_core_pin_exclusion(self, client):
        """임심부 제외가 API 소비자에게 드러나야 한다."""
        assert "core_pin" in client.get("/api/meta").json()["excluded_inputs"]

    def test_meta_carries_validation_caveat(self, client):
        note = client.get("/api/meta").json()["validation_note"]
        assert "AUC" in note and "단독 판정 근거로 쓰지 말" in note

    def test_material_conductivities(self, client):
        m = client.get("/api/meta").json()["materials"]
        assert m["PP"] == pytest.approx(0.22)
        assert m["ABS"] == pytest.approx(0.17)
        assert m["POM"] == pytest.approx(0.31)


class TestValidation:
    def test_rejects_unknown_field(self, client):
        bad = dict(SAMPLE, unexpected="x")
        assert client.post("/api/predict", json=bad).status_code == 422

    def test_rejects_out_of_range_fill_temperature(self, client):
        bad = {**SAMPLE, "process": {**SAMPLE["process"], "fill_temp_C": 500}}
        assert client.post("/api/predict", json=bad).status_code == 422

    def test_rejects_empty_wax_cuts(self, client):
        bad = {**SAMPLE, "formulation": {**SAMPLE["formulation"], "wax_cuts": []}}
        assert client.post("/api/predict", json=bad).status_code == 422

    def test_container_has_no_core_pin_field(self, client):
        """임심부는 스키마에 필드 자체가 없어야 한다 (담당자 지정)."""
        bad = {**SAMPLE, "container": {**SAMPLE["container"], "core_pin": "없음"}}
        assert client.post("/api/predict", json=bad).status_code == 422


class TestDiagnose:
    @pytest.fixture(scope="class")
    @staticmethod
    def body(client):
        r = client.post("/api/diagnose", json=SAMPLE)
        assert r.status_code == 200
        return r.json()

    def test_covers_five_defects(self, body):
        assert len(body["risks"]) == 5

    def test_every_fired_rule_carries_evidence(self, body):
        """프로젝트 제약 3 — 판정에는 반드시 근거가 따라붙는다."""
        for risk in body["risks"]:
            for hit in risk["hits"] + risk["mitigations"] + risk["notes"]:
                assert hit["evidence_lt"], hit["rule_id"]
                assert hit["trace"], hit["rule_id"]
                assert hit["rationale"]

    def test_ct_warning_drives_face_tear(self, body):
        face = next(r for r in body["risks"] if r["defect"].startswith("얼굴면"))
        assert "FT-01" in face["applied_rules"] and face["level"] == "High"

    def test_similar_cases_report_actual_outcomes(self, body):
        assert body["similar_cases"]
        assert set(body["similar_cases"][0]["defects"]) and body["similar_cases"][0]["top_axes"]

    def test_features_exclude_core_pin(self, body):
        assert not any("core" in k for k in body["features"])


class TestPredict:
    @pytest.fixture(scope="class")
    @staticmethod
    def body(client):
        r = client.post("/api/predict", json=SAMPLE)
        assert r.status_code == 200
        return r.json()

    def test_reproduces_lower_zone(self, body):
        assert body["zone"] == "하부"

    def test_axial_bins_span_full_height(self, body):
        bins = body["axial_bins"]
        assert bins[0]["z_from"] == pytest.approx(0.0)
        assert bins[-1]["z_to"] == pytest.approx(1.0)

    def test_axial_bins_sum_to_total(self, body):
        total = sum(b["void_mm3"] for b in body["axial_bins"])
        assert total == pytest.approx(body["void_volume_mm3"], rel=1e-6)

    def test_shrinkage_decomposition_is_shown(self, body):
        s = body["shrinkage"]
        assert s["beta_eff"] == pytest.approx(s["beta_crystallization"] + s["beta_oil_thermal"])
        assert "β_eff" in s["formula"]

    def test_evidence_text_carries_formula_and_parameters(self, body):
        for token in ("β_eff", "V_void", "t_cut", "V_fill"):
            assert token in body["evidence_text"]

    def test_assumptions_are_disclosed(self, body):
        assert "벽 두께" in body["assumptions"] and "임심부" in body["assumptions"]

    def test_solidification_front_is_returned_for_animation(self, body):
        s = body["solidification"]
        assert len(s["front_times_s"]) == len(s["front_radius_mm"]) > 5

    def test_depth_sensitivity_is_exposed(self, body):
        """침투 깊이가 포획 비율 선택에 얼마나 민감한지 드러내야 한다."""
        assert set(body["depth_sensitivity"]) >= {"50%", "90%", "99%"}


class TestTrials:
    def test_list(self, client):
        b = client.get("/api/trials").json()
        assert len(b) == 10 and sum(t["pinhole"] for t in b) == 5

    def test_detail_round_trips_into_predict(self, client):
        """뷰어가 실측 사례를 그대로 예측에 넣을 수 있어야 한다."""
        t = client.get("/api/trials/2026-0006").json()
        assert t["pinhole_zone"] == "하부"
        assert t["pinhole_depth_fraction"] == pytest.approx(1 / 3, abs=1e-3)
        r = client.post("/api/predict", json=t["charge"])
        assert r.status_code == 200 and r.json()["zone"] == "하부"

    def test_unknown_lt_gives_404(self, client):
        assert client.get("/api/trials/없는번호").status_code == 404


class TestInverse:
    def test_grid_search(self, client):
        req = {"charge": SAMPLE, "depth_mm": [22, 30, 38],
               "wall_thickness_mm": [1.2], "materials": ["PP"], "threshold": 0.006}
        b = client.post("/api/inverse", json=req).json()
        assert len(b["points"]) == 3
        assert all(p["label"] in ("안전", "위험") for p in b["points"]), "색 외 라벨 필수"
        assert b["baseline"] is not None and b["best"]

    def test_fill_volume_preserved_across_grid(self, client):
        req = {"charge": SAMPLE, "depth_mm": [22, 30, 38],
               "wall_thickness_mm": [1.2], "materials": ["PP"]}
        pts = client.post("/api/inverse", json=req).json()["points"]
        vols = [p["fill_volume_cm3"] for p in pts]
        assert max(vols) - min(vols) < 1e-6, "충전 부피가 유지되어야 같은 제품 비교가 된다"

    def test_rejects_oversized_grid(self, client):
        req = {"charge": SAMPLE, "depth_mm": list(range(20, 32)),
               "wall_thickness_mm": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
               "materials": ["PP", "ABS", "POM", "POK", "TPE"]}
        assert client.post("/api/inverse", json=req).status_code in (422,)


class TestStore:
    def test_runs_are_persisted(self, client):
        client.post("/api/predict", json=SAMPLE)
        runs = client.get("/api/runs?kind=predict").json()
        assert runs and runs[0]["kind"] == "predict"
        detail = client.get(f"/api/runs/{runs[0]['id']}").json()
        assert detail["request"]["label"] == SAMPLE["label"]
        assert "void_ratio" in detail["response"]

    def test_save_can_be_disabled(self, client):
        before = len(client.get("/api/runs").json())
        client.post("/api/diagnose?save=false", json=SAMPLE)
        assert len(client.get("/api/runs").json()) == before

    def test_store_roundtrip(self, tmp_path):
        st = RunStore(str(tmp_path / "s.sqlite"))
        rid = st.save("predict", "s", "요약", {"a": 1}, {"b": 2})
        assert st.get(rid)["request"] == {"a": 1}
        assert len(st.list()) == 1
        st.clear()
        assert st.list() == []


class TestOffline:
    def test_no_network_client_imported_by_api(self):
        """런타임에 외부로 나가는 클라이언트를 쓰지 않는다."""
        import stick_defect_predictor.api.app as mod
        src = open(mod.__file__, encoding="utf-8").read()
        for banned in ("requests.", "urllib.request", "httpx.get", "aiohttp"):
            assert banned not in src

    def test_vendored_three_is_served_locally(self, client):
        """Three.js 는 CDN 이 아니라 vendor 에서 서빙된다."""
        r = client.get("/static/vendor/three.module.js")
        assert r.status_code == 200 and "REVISION" in r.text[:400]
