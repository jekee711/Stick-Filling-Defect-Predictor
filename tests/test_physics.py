"""Layer 2 물리 모델 테스트.

물리 모델은 규칙과 달리 '데이터에 맞춰 고칠' 대상이 아니라 보존법칙과 극한 거동으로
검증할 대상이다. 따라서 여기서는

* 보존·단조성·극한 거동 (수치해가 물리를 위반하지 않는가)
* 계층 분리 계약 (physics 가 FastAPI·pandas 없이 도는가)
* 프로젝트 사양이 지정한 2026-0006 재현

을 고정한다. 해석 비용이 크므로 테스트는 성긴 격자를 쓴다.
"""

from __future__ import annotations

import numpy as np
import pytest

from stick_defect_predictor.data.schema import AxialZone
from stick_defect_predictor.physics import (
    ChargeSpec, ContainerWall, CoolingSchedule, CoolingStep, Geometry,
    MeltComposition, SolverOptions, ThermalProperties, VoidParams, WaxCut,
    bulk_density, effective_shrinkage, predict_void, solid_fraction,
    solve_axisymmetric, solve_radial, spec_from_record, volume_fractions,
)
from stick_defect_predictor.physics.shrinkage import ShrinkageParams, wax_cut_shrinkage
from stick_defect_predictor.physics.void_model import (SaturatingBlockage,
                                                       TrappedShrinkageBlockage)

COARSE = SolverOptions(n_radial=10, n_axial=9, sample_dt_s=8.0)

#: 2026-0006 (싸이닉 엔조이 아쿠아 에어핏) — 검증 기준 건
CASE_2026_0006 = MeltComposition(
    wax_cuts=(WaxCut(84, 7.1), WaxCut(88, 3.5), WaxCut(86, 2.0)),
    oil_pct=50.0, powder_pct=3.0, water_pct=28.0,
)


def _spec(comp=CASE_2026_0006, d=29.6, h=25.1, k=0.22, fill=85.0, **kw) -> ChargeSpec:
    """테스트용 ChargeSpec."""
    return ChargeSpec(
        composition=comp, geometry=Geometry.from_mm(d, h),
        wall=ContainerWall(conductivity_W_mK=k, thickness_m=1.2e-3),
        cooling=CoolingSchedule((CoolingStep(21.4, 270.0), CoolingStep(-5.0, 360.0))),
        fill_temp_C=fill, label="test", **kw)


# ---------------------------------------------------------------------------
# 계층 분리
# ---------------------------------------------------------------------------


class TestLayerIsolation:
    """physics 패키지는 FastAPI 없이 단독 임포트로 논문 계산에 쓸 수 있어야 한다."""

    def test_no_fastapi_or_pandas_import(self):
        import importlib
        import sys

        for mod in list(sys.modules):
            if mod.startswith("stick_defect_predictor.physics"):
                del sys.modules[mod]
        blocked = {"fastapi", "pandas", "uvicorn", "openpyxl"}
        before = blocked & set(sys.modules)
        importlib.import_module("stick_defect_predictor.physics.void_model")
        importlib.import_module("stick_defect_predictor.physics.solidification")
        assert (blocked & set(sys.modules)) == before

    def test_works_from_plain_numbers(self):
        """엑셀·데이터 계층 없이 숫자만으로 계산이 끝나야 한다."""
        p = predict_void(_spec(), solver_options=COARSE)
        assert p.void_volume_m3 > 0


# ---------------------------------------------------------------------------
# 고상분율 / 물성
# ---------------------------------------------------------------------------


class TestSolidFraction:
    CUTS = CASE_2026_0006.wax_cut_weights()

    def test_fully_liquid_above_highest_melting_point(self):
        assert solid_fraction(95.0, self.CUTS) == pytest.approx(0.0)

    def test_fully_solid_below_lowest_minus_mushy(self):
        assert solid_fraction(75.0, self.CUTS) == pytest.approx(1.0)

    def test_monotonic_decreasing_in_temperature(self):
        T = np.linspace(70, 95, 200)
        phi = solid_fraction(T, self.CUTS)
        assert np.all(np.diff(phi) <= 1e-12)

    def test_partially_solid_at_fill_temperature(self):
        """충전 85℃ 에 88℃ 왁스가 있으면 충전 시점에 이미 일부가 고체다."""
        phi = solid_fraction(85.0, self.CUTS)
        assert 0.30 < phi < 0.36

    def test_weights_sum_to_one(self):
        assert sum(w for _, w in self.CUTS) == pytest.approx(1.0)


class TestDensity:
    def test_volume_fractions_sum_to_one(self):
        vf = volume_fractions(CASE_2026_0006)
        assert sum(vf.values()) == pytest.approx(1.0, abs=1e-9)

    def test_density_between_component_extremes(self):
        rho = bulk_density(CASE_2026_0006)
        assert 870.0 <= rho <= 2200.0


# ---------------------------------------------------------------------------
# 수축률
# ---------------------------------------------------------------------------


class TestShrinkage:
    def test_within_literature_range(self):
        """융점별 왁스 수축률은 문헌 범위 10~15 vol% 를 벗어나지 않는다."""
        p = ShrinkageParams()
        for mp in (40, 61, 75, 84, 88, 92, 120):
            assert p.beta_low <= wax_cut_shrinkage(mp, p) <= p.beta_high

    def test_higher_melting_point_shrinks_more(self):
        p = ShrinkageParams()
        assert wax_cut_shrinkage(92, p) > wax_cut_shrinkage(75, p)

    def test_only_wax_contributes_to_crystallization_shrinkage(self):
        """파우더·물은 비수축 상 — 결정화 수축 항에 자기 몫이 없어야 한다."""
        r = effective_shrinkage(CASE_2026_0006)
        assert r.volume_fractions["powder"] > 0 and r.volume_fractions["water"] > 0
        # per_cut 에는 왁스 성분만 들어 있고, 그 합이 결정화 수축의 전부다
        assert r.beta_crystallization == pytest.approx(sum(phi * b for _, phi, b in r.per_cut))
        assert len(r.per_cut) == len(CASE_2026_0006.wax_cuts)

    def test_replacing_wax_with_powder_reduces_shrinkage(self):
        """왁스를 비수축 파우더로 치환하면 수축이 줄어야 한다."""
        wax_rich = effective_shrinkage(MeltComposition((WaxCut(84, 20.0),), 50, 5, 0))
        powder_rich = effective_shrinkage(MeltComposition((WaxCut(84, 5.0),), 50, 20, 0))
        assert powder_rich.beta_crystallization < wax_rich.beta_crystallization

    def test_more_wax_means_more_shrinkage(self):
        low = effective_shrinkage(MeltComposition((WaxCut(84, 12.0),), 50, 10, 0))
        high = effective_shrinkage(MeltComposition((WaxCut(84, 24.0),), 50, 10, 0))
        assert high.beta_crystallization > low.beta_crystallization

    def test_explanation_carries_formula_and_values(self):
        r = effective_shrinkage(CASE_2026_0006)
        text = r.explain()
        assert "β_eff" in text and "φ_vol" in text and "비수축" in text

    def test_decomposition_adds_up(self):
        r = effective_shrinkage(CASE_2026_0006)
        assert r.beta_eff == pytest.approx(r.beta_crystallization + r.beta_oil_thermal)


# ---------------------------------------------------------------------------
# 고화 해석
# ---------------------------------------------------------------------------


class TestSolidification:
    def test_temperature_never_below_environment(self):
        """에너지 보존 — 충전물이 냉매보다 차가워질 수 없다."""
        r = solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1),
                         ContainerWall(), CoolingSchedule((CoolingStep(-5.0, 400.0),)),
                         85.0, options=COARSE)
        assert r.temperature_C.min() >= -5.0 - 1.0   # 수치 오차 여유

    def test_temperature_never_above_fill(self):
        r = solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1),
                         ContainerWall(), CoolingSchedule((CoolingStep(20.0, 300.0),)),
                         85.0, options=COARSE)
        assert r.temperature_C.max() <= 85.0 + 0.5

    def test_surface_solidifies_before_centre(self):
        r = solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1), ContainerWall(),
                         CoolingSchedule((CoolingStep(-5.0, 600.0),)), 85.0, options=COARSE)
        assert r.t_surface_s is not None and r.t_center_s is not None
        assert r.t_surface_s < r.t_center_s

    def test_front_advances_inward_monotonically(self):
        r = solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1), ContainerWall(),
                         CoolingSchedule((CoolingStep(-5.0, 600.0),)), 85.0, options=COARSE)
        front = r.front_radius_m[np.isfinite(r.front_radius_m)]
        assert np.all(np.diff(front) <= 1e-9)

    def test_colder_chiller_solidifies_faster(self):
        def tc(env):
            return solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1), ContainerWall(),
                                CoolingSchedule((CoolingStep(env, 900.0),)), 85.0,
                                options=SolverOptions(n_radial=10, sample_dt_s=8.0)).t_center_s
        assert tc(-16.0) < tc(4.0)

    def test_thicker_wall_solidifies_slower(self):
        def tc(th):
            return solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1),
                                ContainerWall(thickness_m=th),
                                CoolingSchedule((CoolingStep(-5.0, 900.0),)), 85.0,
                                options=SolverOptions(n_radial=10, sample_dt_s=8.0)).t_center_s
        assert tc(3.0e-3) > tc(0.5e-3)

    def test_larger_radius_solidifies_slower(self):
        def tc(d):
            return solve_radial(CASE_2026_0006, Geometry.from_mm(d, 25.1), ContainerWall(),
                                CoolingSchedule((CoolingStep(-5.0, 1200.0),)), 85.0,
                                options=SolverOptions(n_radial=10, sample_dt_s=8.0)).t_center_s
        assert tc(36.0) > tc(22.0)

    def test_pom_wall_faster_than_abs(self):
        """열전도율 POM 0.31 > ABS 0.17 이므로 POM 용기가 더 빨리 굳는다."""
        def tc(k):
            return solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1),
                                ContainerWall(conductivity_W_mK=k),
                                CoolingSchedule((CoolingStep(-5.0, 900.0),)), 85.0,
                                options=SolverOptions(n_radial=10, sample_dt_s=8.0)).t_center_s
        assert tc(0.31) < tc(0.17)


@pytest.fixture(scope="module")
def profile():
    """검증 건의 축대칭 해 (모듈 내 재사용)."""
    return solve_axisymmetric(_spec(), options=COARSE)


@pytest.fixture(scope="module")
def pred():
    """검증 건의 공극 예측 (성긴 격자)."""
    return predict_void(_spec(), solver_options=COARSE)


@pytest.fixture(scope="module")
def pred_fine(dataset):
    """검증 건의 공극 예측 (보고서와 같은 격자)."""
    rec = dataset.by_lt("2026-0006")
    return predict_void(spec_from_record(rec),
                        solver_options=SolverOptions(n_radial=16, n_axial=15, sample_dt_s=4.0))


class TestAxisymmetric:
    def test_solid_fraction_bounded(self, profile):
        assert profile.solid_fraction.min() >= -1e-9
        assert profile.solid_fraction.max() <= 1.0 + 1e-9

    def test_global_solidification_is_monotonic(self, profile):
        g = profile.global_solid_fraction()
        assert np.all(np.diff(g) >= -1e-6)

    def test_face_end_solidifies_before_fill_end(self):
        """백충전의 축방향 비대칭 — 얼굴면(z=0)이 충전구(z=H)보다 먼저 굳는다."""
        p = solve_axisymmetric(_spec(), options=COARSE)
        tc = p.t_center_s
        assert np.nanargmax(tc) > 0, "고화 완료가 가장 늦은 곳이 얼굴면이면 안 된다"
        assert tc[0] < tc[-1]

    def test_feeding_cutoff_is_after_start(self, profile):
        cut = profile.feeding_cutoff_time_s(0.8)
        assert cut is not None and cut > 0


# ---------------------------------------------------------------------------
# 공극 모델
# ---------------------------------------------------------------------------


class TestBlockageModels:
    def test_saturating_is_monotonic_in_delta_t(self):
        m = SaturatingBlockage(tau_s=300.0)

        class Fake:
            def __init__(self, dt):
                self.delta_t_s, self.t_surface_s, self.t_center_s = dt, 1.0, 1.0 + dt
        assert m.coefficient(Fake(600)) > m.coefficient(Fake(100))

    def test_saturating_matches_spec_formula(self):
        m = SaturatingBlockage(tau_s=300.0)

        class Fake:
            delta_t_s, t_surface_s, t_center_s = 300.0, 1.0, 301.0
        assert m.coefficient(Fake()) == pytest.approx(0.5)

    def test_coefficients_are_bounded(self):
        r = solve_radial(CASE_2026_0006, Geometry.from_mm(29.6, 25.1), ContainerWall(),
                         CoolingSchedule((CoolingStep(-5.0, 600.0),)), 85.0, options=COARSE)
        for m in (SaturatingBlockage(), TrappedShrinkageBlockage()):
            assert 0.0 <= m.coefficient(r) <= 1.0


class TestVoidPrediction:
    def test_void_cannot_exceed_total_shrinkage(self, pred):
        """공극은 총 수축량을 넘을 수 없다."""
        assert pred.void_volume_m3 <= pred.spec.geometry.volume_m3 * pred.shrinkage.beta_eff + 1e-12

    def test_void_is_non_negative(self, pred):
        assert pred.void_volume_m3 >= 0
        assert np.all(pred.axial_void_m3 >= -1e-15)

    def test_axial_sum_matches_total(self, pred):
        assert pred.axial_void_m3.sum() == pytest.approx(pred.void_volume_m3)

    def test_void_sits_in_lower_zone(self, pred):
        """백충전 구조상 공극은 충전구 쪽 = 완제품 하부에 모인다."""
        assert pred.zone is AxialZone.LOWER

    def test_void_mass_is_biased_to_fill_end(self, pred):
        half = len(pred.axial_void_m3) // 2
        assert pred.axial_void_m3[half:].sum() > pred.axial_void_m3[:half].sum()

    def test_more_wax_gives_more_void(self):
        lo = predict_void(_spec(MeltComposition((WaxCut(84, 12.0),), 50, 10, 20)),
                          solver_options=COARSE)
        hi = predict_void(_spec(MeltComposition((WaxCut(84, 24.0),), 50, 10, 20)),
                          solver_options=COARSE)
        assert hi.void_ratio > lo.void_ratio

    def test_radial_only_path_skips_axial(self):
        p = predict_void(_spec(), solver_options=COARSE, with_axial=False)
        assert p.axial is None and p.source == "반경 1D"
        assert p.void_volume_m3 > 0

    def test_explanation_shows_formula_and_parameters(self, pred):
        text = pred.explain()
        for token in ("β_eff", "V_void", "t_cut", "V_fill"):
            assert token in text


# ---------------------------------------------------------------------------
# 프로젝트 사양 지정 검증: 2026-0006
# ---------------------------------------------------------------------------


class TestValidation2026_0006:
    """LT 원문: "핀홀이 하부 1/3 높이 구간까지 발생".

    이 건을 재현하지 못하면 모델 구조를 다시 잡아야 한다 (프로젝트 사양).
    """

    def test_zone_is_lower(self, pred_fine):
        assert pred_fine.zone is AxialZone.LOWER

    def test_depth_matches_one_third(self, pred_fine):
        """공극 전량(99%)이 하부 1/3 안에 들어와야 한다."""
        d99 = pred_fine.depth_at(0.99)
        assert d99 == pytest.approx(1 / 3, abs=0.08)

    def test_predicted_void_lies_inside_observed_band(self, pred_fine, dataset):
        obs = dataset.by_lt("2026-0006").defects.pinhole
        n = len(pred_fine.axial_void_m3)
        boundary = int(round((1.0 - obs.depth_fraction) * n))
        inside = pred_fine.axial_void_m3[boundary:].sum()
        assert inside / pred_fine.void_volume_m3 > 0.95

    def test_zone_is_robust_to_assumed_parameters(self, dataset):
        """원문 미기재 대입값(벽 두께·단부 열전달·과열도)을 흔들어도 구간은 하부다."""
        rec = dataset.by_lt("2026-0006")
        base = spec_from_record(rec)
        opts = SolverOptions(n_radial=12, n_axial=11, sample_dt_s=6.0)
        for thickness, fef, superheat in ((0.8e-3, 0.25, 5.0), (1.8e-3, 0.25, 5.0),
                                          (1.2e-3, 0.10, 5.0), (1.2e-3, 0.50, 5.0),
                                          (1.2e-3, 0.25, 0.0), (1.2e-3, 0.25, 10.0)):
            spec = ChargeSpec(
                base.composition, base.geometry,
                ContainerWall(base.wall.conductivity_W_mK, thickness,
                              base.wall.external_h_W_m2K, base.wall.end_h_factor, fef),
                base.cooling, base.fill_temp_C, base.label, superheat)
            p = predict_void(spec, solver_options=opts)
            assert p.zone is AxialZone.LOWER, (thickness, fef, superheat)


# ---------------------------------------------------------------------------
# 어댑터
# ---------------------------------------------------------------------------


class TestAdapter:
    def test_all_records_convert(self, dataset):
        for rec in dataset:
            spec = spec_from_record(rec)
            assert spec.geometry.radius_m > 0 and spec.geometry.height_m > 0
            assert spec.cooling.total_s > 0

    def test_ambient_stage_resolved_to_room_temperature(self, dataset):
        """'실온' 단계가 실내온도로 치환되어 들어와야 한다."""
        spec = spec_from_record(dataset.by_lt("2024-0039"))
        assert spec.cooling.steps[0].env_temp_C == pytest.approx(20.4)

    def test_slow_cool_prepended(self, dataset):
        spec = spec_from_record(dataset.by_lt("2026-0006"))
        assert spec.cooling.steps[0].duration_s == pytest.approx(270.0)
        assert spec.cooling.steps[-1].env_temp_C == pytest.approx(-5.0)

    def test_core_pin_is_not_used(self, dataset):
        """임심부는 담당자 지정으로 물리 입력에서도 제외된다."""
        from stick_defect_predictor.physics.adapter import ADAPTER_ASSUMPTIONS
        assert "임심부" in ADAPTER_ASSUMPTIONS
        spec = spec_from_record(dataset.by_lt("2026-0005"))
        assert not hasattr(spec.geometry, "inner_radius_m")

    def test_pom_container_gets_higher_conductivity(self, dataset):
        spec = spec_from_record(dataset.by_lt("2025-0063"))
        assert spec.wall.conductivity_W_mK == pytest.approx(0.31)
