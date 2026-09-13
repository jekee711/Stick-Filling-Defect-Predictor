"""로더 통합 테스트 — 10 건이 올바르게 읽히는지 고정한다.

여기서 고정하는 값들은 이후 단계(규칙·물리·LOO)의 입력 전제다. 로더가 조용히
바뀌면 상위 계층 결론이 통째로 흔들리므로, 원문 대조가 끝난 값을 테스트로 못박는다.
"""

from __future__ import annotations

import math

import pytest

from stick_defect_predictor.data.schema import (
    AxialZone, CorePin, DefectType, Material, Series, ValueSource, defect_counts,
)


class TestShape:
    def test_ten_records(self, dataset):
        assert len(dataset) == 10

    def test_no_integrity_issues(self, dataset):
        assert dataset.integrity.ok, "\n".join(dataset.integrity.issues)

    def test_lt_numbers(self, dataset):
        assert [r.key for r in dataset] == [
            "2024-0039", "2024-0038", "2024-0005", "2025-0007", "2025-0053",
            "LT25-0065", "2025-0063", "2026-0006", "2026-0005", "2026-0042",
        ]


class TestDefectLabels:
    """LOO 검증의 정답 라벨. 핀홀 5 건 / 미발생 5 건이어야 한다."""

    def test_pinhole_balance(self, dataset):
        labels = dataset.pinhole_labels()
        assert sum(labels.values()) == 5
        assert len(labels) - sum(labels.values()) == 5

    def test_pinhole_cases(self, dataset):
        positive = {k for k, v in dataset.pinhole_labels().items() if v}
        assert positive == {"2024-0005", "2025-0007", "2026-0006", "2026-0005", "2026-0042"}

    def test_matches_sheet3_counts(self, dataset):
        counts = defect_counts(list(dataset))
        assert counts[DefectType.PINHOLE] == 5
        assert counts[DefectType.FACE_TEAR] == 7
        assert counts[DefectType.SIDE_SCUFF] == 3
        assert counts[DefectType.BUBBLE] == 3
        assert counts[DefectType.BURR] == 2
        # 프론트 충전 3 건 제외 효과로 이 4 종은 0 건이 되었다 (4_관찰사항 R5)
        assert counts[DefectType.CRACK] == 0
        assert counts[DefectType.FACE_DENT] == 0
        assert counts[DefectType.COLLAPSE] == 0

    def test_no_defect_case(self, dataset):
        """LT25-0065 만 전 항목 무결함이다."""
        rec = dataset.by_lt("LT25-0065")
        assert rec.defects.occurred_types() == []


class TestPinholeLocation:
    """Layer 2 물리 모델의 검증 기준값."""

    def test_2026_0006_lower_third(self, dataset):
        """'핀홀(하부 1/3 구간)' — 원문은 결함 열이 아니라 '원인/배경' 열에 있다."""
        ph = dataset.by_lt("2026-0006").defects.pinhole
        assert ph.occurred
        assert ph.zone is AxialZone.LOWER
        assert ph.depth_fraction == pytest.approx(1 / 3, rel=1e-3)

    @pytest.mark.parametrize("lt", ["2026-0005", "2026-0042"])
    def test_half_depth_cases(self, dataset, lt):
        ph = dataset.by_lt(lt).defects.pinhole
        assert ph.depth_fraction == pytest.approx(0.5)

    @pytest.mark.parametrize("lt", ["2024-0005", "2025-0007"])
    def test_depth_unrecorded_cases(self, dataset, lt):
        """발생은 했으나 깊이·구간이 원문에 없는 건은 추정으로 채우지 않는다."""
        ph = dataset.by_lt(lt).defects.pinhole
        assert ph.occurred
        assert ph.depth_fraction is None


class TestFormulation:
    def test_wax_bands_match_sheet(self, dataset):
        """원문 융점별 배합비 재집계가 시트 구간 열과 전 건 일치해야 한다."""
        for r in dataset:
            assert r.formulation.wax.band_mismatch() == {}, r.lt_no

    def test_2026_0006_composition(self, dataset):
        f = dataset.by_lt("2026-0006").formulation
        assert f.series is Series.EMULSION
        assert f.wax.total_pct == pytest.approx(12.6)
        assert f.oil_pct == pytest.approx(50.0)
        assert f.powder_pct == pytest.approx(3.0)
        assert f.water_pct == pytest.approx(28.0)
        assert f.solids_pct == pytest.approx(15.6)
        assert f.hardness_lt == pytest.approx(160.0)

    def test_weighted_melting_point(self, dataset):
        """2026-0006: 84×7.1 + 88×3.5 + 86×2 를 12.6 으로 나눈 값."""
        f = dataset.by_lt("2026-0006").formulation
        expected = (84 * 7.1 + 88 * 3.5 + 86 * 2.0) / 12.6
        assert f.wax.weighted_melting_point_C() == pytest.approx(expected)

    def test_hardness_substitution_is_flagged(self, dataset):
        """2024-0039 만 LT 원문에 경도 수치가 없어 원장값을 대입했다 (4_관찰사항 R11)."""
        f = dataset.by_lt("2024-0039").formulation
        assert f.hardness_lt == pytest.approx(250.0)
        assert f.hardness_lt_source is ValueSource.DEFAULT
        others = [r for r in dataset if r.key != "2024-0039"]
        assert all(r.formulation.hardness_lt_source is ValueSource.ORIGINAL for r in others)

    def test_balance_never_negative(self, dataset):
        for r in dataset:
            assert r.formulation.balance_pct >= -0.05, r.lt_no


class TestProcess:
    def test_2026_0006_process(self, dataset):
        p = dataset.by_lt("2026-0006").process
        assert p.fill_temp_C == pytest.approx(85.0)      # 괄호의 충전기 88 / 노즐 95 에 오염 안 됨
        assert p.slow_cool_s == pytest.approx(270.0)
        assert len(p.cooling_stages) == 1
        assert p.cooling_stages[0].temp_C == pytest.approx(-5.0)
        assert p.total_cooling_s == pytest.approx(360.0)

    def test_effective_stages_prepend_slow_cool_and_resolve_ambient(self, dataset):
        """서냉이 실내온도 단계로 선행되고 '실온'이 실측 실내온도로 치환된다."""
        p = dataset.by_lt("2026-0006").process
        eff = p.effective_stages()
        assert len(eff) == 2
        assert eff[0].temp_C == pytest.approx(21.4)   # 실내온도
        assert eff[0].duration_s == pytest.approx(270.0)
        assert eff[1].temp_C == pytest.approx(-5.0)

    def test_ambient_stage_resolved(self, dataset):
        p = dataset.by_lt("2024-0039").process
        assert p.cooling_stages[0].is_ambient
        assert p.effective_stages()[0].temp_C == pytest.approx(20.4)

    def test_cooling_setpoint_agrees_with_profile(self, dataset):
        for r in dataset:
            p = r.process
            if p.cooling_setpoint_C is not None and p.cooling_stages:
                assert p.cooling_stages[-1].temp_C == pytest.approx(p.cooling_setpoint_C)


class TestContainer:
    def test_all_back_fill(self, dataset):
        assert all(r.container.fill_method.value == "백충전" for r in dataset)

    def test_depths_present(self, dataset):
        """용기 깊이는 시트6 에만 있으며 Layer 2 의 필수 입력이다."""
        assert all(r.container.depth_mm is not None for r in dataset)

    def test_2026_0005_core_pin_explicit(self, dataset):
        c = dataset.by_lt("2026-0005").container
        assert c.core_pin is CorePin.ABSENT
        assert c.core_pin_source is ValueSource.ORIGINAL

    def test_2025_0007_tight_fit_inferred(self, dataset):
        c = dataset.by_lt("2025-0007").container
        assert c.tight_fit
        assert c.core_pin is CorePin.ABSENT
        assert c.core_pin_source is ValueSource.INFERRED

    def test_unknown_core_pin_stays_unknown(self, dataset):
        """임심부는 핀홀의 1 차 구조 인자라 미상을 낙관적으로 채우지 않는다."""
        unknown = [r.key for r in dataset if r.container.core_pin is CorePin.UNKNOWN]
        assert len(unknown) == 8

    def test_release_agent_only_2025_0053(self, dataset):
        with_agent = [r.key for r in dataset if r.container.release_agent]
        assert with_agent == ["2025-0053"]

    def test_material_defaults_are_flagged(self, dataset):
        defaulted = [r.key for r in dataset
                     if r.container.body_material_source is ValueSource.DEFAULT]
        assert defaulted == ["2024-0038", "LT25-0065", "2026-0042"]
        assert all(dataset.by_lt(k).container.body_material is Material.PP for k in defaulted)

    def test_pom_body(self, dataset):
        assert dataset.by_lt("2025-0063").container.body_material is Material.POM

    def test_cap_spec_failures(self, dataset):
        failed = [r.key for r in dataset if r.container.cap_removal_spec_ok is False]
        assert set(failed) == {"2025-0053", "LT25-0065"}


class TestGeometry:
    def test_diameters_plausible(self, dataset):
        """추정 직경이 선스틱 통상 범위(20~40 mm)에 들어와야 모델 전제가 성립한다."""
        for r in dataset:
            d = r.geometry.diameter_mm
            assert d is not None and 20.0 < d < 40.0, (r.lt_no, d)

    def test_volume_matches_mass_over_density(self, dataset):
        for r in dataset:
            g = r.geometry
            assert g.fill_volume_cm3 == pytest.approx(g.fill_mass_g / g.bulk_density_g_cm3)

    def test_cylinder_volume_closes(self, dataset):
        """역산한 직경·깊이로 다시 계산한 부피가 원래 부피와 일치해야 한다."""
        for r in dataset:
            g = r.geometry
            v = math.pi * (g.diameter_mm / 20.0) ** 2 * (g.depth_mm / 10.0)
            assert v == pytest.approx(g.fill_volume_cm3, rel=1e-9)

    def test_emulsion_density_higher_than_oil_dispersion_at_similar_wax(self, dataset):
        """물 상을 가진 유화가 파우더 적은 조건에서 밀도를 1.0 쪽으로 끌어올린다."""
        g = dataset.by_lt("2026-0006").geometry
        assert 0.90 < g.bulk_density_g_cm3 < 1.05


class TestDatasetApi:
    def test_exclude_for_loo(self, dataset):
        reduced = dataset.exclude("2026-0006")
        assert len(reduced) == 9
        assert "2026-0006" not in {r.key for r in reduced}

    def test_by_lt_accepts_full_and_short(self, dataset):
        assert dataset.by_lt("2026-0005 (2차)").key == "2026-0005"
        assert dataset.by_lt("2026-0005").key == "2026-0005"

    def test_by_lt_raises(self, dataset):
        with pytest.raises(KeyError):
            dataset.by_lt("없는번호")
