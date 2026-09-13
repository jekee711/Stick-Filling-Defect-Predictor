"""원문 파서 단위 테스트.

실제 LT/CT 보고서에 등장한 표기를 그대로 케이스로 삼는다. 표본이 10 건뿐이라
파싱 한 건의 오독이 결론을 바꾸므로, 원문에 나온 표기는 전부 고정한다.
"""

from __future__ import annotations

import pytest

from stick_defect_predictor.data import parsers as P
from stick_defect_predictor.data.schema import AxialZone, Material


class TestTemperature:
    """충전온도 파싱 — 괄호 안 연구소/충전기 온도에 오염되지 않아야 한다."""

    @pytest.mark.parametrize("raw,expected", [
        ("86℃", 86.0),
        ("83℃", 83.0),
        ("89℃ (연구소 75~80℃)", 89.0),
        ("90℃ (PT 83~88℃)", 90.0),
        ("85℃ (충전기 88℃, 노즐 95℃)", 85.0),
        ("85~88℃", 86.5),
        ("85~88℃ (연구소 80℃)", 86.5),
        ("-5℃", -5.0),
        ("-16℃", -16.0),
    ])
    def test_lt_fill_temperatures(self, raw, expected):
        assert P.parse_temperature(raw)[0] == pytest.approx(expected)

    def test_parenthetical_is_preserved_not_discarded(self):
        _, notes = P.parse_temperature("85℃ (충전기 88℃, 노즐 95℃)")
        assert notes == ["충전기 88℃, 노즐 95℃"]

    def test_ambient_returns_none(self):
        assert P.parse_temperature("실온")[0] is None

    def test_missing(self):
        assert P.parse_temperature("-")[0] is None


class TestDuration:
    @pytest.mark.parametrize("raw,expected", [
        ("5분20초", 320.0),
        ("4분30초", 270.0),
        ("6분00초", 360.0),
        ("4분", 240.0),
        ("15분", 900.0),
        ("10-20분", 900.0),   # 범위 → 중앙값 15분
        ("5분30초", 330.0),
    ])
    def test_durations(self, raw, expected):
        assert P.parse_duration(raw) == pytest.approx(expected)

    def test_missing(self):
        assert P.parse_duration("-") is None


class TestCoolingProfile:
    def test_two_stage_with_ambient(self):
        stages, _ = P.parse_cooling_profile("실온 8분 → -16℃ 5분20초")
        assert len(stages) == 2
        assert stages[0].is_ambient and stages[0].duration_s == pytest.approx(480.0)
        assert stages[1].temp_C == pytest.approx(-16.0)
        assert stages[1].duration_s == pytest.approx(320.0)

    def test_single_stage_slash_form(self):
        stages, _ = P.parse_cooling_profile("-5℃ / 4분30초")
        assert len(stages) == 1
        assert stages[0].temp_C == pytest.approx(-5.0)
        assert stages[0].duration_s == pytest.approx(270.0)

    def test_lab_condition_in_parentheses_is_separated(self):
        stages, notes = P.parse_cooling_profile("-5℃ / 5분 (연구소 -16℃/15분)")
        assert len(stages) == 1
        assert stages[0].temp_C == pytest.approx(-5.0)
        assert notes == ["연구소 -16℃/15분"]

    def test_space_form(self):
        stages, _ = P.parse_cooling_profile("-18℃ 15분")
        assert stages[0].temp_C == pytest.approx(-18.0)
        assert stages[0].duration_s == pytest.approx(900.0)

    def test_positive_setpoint(self):
        stages, _ = P.parse_cooling_profile("4℃ / 5분20초")
        assert stages[0].temp_C == pytest.approx(4.0)


class TestMass:
    @pytest.mark.parametrize("raw,expected", [
        ("15.5~15.8 g", 15.65),
        ("16.1~16.2 g", 16.15),
        ("24.2~24.5 g (AVR 24.4)", 24.4),   # AVR 우선
        ("22.0~22.1 g (AVR 22.08)", 22.08),
        ("20.4~21.0 g (AVR 20.7)", 20.7),
    ])
    def test_masses(self, raw, expected):
        assert P.parse_mass_g(raw) == pytest.approx(expected)


class TestDefectRatio:
    @pytest.mark.parametrize("raw,expected", [
        ("100%", 1.0),
        ("60%", 0.6),
        ("3%", 0.03),
        ("약 10%", 0.1),
        ("30%", 0.3),
        ("100% (깊이 1/2)", 1.0),
    ])
    def test_ratios(self, raw, expected):
        assert P.parse_percent_ratio(raw)[0] == pytest.approx(expected)

    def test_narrative_entry_has_no_ratio(self):
        ratio, _ = P.parse_percent_ratio("80℃ 조건 시 얼굴면 미성형·측면 층생김")
        assert ratio is None

    def test_condition_note_is_kept(self):
        _, note = P.parse_percent_ratio("100% (이형제 미도포 시)")
        assert note == "이형제 미도포 시"


class TestFractionAndZone:
    def test_depth_fraction_not_confused_by_percent(self):
        assert P.parse_fraction("100% (깊이 1/2)") == pytest.approx(0.5)

    def test_one_third(self):
        assert P.parse_fraction("핀홀(하부 1/3 구간)") == pytest.approx(1 / 3)

    def test_no_fraction(self):
        assert P.parse_fraction("100%") is None

    def test_zone_lower(self):
        assert P.parse_axial_zone("핀홀(하부 1/3 구간)") is AxialZone.LOWER


class TestDepth:
    def test_single_value_is_fill_depth(self):
        depth, total, _ = P.parse_depth_mm("25.1±0.1mm")
        assert depth == pytest.approx(25.1)
        assert total is None

    def test_two_values_split(self):
        depth, total, _ = P.parse_depth_mm("34.8 / 47.4±0.1mm")
        assert depth == pytest.approx(34.8)
        assert total == pytest.approx(47.4)

    def test_tolerance_is_not_read_as_value(self):
        depth, total, _ = P.parse_depth_mm("23.9±0.1mm")
        assert depth == pytest.approx(23.9)
        assert total is None


class TestMaterials:
    @pytest.mark.parametrize("raw,expected", [
        ("PP", Material.PP),
        ("올 PP", Material.PP),
        ("용기&캡 PP", Material.PP),
        ("캡·용기·다이얼 PP / 접시 POM", Material.PP),
        ("오버캡·내캡·충진캡·용기·다이얼 PP / 심집·스크류링 POK / 오링 NBR", Material.PP),
        # 부품 수 == 재질 수 → 위치 대응: 용기=POM, 접시=PP, 다이얼=ABS
        ("용기·접시·다이얼 POM·PP·ABS / 캡·밑받침 ABS", Material.POM),
        # '용기' 토큰이 없으면 '하우징' 을 본체로 본다
        ("오버캡(외캡)·받침 ABS / 승강콘·하우징·사라 PP / 홀더 PP+TPE / 오버캡(내캡) PP", Material.PP),
    ])
    def test_body_material(self, raw, expected):
        assert P.parse_materials(raw)[0] is expected

    @pytest.mark.parametrize("raw", ["용기 사양 원문 미기재", "원문 '확인 요청'", "-"])
    def test_unknown_is_not_silently_filled(self, raw):
        """파서는 미상을 임의 기본값으로 채우지 않는다 (대입은 로더 책임)."""
        assert P.parse_materials(raw)[0] is Material.UNKNOWN
