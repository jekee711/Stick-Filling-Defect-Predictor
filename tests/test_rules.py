"""Layer 1 규칙 엔진 테스트.

규칙 자체의 '정확도'를 고정하지 않는다 — 규칙은 데이터가 늘면 바뀔 대상이기 때문이다.
대신 **엔진의 계약**(근거 필수, 미정의 특징 거부, 집계 규칙, 임심부 제외)과
현재 규칙셋의 백테스트 결과를 회귀 기준으로 고정한다.
"""

from __future__ import annotations

import textwrap

import pytest
import yaml

from stick_defect_predictor.data.schema import DefectType
from stick_defect_predictor.rules import (
    EXCLUDED_FEATURES, FEATURE_DOCS, RiskLevel, RuleEngine, RuleSetError,
    SimilarityIndex, features_from_record, load_ruleset,
)
from stick_defect_predictor.rules.conditions import ConditionError, evaluate
from stick_defect_predictor.rules.report import run_backtest


@pytest.fixture(scope="session")
def ruleset():
    """패키지 동봉 규칙셋."""
    return load_ruleset()


@pytest.fixture(scope="session")
def backtest(dataset, ruleset):
    """10 건 백테스트 결과."""
    return run_backtest(dataset, RuleEngine(ruleset))


# ---------------------------------------------------------------------------
# 조건 DSL
# ---------------------------------------------------------------------------


class TestConditions:
    FEATURES = {"x": 5.0, "flag": True, "text": "백충전 / 하강 충전", "none": None}

    def test_all_requires_every_child(self):
        ok, _ = evaluate({"all": [{"feature": "x", "op": "ge", "value": 5},
                                  {"feature": "flag", "op": "is_true"}]}, self.FEATURES)
        assert ok

    def test_any_short_circuits_true(self):
        ok, trace = evaluate({"any": [{"feature": "x", "op": "lt", "value": 0},
                                      {"feature": "flag", "op": "is_true"}]}, self.FEATURES)
        assert ok and "flag" in trace[0]

    def test_none_is_negation(self):
        ok, _ = evaluate({"none": [{"feature": "x", "op": "gt", "value": 100}]}, self.FEATURES)
        assert ok

    def test_contains(self):
        ok, _ = evaluate({"feature": "text", "op": "contains", "value": "하강"}, self.FEATURES)
        assert ok

    def test_missing_never_silently_passes(self):
        """결측을 0 으로 취급하면 규칙이 조용히 오발동한다 — 항상 거짓 처리."""
        for op, value in (("lt", 1), ("gt", 1), ("ge", 0), ("eq", None)):
            ok, trace = evaluate({"feature": "none", "op": op, "value": value}, self.FEATURES)
            assert not ok
            assert "미기재" in trace[0]

    def test_missing_operator_detects_absence(self):
        ok, _ = evaluate({"feature": "none", "op": "missing"}, self.FEATURES)
        assert ok

    def test_unknown_feature_raises(self):
        with pytest.raises(ConditionError):
            evaluate({"feature": "없는특징", "op": "is_true"}, self.FEATURES)

    def test_unknown_operator_raises(self):
        with pytest.raises(ConditionError):
            evaluate({"feature": "x", "op": "이상함", "value": 1}, self.FEATURES)

    def test_trace_carries_actual_value(self):
        """근거 문구에 실제 값이 실려야 판정을 값 수준까지 되짚을 수 있다."""
        _, trace = evaluate({"feature": "x", "op": "ge", "value": 3}, self.FEATURES)
        assert trace == ["x=5 >= 3"]


# ---------------------------------------------------------------------------
# 규칙셋 계약
# ---------------------------------------------------------------------------


class TestRuleSetContract:
    def test_every_rule_cites_evidence(self, ruleset):
        """근거 L/T 번호 없는 규칙은 존재할 수 없다 (프로젝트 제약 3)."""
        for r in ruleset.rules:
            assert r.evidence_lt, r.id

    def test_every_rule_states_its_limits(self, ruleset):
        """표본 10 건에서 우연히 맞았을 가능성을 숨기지 않는다."""
        for r in ruleset.rules:
            assert r.caveat, f"{r.id}: caveat 누락"

    def test_evidence_lt_numbers_exist_in_dataset(self, ruleset, dataset):
        known = {r.lt_no for r in dataset} | {r.key for r in dataset}
        for rule in ruleset.rules:
            for lt in rule.evidence_lt:
                assert lt in known, f"{rule.id}: 알 수 없는 근거 LT '{lt}'"

    def test_rules_only_reference_declared_features(self, ruleset):
        from stick_defect_predictor.rules.conditions import collect_features
        for r in ruleset.rules:
            assert collect_features(r.when) <= set(FEATURE_DOCS), r.id

    def test_covers_all_five_predicted_defects(self, ruleset):
        assert set(ruleset.defects) == set(DefectType.predicted())

    def test_rejects_rule_without_evidence(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(textwrap.dedent("""
            version: 1
            rules:
              - id: X-01
                defect: 핀홀
                name: 근거 없는 규칙
                kind: risk
                severity: High
                when: {feature: back_fill, op: is_true}
                rationale: 아무 말
                evidence_lt: []
        """), encoding="utf-8")
        with pytest.raises(RuleSetError, match="evidence_lt"):
            load_ruleset(str(bad))

    def test_rejects_unknown_feature(self, tmp_path):
        """오타 난 특징이 조용히 '항상 거짓'이 되는 사고를 막는다."""
        bad = tmp_path / "bad.yaml"
        bad.write_text(textwrap.dedent("""
            version: 1
            rules:
              - id: X-01
                defect: 핀홀
                name: 오타 규칙
                kind: risk
                severity: High
                when: {feature: back_fil, op: is_true}
                rationale: 아무 말
                evidence_lt: ["2026-0006"]
        """), encoding="utf-8")
        with pytest.raises(RuleSetError, match="존재하지 않는 특징"):
            load_ruleset(str(bad))

    def test_rejects_duplicate_ids(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        rule = {"defect": "핀홀", "name": "n", "kind": "risk", "severity": "Mid",
                "when": {"feature": "back_fill", "op": "is_true"},
                "rationale": "r", "evidence_lt": ["2026-0006"]}
        bad.write_text(yaml.safe_dump(
            {"version": 1, "rules": [dict(rule, id="A-01"), dict(rule, id="A-01")]},
            allow_unicode=True), encoding="utf-8")
        with pytest.raises(RuleSetError, match="중복"):
            load_ruleset(str(bad))


# ---------------------------------------------------------------------------
# 임심부 제외 (담당자 지정)
# ---------------------------------------------------------------------------


class TestCorePinExclusion:
    def test_core_pin_not_in_feature_space(self, dataset):
        feats = features_from_record(next(iter(dataset)))
        assert not any("core" in k or "임심" in k for k in feats)

    def test_exclusion_is_documented(self):
        assert "core_pin" in EXCLUDED_FEATURES

    def test_no_rule_can_reference_core_pin(self, ruleset):
        from stick_defect_predictor.rules.conditions import collect_features
        for r in ruleset.rules:
            assert "core_pin" not in collect_features(r.when)

    def test_data_layer_still_preserves_it(self, dataset):
        """규칙 입력에서 뺐을 뿐, 원문 보존은 그대로다."""
        assert dataset.by_lt("2026-0005").container.core_pin.value == "없음"


# ---------------------------------------------------------------------------
# 집계 동작
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_no_rule_means_low(self, backtest):
        risk = backtest.diagnoses["2026-0042"].risks[DefectType.BURR]
        assert risk.level is RiskLevel.LOW
        assert risk.hits == ()

    def test_max_severity_wins(self, backtest):
        """PH-01(High) 과 PH-03(Mid) 이 함께 발동하면 High."""
        risk = backtest.diagnoses["2025-0007"].risks[DefectType.PINHOLE]
        assert {h.id for h in risk.hits} >= {"PH-01", "PH-02", "PH-03"}
        assert risk.level is RiskLevel.HIGH

    def test_mitigation_downgrades_one_step(self, backtest):
        """2025-0053 — FT-01(High) 에 이형제 완화 FT-02 가 걸려 Mid."""
        risk = backtest.diagnoses["2025-0053"].risks[DefectType.FACE_TEAR]
        assert risk.base_level is RiskLevel.HIGH
        assert risk.level is RiskLevel.MID
        assert [m.id for m in risk.mitigations] == ["FT-02"]

    def test_info_rules_do_not_change_level(self, backtest):
        """PH-05·PH-06 는 참고 소견이므로 위험도를 올리지 않는다."""
        risk = backtest.diagnoses["2026-0006"].risks[DefectType.PINHOLE]
        assert {n.id for n in risk.notes} == {"PH-05", "PH-06"}
        assert risk.level is RiskLevel.MID

    def test_no_escalation_by_default(self, ruleset):
        assert ruleset.aggregation.mid_to_high_count is None

    def test_every_risk_carries_evidence(self, backtest):
        """위험 규칙이 발동한 모든 판정은 근거 LT 를 동반해야 한다."""
        for dx in backtest.diagnoses.values():
            for risk in dx.risks.values():
                if risk.hits:
                    assert risk.evidence_lt


# ---------------------------------------------------------------------------
# 백테스트 회귀 기준
# ---------------------------------------------------------------------------


class TestBacktestRegression:
    """현재 규칙셋의 성능을 고정한다. 규칙을 고치면 이 값들도 함께 갱신한다."""

    def test_pinhole_strict_is_precise_but_low_recall(self, backtest):
        c = backtest.confusion(DefectType.PINHOLE, strict=True)
        assert (c.tp, c.fp, c.fn, c.tn) == (2, 0, 3, 5)
        assert c.precision == 1.0
        assert c.recall == pytest.approx(0.4)

    def test_pinhole_lenient_is_base_rate_only(self, backtest):
        """PH-03 이 전 건 발동하므로 관대 기준은 기저율 50% 를 재진술할 뿐이다."""
        c = backtest.confusion(DefectType.PINHOLE, strict=False)
        assert (c.tp, c.fp, c.fn, c.tn) == (5, 5, 0, 0)

    def test_face_tear_strict(self, backtest):
        c = backtest.confusion(DefectType.FACE_TEAR, strict=True)
        assert (c.tp, c.fp, c.fn, c.tn) == (6, 1, 1, 2)

    def test_side_scuff_strict(self, backtest):
        c = backtest.confusion(DefectType.SIDE_SCUFF, strict=True)
        assert (c.tp, c.fp, c.fn, c.tn) == (3, 1, 0, 6)

    def test_pinhole_high_cases(self, backtest):
        high = [k for k, dx in backtest.diagnoses.items()
                if dx.level(DefectType.PINHOLE) is RiskLevel.HIGH]
        assert set(high) == {"2024-0005", "2025-0007"}

    def test_every_misclassification_has_a_written_explanation(self, backtest):
        """'정확도만 보고하지 말고 어느 건을 왜 틀렸는지 함께 보고하라'."""
        from stick_defect_predictor.rules.report import _MISS_NOTES
        for d in DefectType.predicted():
            for rec, _kind in backtest.misses(d, strict=True):
                assert (rec.key, d.value) in _MISS_NOTES, f"{rec.key} / {d.value} 해설 누락"


# ---------------------------------------------------------------------------
# 유사 사례
# ---------------------------------------------------------------------------


class TestSimilarity:
    def test_self_is_excluded(self, dataset):
        idx = SimilarityIndex(dataset)
        rec = dataset.by_lt("2026-0006")
        assert all(c.lt_no != rec.lt_no for c in idx.find_for_record(rec, k=3))

    def test_distance_is_symmetric(self, dataset):
        idx = SimilarityIndex(dataset)
        a = features_from_record(dataset.by_lt("2026-0006"))
        b = features_from_record(dataset.by_lt("2026-0042"))
        assert idx.distance(a, b)[0] == pytest.approx(idx.distance(b, a)[0])

    def test_self_distance_is_zero(self, dataset):
        idx = SimilarityIndex(dataset)
        a = features_from_record(dataset.by_lt("2025-0063"))
        assert idx.distance(a, a)[0] == pytest.approx(0.0)

    def test_returns_actual_outcomes_as_evidence(self, dataset):
        idx = SimilarityIndex(dataset)
        cases = idx.find_for_record(dataset.by_lt("2026-0006"), k=3)
        assert cases[0].lt_no == "2026-0042"
        assert cases[0].pinhole is True
        assert cases[0].contributions  # 거리 기여 축이 근거로 제시되어야 한다

    def test_results_are_sorted(self, dataset):
        idx = SimilarityIndex(dataset)
        d = [c.distance for c in idx.find_for_record(dataset.by_lt("2024-0039"), k=9)]
        assert d == sorted(d)
