"""4 단계 LOO 검증 테스트.

검증 코드 자체가 틀리면 결론 전체가 틀어지므로, 지표 계산과 폴드 분리 규칙을
알려진 값으로 못박는다. 특히 **누출(leakage) 처리**를 테스트로 강제한다 —
LOO 에서 뺀 건의 정보가 새어 들어가면 검증이 무의미해진다.
"""

from __future__ import annotations

import math

import pytest

from stick_defect_predictor.rules import load_ruleset
from stick_defect_predictor.validation.loo import (calibrate_threshold, layer1_loo_scores,
                                                   restrict_ruleset, run_loo)
from stick_defect_predictor.validation.metrics import (accuracy_p_value, auc_p_value,
                                                       chance_accuracy_distribution,
                                                       confusion_from, roc_auc)


class TestMetrics:
    def test_confusion_counts(self):
        c = confusion_from([True, True, False, False], [True, False, True, False])
        assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 1)
        assert c.accuracy == pytest.approx(0.5)

    def test_mcc_perfect_and_inverted(self):
        perfect = confusion_from([True] * 5 + [False] * 5, [True] * 5 + [False] * 5)
        inverted = confusion_from([False] * 5 + [True] * 5, [True] * 5 + [False] * 5)
        assert perfect.mcc == pytest.approx(1.0)
        assert inverted.mcc == pytest.approx(-1.0)

    def test_mcc_none_when_one_class_predicted(self):
        """전부 양성으로 찍으면 MCC 가 정의되지 않는다 — 정확도만 보면 속는 구간."""
        c = confusion_from([True] * 10, [True] * 5 + [False] * 5)
        assert c.accuracy == pytest.approx(0.5)
        assert c.mcc is None

    def test_auc_perfect_separation(self):
        assert roc_auc([9, 8, 7, 2, 1], [True, True, True, False, False]) == pytest.approx(1.0)

    def test_auc_inverted(self):
        assert roc_auc([1, 2, 3, 8, 9], [True, True, True, False, False]) == pytest.approx(0.0)

    def test_auc_ties_count_half(self):
        assert roc_auc([1, 1], [True, False]) == pytest.approx(0.5)

    def test_perfect_accuracy_p_value_is_exact(self):
        """5:5 에서 10/10 을 우연히 맞힐 확률 = 1/C(10,5) = 1/252."""
        c = confusion_from([True] * 5 + [False] * 5, [True] * 5 + [False] * 5)
        assert accuracy_p_value(c) == pytest.approx(1 / 252, rel=1e-9)

    def test_chance_distribution_sums_to_one(self):
        dist = chance_accuracy_distribution(10, 5, 5)
        assert sum(dist.values()) == pytest.approx(1.0)

    def test_chance_distribution_shows_60pct_is_common(self):
        """n=10 에서 60% 는 우연으로도 약 40% 확률로 나온다 — 보고서의 핵심 근거."""
        dist = chance_accuracy_distribution(10, 5, 5)
        assert dist[0.6] > 0.35

    def test_auc_p_value_bounds(self):
        p = auc_p_value([5, 4, 3, 2, 1], [True, True, False, False, False])
        assert 0.0 < p <= 1.0


class TestThresholdCalibration:
    def test_separable_case(self):
        thr = calibrate_threshold([1.0, 2.0, 8.0, 9.0], [False, False, True, True])
        assert 2.0 < thr < 8.0

    def test_returns_usable_threshold_for_inseparable_data(self):
        scores = [1.0, 2.0, 3.0, 4.0]
        labels = [True, False, True, False]
        thr = calibrate_threshold(scores, labels)
        assert min(scores) - 1 <= thr <= max(scores) + 1

    def test_threshold_is_a_midpoint_not_a_data_point(self):
        """임계값이 관측치에 딱 붙으면 경계 처리가 불안정해진다."""
        thr = calibrate_threshold([1.0, 2.0, 8.0, 9.0], [False, False, True, True])
        assert thr not in (1.0, 2.0, 8.0, 9.0)


class TestLooMechanics:
    #: 두 군이 확실히 떨어져 있는 자료 (0~4 음성, 10~14 양성).
    #: 간격을 벌려 둔 이유는 아래 test_boundary_case_is_ambiguous 참조.
    SCORES = {f"k{i}": float(i if i < 5 else i + 5) for i in range(10)}
    LABELS = {f"k{i}": i >= 5 for i in range(10)}

    def test_every_record_is_held_out_exactly_once(self):
        res = run_loo(self.SCORES, self.LABELS, "t", "s")
        assert [f.held_out for f in res.folds] == list(self.SCORES)
        assert len({f.held_out for f in res.folds}) == 10

    def test_separable_data_gives_perfect_loo(self):
        res = run_loo(self.SCORES, self.LABELS, "t", "s")
        assert res.confusion.accuracy == pytest.approx(1.0)
        assert res.auc == pytest.approx(1.0)

    def test_threshold_never_uses_held_out_record(self):
        """뺀 건의 점수가 임계값 결정에 들어가면 LOO 가 아니다."""
        scores = dict(self.SCORES)
        scores["k9"] = 1000.0        # 뺀 건만 극단값으로 바꾼다
        res = run_loo(scores, self.LABELS, "t", "s")
        other = run_loo(self.SCORES, self.LABELS, "t", "s")
        held9 = next(f for f in res.folds if f.held_out == "k9")
        held9_other = next(f for f in other.folds if f.held_out == "k9")
        assert held9.threshold == pytest.approx(held9_other.threshold)

    def test_fold_kind_labels(self):
        res = run_loo(self.SCORES, self.LABELS, "t", "s")
        assert {f.kind for f in res.folds} <= {"TP", "FP", "FN", "TN"}
        assert all(f.correct for f in res.folds)

    def test_boundary_case_is_ambiguous_by_construction(self):
        """뺀 건이 두 군의 경계에 정확히 놓이면 LOO 는 그 건을 틀릴 수밖에 없다.

        점수 0~9, 라벨 5 이상이 양성인 자료에서 k4 를 빼면 학습 9 건의 유일한 분리
        임계값이 (3+5)/2 = 4.0 이고, 판정이 ``점수 >= 임계값`` 이므로 k4(=4.0) 는
        양성으로 뒤집힌다. 알고리즘 결함이 아니라 LOO 의 구조적 성질이며, 실제
        공극 부피비처럼 연속값에서는 정확히 겹칠 일이 사실상 없다. 여기서는 그
        거동을 명시적으로 고정해 둔다.
        """
        scores = {f"k{i}": float(i) for i in range(10)}
        labels = {f"k{i}": i >= 5 for i in range(10)}
        res = run_loo(scores, labels, "t", "s")
        wrong = [f.held_out for f in res.folds if not f.correct]
        assert wrong == ["k4"]


class TestRuleLeakage:
    """규칙은 10 건 전부를 보고 작성되었으므로, 누출을 처리하지 않으면 LOO 가 부풀려진다."""

    def test_rule_with_sole_evidence_is_removed(self, dataset):
        rs = load_ruleset()
        restricted = restrict_ruleset(rs, "2025-0007", dataset)
        removed = {r.id for r in rs.rules} - {r.id for r in restricted.rules}
        assert "PH-01" in removed, "근거가 2025-0007 하나뿐인 PH-01 은 제거되어야 한다"

    def test_rule_with_multiple_evidence_survives(self, dataset):
        rs = load_ruleset()
        restricted = restrict_ruleset(rs, "2025-0007", dataset)
        kept = {r.id for r in restricted.rules}
        assert "PH-02" in kept, "근거가 5 건인 PH-02 는 다른 건들로도 도출 가능하다"

    def test_alias_forms_are_matched(self, dataset):
        """'2026-0005 (2차)' 와 '2026-0005' 를 같은 건으로 인식해야 한다."""
        rs = load_ruleset()
        a = restrict_ruleset(rs, "2026-0005", dataset)
        b = restrict_ruleset(rs, "2026-0005 (2차)", dataset)
        assert {r.id for r in a.rules} == {r.id for r in b.rules}

    def test_removal_actually_changes_some_fold(self, dataset):
        _, per_fold, log = layer1_loo_scores(dataset, load_ruleset())
        assert log, "제거된 규칙이 하나도 없으면 누출 처리가 동작하지 않은 것"
        assert len(per_fold) == 10


class TestLabels:
    def test_balanced_five_five(self, dataset):
        labels = dataset.pinhole_labels()
        assert sum(labels.values()) == 5 and len(labels) == 10
