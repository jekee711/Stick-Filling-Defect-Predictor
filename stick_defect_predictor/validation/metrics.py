"""표본 10 건짜리 검증에 맞는 지표와 유의성 계산.

표본이 10 건이면 정확도 한 숫자는 거의 아무것도 말해주지 않는다. 5:5 균형 자료에서
동전 던지기도 70% 를 심심찮게 낸다. 그래서 이 모듈은

* 혼동행렬과 MCC (불균형·소표본에서 정확도보다 덜 속는다)
* **정확한 순열 p-값** — 예측이 라벨과 무관할 때 관측 정확도 이상이 나올 확률
* ROC AUC 와 그 순열 p-값

을 함께 낸다. 근사(정규근사·부트스트랩) 대신 조합 계산으로 정확값을 쓴다.
n=10 에서는 모든 경우의 수를 세는 편이 빠르고 정확하다.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Confusion", "confusion_from", "roc_auc", "accuracy_p_value",
           "auc_p_value", "chance_accuracy_distribution"]


@dataclass(frozen=True)
class Confusion:
    """혼동행렬과 파생 지표."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def n(self) -> int:
        """총 건수."""
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        """정확도."""
        return (self.tp + self.tn) / self.n if self.n else 0.0

    @property
    def precision(self) -> Optional[float]:
        """정밀도. 양성 예측이 없으면 ``None``."""
        d = self.tp + self.fp
        return self.tp / d if d else None

    @property
    def recall(self) -> Optional[float]:
        """재현율. 실제 양성이 없으면 ``None``."""
        d = self.tp + self.fn
        return self.tp / d if d else None

    @property
    def mcc(self) -> Optional[float]:
        """Matthews 상관계수.

        정확도와 달리 네 칸을 모두 쓰므로, 한쪽으로 몰아 찍어 얻은 정확도에 속지 않는다.
        분모가 0 이면(한쪽 예측만 했을 때) ``None``.
        """
        num = self.tp * self.tn - self.fp * self.fn
        den = sqrt((self.tp + self.fp) * (self.tp + self.fn)
                   * (self.tn + self.fp) * (self.tn + self.fn))
        return num / den if den > 0 else None


def confusion_from(predicted: Sequence[bool], actual: Sequence[bool]) -> Confusion:
    """예측·실제 불리언 열로 혼동행렬을 만든다."""
    tp = sum(1 for p, a in zip(predicted, actual) if p and a)
    fp = sum(1 for p, a in zip(predicted, actual) if p and not a)
    fn = sum(1 for p, a in zip(predicted, actual) if not p and a)
    tn = sum(1 for p, a in zip(predicted, actual) if not p and not a)
    return Confusion(tp, fp, fn, tn)


def roc_auc(scores: Sequence[float], actual: Sequence[bool]) -> Optional[float]:
    """ROC 곡선 아래 면적을 쌍 비교로 정확히 계산한다.

    양성·음성 쌍마다 양성의 점수가 더 크면 1, 같으면 0.5, 작으면 0 을 주어 평균한다.
    임계값 선택과 무관하게 **점수 자체의 순위 판별력**만 본다 —
    임계값을 사후에 고르면 소표본에서 정확도가 부풀기 때문이다.

    Returns
    -------
    float or None
        AUC. 양성 또는 음성이 없으면 ``None``.
    """
    pos = [s for s, a in zip(scores, actual) if a]
    neg = [s for s, a in zip(scores, actual) if not a]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for q in neg:
            total += 1.0 if p > q else (0.5 if p == q else 0.0)
    return total / (len(pos) * len(neg))


def accuracy_p_value(conf: Confusion) -> float:
    """예측이 라벨과 무관할 때 관측 정확도 이상이 나올 확률 (정확 검정).

    예측 양성 개수 ``m`` 과 실제 양성 개수 ``K`` 를 고정한 채, 라벨을 무작위로
    배정했을 때 TP 의 분포는 초기하분포다. 정확도는 TP 의 단조 증가 함수이므로
    :math:`P(TP \\ge tp_{obs})` 가 그대로 단측 p-값이 된다.

    Returns
    -------
    float
        단측 p-값. 작을수록 '우연이 아니다'.
    """
    n = conf.n
    m = conf.tp + conf.fp          # 예측 양성 수
    K = conf.tp + conf.fn          # 실제 양성 수
    if n == 0 or m == 0 or K == 0 or m == n or K == n:
        return 1.0
    denom = comb(n, m)
    tail = sum(comb(K, t) * comb(n - K, m - t)
               for t in range(conf.tp, min(m, K) + 1)
               if 0 <= m - t <= n - K)
    return tail / denom


def chance_accuracy_distribution(n: int, n_positive: int,
                                 n_predicted_positive: int) -> Dict[float, float]:
    """무작위 배정 시 정확도의 정확한 분포 ``{정확도: 확률}``.

    "n=10 에서 70% 는 얼마나 흔한가"를 눈으로 보이기 위한 것이다.
    """
    out: Dict[float, float] = {}
    m, K = n_predicted_positive, n_positive
    denom = comb(n, m) if 0 <= m <= n else 0
    if denom == 0:
        return out
    for t in range(max(0, m - (n - K)), min(m, K) + 1):
        prob = comb(K, t) * comb(n - K, m - t) / denom
        # TN = n - m - K + t 이므로 정확도 = (TP + TN)/n = (2t + n - m - K)/n
        acc = round((2 * t + n - m - K) / n, 4)
        out[acc] = out.get(acc, 0.0) + prob
    return out


def auc_p_value(scores: Sequence[float], actual: Sequence[bool]) -> Optional[float]:
    """AUC 의 정확한 순열 p-값.

    라벨을 가능한 모든 방식으로 재배정해(:math:`\\binom{n}{K}` 가지) AUC 분포를 만들고,
    관측 AUC 이상이 나올 비율을 센다. n=10, K=5 면 252 가지라 전수 계산이 가능하다.
    """
    from itertools import combinations

    obs = roc_auc(scores, actual)
    if obs is None:
        return None
    n = len(scores)
    idx_pos = [i for i, a in enumerate(actual) if a]
    K = len(idx_pos)
    ge = 0
    total = 0
    for combo in combinations(range(n), K):
        labels = [i in combo for i in range(n)]
        a = roc_auc(scores, labels)
        if a is None:
            continue
        total += 1
        if a >= obs - 1e-12:
            ge += 1
    return ge / total if total else None
