"""유사 LT 사례 검색.

규칙이 "왜 이 판정인가"를 설명한다면, 유사 사례는 "비슷한 조건에서 실제로는
어땠는가"를 보여준다. 표본이 10 건뿐이라 통계 모델 대신 **사례 제시**가
현실적인 근거 제공 방식이다 (4_관찰사항 R16).

거리 정의
---------
정규화된 특징 공간에서의 가중 유클리드 거리.

.. math::

    D(a, b) = \\sqrt{\\sum_i w_i \\left(\\frac{a_i - b_i}{s_i}\\right)^2 \\Big/ \\sum_i w_i}

* :math:`s_i` 는 데이터셋 내 해당 특징의 범위(max−min). 단위 차이를 없앤다.
* 범주형(계열·재질)은 일치 0 / 불일치 1 로 둔다.
* 어느 한쪽이 결측이면 그 축은 거리 계산에서 제외하고 분모에서도 뺀다 —
  결측을 0 으로 채우면 우연한 근접이 생긴다.

가중치는 학습된 값이 아니라, 핀홀 메커니즘(수축량 · 고화 시차 · 기하)에서
어느 축이 더 중요한지에 대한 **명시적 설계 판단**이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..data.schema import Dataset, DefectType, TrialRecord
from .features import features_from_record

__all__ = ["SIMILARITY_WEIGHTS", "CATEGORICAL_FEATURES", "SimilarCase", "SimilarityIndex"]

#: 유사도 계산에 쓰는 축과 가중치.
#: 핀홀의 물리(수축량 ∝ 왁스량, 고화 시차 ∝ 냉각 조건·기하)에서 중요한 순으로 두었다.
SIMILARITY_WEIGHTS: Dict[str, float] = {
    # 수축량을 좌우하는 조성
    "wax_total_pct": 3.0,
    "wax_le80_share": 1.5,
    "wax_high_share": 1.5,
    "powder_pct": 1.5,
    "oil_pct": 1.0,
    "water_pct": 1.0,
    "hardness": 1.0,
    # 고화 시차를 좌우하는 공정
    "fill_temp_C": 1.5,
    "chill_temp_C": 2.5,
    "ambient_dwell_s": 2.5,
    "chill_s": 1.5,
    # 기하 · 용기
    "diameter_mm": 2.0,
    "depth_mm": 2.0,
    "aspect_ratio": 1.5,
    "wall_k_W_mK": 1.0,
    # 범주형
    "series": 1.5,
    "container_material": 1.0,
}

#: 일치/불일치로만 다루는 범주형 축
CATEGORICAL_FEATURES = frozenset({"series", "container_material"})


@dataclass(frozen=True)
class SimilarCase:
    """유사 사례 1 건."""

    lt_no: str
    product_name: str
    distance: float
    used_axes: int                         #: 거리 계산에 실제로 쓰인 축 수
    defects: Dict[str, str]                #: 결함명 → 원문 기재값 ('·' = 미발생)
    contributions: List[tuple[str, float]] #: 거리 기여 상위 축 (축 이름, 기여도)
    pinhole: bool = False

    def summary(self) -> str:
        """한 줄 요약."""
        occurred = [k for k, v in self.defects.items() if v != "·"]
        state = ", ".join(f"{k} {self.defects[k]}" for k in occurred) or "무결함"
        return f"{self.lt_no} (거리 {self.distance:.3f}) — {state}"


class SimilarityIndex:
    """데이터셋 전체를 대상으로 유사 사례를 찾는 인덱스."""

    def __init__(self, dataset: Dataset, weights: Optional[Mapping[str, float]] = None):
        """데이터셋으로 정규화 척도(범위)를 계산해 둔다."""
        self.dataset = dataset
        self.weights = dict(weights or SIMILARITY_WEIGHTS)
        self._features: Dict[str, Dict[str, Any]] = {
            r.key: features_from_record(r) for r in dataset
        }
        self._records: Dict[str, TrialRecord] = {r.key: r for r in dataset}
        self._scale = self._compute_scales()

    def _compute_scales(self) -> Dict[str, float]:
        """축별 정규화 척도 = 데이터셋 내 범위(max−min). 0 이면 1 로 둔다."""
        scale: Dict[str, float] = {}
        for name in self.weights:
            if name in CATEGORICAL_FEATURES:
                continue
            vals = [f[name] for f in self._features.values()
                    if isinstance(f.get(name), (int, float)) and not isinstance(f.get(name), bool)]
            span = (max(vals) - min(vals)) if vals else 0.0
            scale[name] = span if span > 0 else 1.0
        return scale

    def distance(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, int, List[tuple[str, float]]]:
        """두 특징 매핑 사이의 가중 정규화 거리.

        Returns
        -------
        (거리, 사용 축 수, 축별 기여도 내림차순)
        """
        num = 0.0
        den = 0.0
        contrib: List[tuple[str, float]] = []
        for name, w in self.weights.items():
            va, vb = a.get(name), b.get(name)
            if va is None or vb is None:
                continue
            if name in CATEGORICAL_FEATURES:
                d = 0.0 if va == vb else 1.0
            else:
                if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
                    continue
                d = (float(va) - float(vb)) / self._scale.get(name, 1.0)
            term = w * d * d
            num += term
            den += w
            if term > 0:
                contrib.append((name, term))
        if den == 0:
            return float("inf"), 0, []
        contrib.sort(key=lambda kv: -kv[1])
        return math.sqrt(num / den), len(contrib), contrib

    def find(self, features: Mapping[str, Any], k: int = 3,
             exclude: Optional[str] = None) -> List[SimilarCase]:
        """가장 가까운 LT 사례 ``k`` 건을 찾는다.

        Parameters
        ----------
        features:
            질의 특징 매핑.
        k:
            반환 건수.
        exclude:
            제외할 L/T 키 (자기 자신을 빼고 볼 때 사용 — LOO 검증과 동일한 태도).
        """
        out: List[SimilarCase] = []
        for key, feat in self._features.items():
            if exclude and key == exclude:
                continue
            dist, used, contrib = self.distance(features, feat)
            rec = self._records[key]
            defects = {
                d.value: (rec.defects.observations[d].raw or "·")
                if rec.defects.observations[d].occurred else "·"
                for d in DefectType.predicted()
            }
            out.append(SimilarCase(
                lt_no=rec.lt_no, product_name=rec.product_name, distance=dist,
                used_axes=used, defects=defects,
                contributions=[(n, round(v, 4)) for n, v in contrib[:3]],
                pinhole=rec.defects.pinhole.occurred,
            ))
        out.sort(key=lambda c: c.distance)
        return out[:k]

    def find_for_record(self, rec: TrialRecord, k: int = 3) -> List[SimilarCase]:
        """레코드의 유사 사례를 찾는다 (자기 자신은 항상 제외)."""
        return self.find(self._features[rec.key], k=k, exclude=rec.key)
