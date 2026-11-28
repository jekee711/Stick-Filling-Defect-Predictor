"""data/runs.csv에서 3차 혼합물 모델(Full cubic)을 다시 적합해 프로그램의 예측식과 같은지 확인한다.

사용법: python tools/verify_model.py
필요: numpy
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "..", "data", "runs.csv")
LIMIT = 8 + (30 - 8) / 3  # 허용선: 매입부 8 mm + 사용부 22 mm의 1/3


def pseudo(p):
    """함량(%)을 의사성분으로 변환한다. x = (p - 2) / 12"""
    return [(v - 2) / 12 for v in p]


def terms(a, b, c):
    """3차 혼합물 모델의 10개 항"""
    return [a, b, c, a * b, a * c, b * c,
            a * b * (a - b), a * c * (a - c), b * c * (b - c), a * b * c]


def main():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["pinhole_mm"].strip()]
    comp = np.array([[float(r["A"]), float(r["B"]), float(r["C"])] for r in rows])
    y = np.array([float(r["pinhole_mm"]) for r in rows])
    X = np.array([terms(*pseudo(p)) for p in comp])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fit = X @ beta
    res = y - fit
    n, k = X.shape
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    adj = 1 - (1 - r2) * (n - 1) / (n - k)

    print(f"배치 수: {n}")
    print(f"R2: {r2:.3f}   수정 R2: {adj:.3f}")
    print(f"배치 평균 기준 오차: 평균 {np.abs(res).mean():.2f} mm, 최대 {np.abs(res).max():.2f} mm")
    print(f"예측 ±3 mm 이내 배치: {(np.abs(res) <= 3).sum()} / {n}")
    print("계수:", ", ".join(f"{b:.3f}" for b in beta))
    print()
    print("처방별 핀홀 예측 (허용선 %.1f mm)" % LIMIT)
    for name, p in (("기본 12/4/2", (12, 4, 2)), ("H 10/4/4", (10, 4, 4)),
                    ("E 8/2/8", (8, 2, 8)), ("Q 2/10/6", (2, 10, 6)),
                    ("B 2/14/2", (2, 14, 2)), ("C 2/2/14", (2, 2, 14))):
        h = float(np.array(terms(*pseudo(p))) @ beta)
        print(f"  {name:12s} {h:5.1f} mm  {'적합' if h <= LIMIT else '부적합'}")


if __name__ == "__main__":
    main()
