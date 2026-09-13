# 스틱 충진 결함 예측 및 용기 형상 설계

화장품 선스틱(왁스 용융 → 용기 충전 → 냉각·고화) 공정의 외관 결함, 특히 **핀홀**(내부 공동)을
예측하고 이를 억제하는 **용기 형상을 역설계**하는 완전 오프라인 시뮬레이션 소프트웨어.

## 설계 제약

1. **머신러닝 학습 없음.** 표본이 라인 트라이얼 10 건뿐이다. 수십 개 특징으로 학습하면
   과적합이며 높은 정확도는 암기의 결과다. 데이터 부족은 **물리 모델**로 메운다.
2. **완전 오프라인.** 네트워크 호출·CDN·npm/webpack/Vite 빌드 체인을 일절 쓰지 않는다.
   Three.js 는 `ui/static/vendor/` 에 동봉하고 StaticFiles 로 서빙한다.
3. **모든 판정에 근거를 동반한다.** 규칙 기반이면 규칙 ID 와 근거 L/T 번호,
   물리 기반이면 수식과 파라미터를 함께 출력한다.
4. **임심부(core pin)는 입력에서 제외한다** (담당자 지정). 데이터 계층에는 원문 보존을 위해
   남아 있으나 Layer 1·2 의 입력 특징에는 포함되지 않는다 —
   `rules/features.py` 의 `EXCLUDED_FEATURES` 참조.

## 3 계층 구조

| 계층 | 모듈 | 내용 |
|---|---|---|
| Layer 1 | `rules/` | 선언형 규칙(`rules.yaml`) 기반 결함 5 종 위험도 진단 |
| Layer 2 | `physics/` | 수축률 β_eff → 1D 고화 열전달(Stefan) → 공극 부피 V_void 정량 예측 |
| Layer 3 | `inverse/`, `ui/` | 용기 파라미터 격자 탐색 + Three.js 3D 시각화 |

`physics/` 는 FastAPI 없이 단독 임포트로 동작한다 (논문 계산·테스트용).

## 검증 현황 (n=10, 핀홀 발생 5 / 미발생 5)

| 검증 | 결과 |
|---|---|
| 2026-0006 "핀홀 하부 1/3" 재현 | **일치** — 구간 하부, 축방향 비율 0.33. 대입 파라미터에 무관하게 안정 |
| LOO 최고 성적 | Layer 1 규칙 70%, MCC +0.50, **p=0.222 (유의하지 않음)** |
| 공극 부피비의 순위 판별력 | AUC 0.36 (p=0.79) — 우연 수준 |

물리 모델은 **공극이 어디에 얼마나 생기는가**는 재현하지만 **그것이 핀홀로 기재되는가**는
가리지 못한다. 핀홀 5 건의 LT 원문이 지목한 원인이 전부 용기 구조(임심부·밀착형·투입구
형상)인데, 임심부는 담당자 지정으로 제외했고 나머지는 데이터셋에 열이 없기 때문이다.
n=10 에서 정확도 70% 는 무작위로도 흔히 나오므로(우연 분포상 60% 이상이 50%),
이 수치를 성능으로 보고하지 않는다.

## 데이터

**사내 처방 데이터는 DRM 대상이라 리포지토리에 포함하지 않는다.** 원본 엑셀을 아래 경로에
직접 두고 실행한다 (`.gitignore` 로 커밋이 차단되어 있다).

```
data/raw/선스틱_LT_결함예측_데이터셋.xlsx
```

## 설치 · 실행

```bash
pip install -r requirements.txt

# 1 단계: 데이터셋 로딩 검수 표
python -m stick_defect_predictor.cli data

# 2 단계: Layer 1 규칙 엔진 백테스트 (예측 vs 실제)
python -m stick_defect_predictor.cli rules

# 3 단계: Layer 2 물리 모델 검증 (2026-0006 재현) + matplotlib 그림
python -m stick_defect_predictor.cli physics --plots out

# 4 단계: Leave-One-Out 검증 (혼동행렬 + 오분류 원인)
python -m stick_defect_predictor.cli loo --plot out/loo.png

# 5~6 단계: FastAPI 서버 + 3D 뷰어 (127.0.0.1, 완전 오프라인)
python -m stick_defect_predictor.cli serve
#   http://127.0.0.1:8000/       3D 뷰어
#   http://127.0.0.1:8000/docs   OpenAPI 문서

# 테스트 (데이터셋이 없으면 데이터 의존 테스트는 자동 skip)
python -m pytest tests/ -q
```

## 진행 현황

- [x] **1 단계** 데이터 로더 + 스키마 — 10 건 로딩, 정합성 8 항목 교차 검증
- [x] **2 단계** Layer 1 규칙 엔진 + `rules.yaml` — 규칙 15 건, 10 건 백테스트
- [x] **3 단계** Layer 2 물리 모델 — β_eff → 1D/2D Stefan → V_void, 2026-0006 재현 확인
- [x] **4 단계** Leave-One-Out 검증 — 모델 4 종, 정확 검정 p-값·MCC·AUC 동반
- [x] **5 단계** FastAPI + pydantic 스키마 + SQLite — Layer 3 격자 탐색 포함
- [ ] 6 단계 Three.js 뷰어
