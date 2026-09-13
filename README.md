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

**데이터셋이 없어도 프로그램은 실행됩니다.** 물리 계산·규칙 진단·용기 역설계·3D 뷰어가
모두 동작하며, 뷰어의 '실측 LT 사례 불러오기' 드롭다운만 비어 있게 됩니다.

## 산출물 구조

```
stick_defect_predictor/
├── data/         로더·스키마·원문 파서·기하 추정
├── rules/        Layer 1 규칙 엔진 + rules.yaml (선언형)
├── physics/      Layer 2 — shrinkage / solidification / void_model  (FastAPI 무의존)
├── inverse/      Layer 3 용기 파라미터 격자 탐색
├── api/          FastAPI 라우터 + pydantic 스키마 + SQLite
├── validation/   LOO 검증과 소표본 지표
├── diagnostics.py  실행 환경 자가 진단 (stick-defect doctor)
└── cli.py        서브커맨드 data / rules / physics / loo / serve / doctor
ui/
├── index.html
└── static/
    ├── vendor/three.module.js · OrbitControls.js  (동봉, CDN 금지)
    ├── viewer.js   Three.js 씬
    └── app.js      폼·API 호출
tests/            263 개
```

## 설치 · 실행

### 1. 내려받기

```bash
git clone -b claude/stick-fill-defect-prediction-lcomzc \
  https://github.com/jekee711/Stick-filling-defect-simulator.git
cd Stick-filling-defect-simulator
```

### 2. 설치 (둘 중 하나)

```bash
pip install -e .                  # 권장 — 아무 디렉터리에서나 stick-defect 명령 사용 가능
pip install -r requirements.txt   # 대안 — 이 경우 항상 저장소 루트에서 실행해야 한다
```

Windows 는 `pip` 대신 `py -3.11 -m pip` 를 쓰세요. **Python 3.10 이상**이 필요합니다.

### 3. 환경 점검 — 안 켜지면 여기부터

```bash
stick-defect doctor
```

파이썬 버전 · 패키지 · Three.js 동봉 파일 · 규칙셋 · 데이터셋 · 포트를 순서대로 확인하고,
막힌 항목마다 고치는 방법을 함께 출력합니다.

### 4. 실행

```bash
stick-defect serve
#   3D 뷰어      http://127.0.0.1:8000/
#   OpenAPI 문서 http://127.0.0.1:8000/docs
```

포트가 이미 쓰이고 있으면 `stick-defect serve --port 8001`.

### 단계별 CLI

```bash
stick-defect data                    # 1 단계 데이터 로딩 검수표
stick-defect rules                   # 2 단계 규칙 백테스트
stick-defect physics --plots out     # 3 단계 물리 검증 (2026-0006 재현)
stick-defect loo --plot out/loo.png  # 4 단계 Leave-One-Out 검증
python -m pytest tests/ -q           # 테스트 263 개
```

`pip install -e .` 을 하지 않았다면 저장소 루트에서
`python -m stick_defect_predictor.cli <명령>` 형태로 실행하세요.

## 안 켜질 때

| 증상 | 원인 | 해결 |
|---|---|---|
| `No module named stick_defect_predictor` | 저장소 루트가 아닌 곳에서 실행 | `pip install -e .` 후 `stick-defect serve` |
| `No module named fastapi` / `uvicorn` | 의존성 미설치 | `pip install -e .` |
| `Address already in use` | 포트 8000 점유 | `stick-defect serve --port 8001` |
| 서버는 뜨는데 뷰어가 빈 화면 | Three.js 동봉 파일 누락 | `stick-defect doctor` 로 확인 후 다시 clone |
| 드롭다운에 LT 사례가 없음 | 데이터셋 미배치 (정상 동작) | 아래 '데이터' 참조 — 없어도 나머지는 전부 동작 |

그래도 안 되면 `stick-defect doctor` 출력 전체를 그대로 보내 주세요.

## 진행 현황

- [x] **1 단계** 데이터 로더 + 스키마 — 10 건 로딩, 정합성 8 항목 교차 검증
- [x] **2 단계** Layer 1 규칙 엔진 + `rules.yaml` — 규칙 15 건, 10 건 백테스트
- [x] **3 단계** Layer 2 물리 모델 — β_eff → 1D/2D Stefan → V_void, 2026-0006 재현 확인
- [x] **4 단계** Leave-One-Out 검증 — 모델 4 종, 정확 검정 p-값·MCC·AUC 동반
- [x] **5 단계** FastAPI + pydantic 스키마 + SQLite — Layer 3 격자 탐색 포함
- [x] **6 단계** Three.js 뷰어 — 반투명 본체 + 내부 공극 + 단면 + 고화 애니메이션
