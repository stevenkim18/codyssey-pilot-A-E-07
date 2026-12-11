# 대출 연체 위험 예측 및 승인 정책 API 시스템 (A-E-07)

## 1. 프로젝트 개요

가상 은행 고객 데이터(`10,000건`)를 기반으로 다음 흐름을 구현하는 머신러닝 End-to-End 프로젝트입니다.

1. 데이터 누수(Data Leakage) 없는 전처리 파이프라인 및 규칙 기반 베이스라인 구축
2. 규제 회귀(Ridge / Lasso)를 활용한 신용 점수(`credit_score`) 예측 및 Alpha 변화에 따른 계수 해석
3. 클래스 불균형(연체 약 12%)을 고려한 연체 위험(`is_overdue`) 분류 모델 학습, Random Forest 튜닝 및 모델 비교
4. 비대칭 오류 비용(잘못 승인, 잘못 거절, 보류) 기반의 운영 임계값(`approve` / `hold` / `reject`) 및 배포 정책 선정
5. FastAPI 예측 API 서버(`POST /predict`, `GET /drift`) 서빙, 입력 검증(422), 판정 로그(`decisions.jsonl`), 데이터 드리프트 모니터링

---

## 2. 폴더 구조

```text
.
├── .gitignore                 # *.csv, .venv/ 등 제외
├── data_gen.py                # 가상 은행 고객 데이터 10,000건 생성 스크립트
├── notebooks/
│   ├── 01_split_and_baseline.ipynb        # Phase 1: 분할, 규칙 기반 베이스라인, 전처리 파이프라인
│   ├── 02_credit_score_regression.ipynb   # Phase 2: 신용 점수 규제 회귀 (Ridge/Lasso)
│   ├── 03_overdue_classification.ipynb    # Phase 3: 불균형 분류, RF 튜닝, 3종 모델 비교
│   └── 04_cost_policy_and_export.ipynb    # Phase 4~5: 비용 기반 정책 비교 및 model.joblib 저장
├── app.py                     # FastAPI 예측 및 데이터 드리프트 점검 API 서버
├── model.joblib               # 학습된 분류 파이프라인, 임계값, 드리프트 기준 통계
├── decisions.jsonl            # 예측 요청 및 판정 기록 로그
├── requirements.txt           # 설치 라이브러리 및 버전 목록
└── README.md                  # 실행 방법, 요구사항 점검표, 실험 결과 및 의사결정 근거
```

---

## 3. 실행 방법

```bash
# 1. 가상환경 생성 및 패키지 설치 (uv 기준)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# (pip 사용 시)
# python -m venv .venv && source .venv/bin/activate
# pip install -r requirements.txt

# 2. 데이터 생성 (finance_data.csv 10,000건 생성, Git 미포함)
python data_gen.py

# 3. 학습 및 평가 노트북 순서대로 실행 (model.joblib 및 그래프 생성)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_split_and_baseline.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_credit_score_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_overdue_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_cost_policy_and_export.ipynb

# 4. 예측 API 서버 기동
uvicorn app:app --port 8000

# 5. API 확인 (별도 터미널)
curl -s http://localhost:8000/drift
```

---

## 4. 요구사항 점검표

| 번호 | 요구사항 | 만들 파일 / 산출물 | 확인할 결과 | 진행 상태 |
|---|---|---|---|---|
| 1 | 데이터 생성과 저장소 구성 | `.gitignore`, `requirements.txt`, `data_gen.py`, `README.md` | `finance_data.csv` 10,000건 생성, `*.csv` Git 제외 확인, 요구사항 점검표 선행 커밋 | [x] |
| 2 | 규칙 기반 베이스라인 | `notebooks/01_split_and_baseline.ipynb` | `credit_score` 제외 6개 변수 기반 규칙 판정 구현 및 Test Set 성능 측정 | [x] |
| 3 | 전처리 파이프라인과 데이터 분할 | `notebooks/01_split_and_baseline.ipynb` | `random_state=42` 분할, `Pipeline`/`ColumnTransformer` 모듈화, Train Set 전용 `fit` (데이터 누수 방지) | [x] |
| 4 | 규제 회귀 (신용 점수 예측) | `notebooks/02_credit_score_regression.ipynb` (셀 출력 그래프) | Ridge/Lasso 중 1종, 크게 다른 Alpha 3개 계수 변화 그래프, Train/Test 오차(RMSE/MAE/R²) 기록 | [x] |
| 5 | 불균형 분류 (연체 위험 예측) | `notebooks/03_overdue_classification.ipynb` (셀 출력 그래프) | `credit_score` 제외 6개 변수, `class_weight='balanced'` 또는 `SMOTE`, Confusion Matrix / ROC-AUC / PR-AUC 그래프 및 수치 명시 | [x] |
| 6 | 앙상블 튜닝과 비교표 | `notebooks/03_overdue_classification.ipynb`, `README.md` | Random Forest `GridSearchCV`(조합 12개 이하), 동일 Test Set에서 규칙 기반/단일 모델/RF의 Accuracy·F1·AUC 비교표 | [x] |
| 7 | 비용 기반 정책 결정 | `notebooks/04_cost_policy_and_export.ipynb`, `README.md` | 결과 확인 전 3종 비용·근거 설정, Validation/CV 기반 2-임계값 탐색, Test Set 1회 평가, 정책 3개 이상 비교표(승인/보류/거절률, 기대 손실), 배포 정책·비용 민감도·공정성(`age`) 근거 | [x] |
| 8 | 예측 API 서빙 및 드리프트 점검 | `model.joblib`, `app.py`, `decisions.jsonl`, `README.md` | `POST /predict` 판정 및 입력 검증(누락/형식/범위/extra 422), `decisions.jsonl` 기록, `GET /drift` 출력 원문 및 드리프트 기준·근거 기록 | [x] |

---

## 5. 실험 결과 및 의사결정 기록

### 5.0 신용 점수 예측 — Lasso 규제 회귀 (요구사항 4)

입력 변수 6개(표준화)로 `credit_score`를 예측했습니다. Alpha 세 값의 계수 변화 그래프는 `notebooks/02_credit_score_regression.ipynb` 셀 출력에 있습니다.

| 모델 | Train RMSE | Test RMSE | Train MAE | Test MAE | Train R² | Test R² | 0이 아닌 계수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LinearRegression (참고, Alpha=0) | 29.55 | 30.13 | 23.48 | 23.93 | 0.8625 | 0.8612 | 6 |
| Lasso Alpha=0.1 | 29.55 | 30.13 | 23.49 | 23.93 | 0.8625 | 0.8612 | 6 |
| Lasso Alpha=20 | 45.54 | 46.78 | 36.59 | 37.49 | 0.6734 | 0.6653 | 3 |
| Lasso Alpha=100 | 79.69 | 80.87 | 63.98 | 64.73 | 0.0000 | -0.0004 | 0 |

- Alpha=20에서 실제 영향이 없는 `age`, `spending_score`, `credit_card_count` 계수가 정확히 0이 되고, `annual_income`, `debt_ratio`, `overdue_count_6m` 3개만 남습니다. Alpha=100에서는 모든 계수가 0이 되어 평균만 예측합니다.
- Train과 Test 오차 차이가 매우 작아(RMSE 29.55 vs 30.13) 과대적합이 거의 없으므로, 이 데이터에서는 규제가 Test 오차를 줄이는 효과가 보이지 않고 변수 선택 효과만 확인됩니다.

### 5.1 모델 성능 비교표 (요구사항 6)

동일한 Test Set(`2,000건`, `random_state=42`, `80:20` 층화 분할, `credit_score` 제외 입력 변수 6개)에서의 성능 비교입니다.

- Random Forest 튜닝: `GridSearchCV` 12개 조합 (`n_estimators=[100, 200]`, `max_depth=[6, 10, None]`, `min_samples_leaf=[2, 5]`, 5-Fold CV, `scoring='average_precision'`)
- 최적 하이퍼파라미터: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=5` (5-Fold CV PR-AUC `0.6736`)

| 모델 | 구분 | Accuracy | F1-Score | AUC (ROC-AUC) | PR-AUC |
|---|---|---:|---:|---:|---:|
| 규칙 기반 베이스라인 | 규칙 기반 | 0.6775 | 0.4120 | 0.7916 | 0.2553 |
| Logistic Regression (`class_weight='balanced'`) | 단일 모델 | 0.8785 | 0.6335 | 0.9505 | 0.6876 |
| Decision Tree (`class_weight='balanced'`) | 단일 모델 | 0.8510 | 0.5815 | 0.9336 | 0.6204 |
| Random Forest (`SMOTE`, 참고) | 앙상블 | 0.8800 | 0.6308 | 0.9406 | 0.6284 |
| **Random Forest (`GridSearchCV` 튜닝, 최종)** | **앙상블** | **0.9025** | **0.6585** | **0.9424** | **0.6666** |

> 참고: 규칙 기반 모델은 확률값이 없어 0/1 예측값으로 AUC를 계산했습니다.

### 5.2 비용 기반 승인 정책 및 배포 정책 선정 (요구사항 7)

분석 코드와 그래프는 `notebooks/04_cost_policy_and_export.ipynb`에 있습니다.

#### (1) 오류 비용 — 임계값 탐색과 Test 결과를 보기 전에 정함

비용 단위는 **만원 / 신청 1건**이며, 맞게 판정한 건(정상 승인, 연체 거절)의 비용은 0입니다.

| 판정 결과 | 비용 | 넣은 항목과 이유 |
|---|---:|---|
| 잘못 승인 (실제 연체를 승인) | **500** | 대출 1건을 1,000만원으로 가정했습니다. 연체가 나면 추심과 담보로 일부를 회수하더라도 원금의 약 절반과 받기로 한 이자를 잃는다고 보고, 원금 손실 + 이자 손실을 합쳐 500으로 정했습니다. |
| 잘못 거절 (실제 정상을 거절) | **50** | 같은 1,000만원 대출에서 1년간 얻었을 순이자 수익(약 5%)을 놓친 기회비용입니다. 원금은 잃지 않으므로 잘못 승인의 1/10로 두었습니다. |
| 보류 (수동 심사로 넘김) | **10** | 과제 가정대로 보류는 수동 심사 비용만 듭니다. 심사역이 서류를 검토하고 판단하는 시간의 인건비를 10으로 잡았습니다. |

- **수동 심사 여력**: 심사 인력이 신청 5건 중 1건까지 볼 수 있다고 가정해 **보류율 20% 이하**를 임계값 탐색 조건으로 두었습니다.

#### (2) 임계값 — Train Set 5-Fold 교차 검증 예측값(OOF)으로 결정

| 정책 | 결정한 임계값 | Train OOF 기대 손실 |
|---|---|---:|
| 임계값 하나 | 연체 확률 `< 0.21` 승인, 나머지 거절 | 10.82 |
| **임계값 둘 (배포)** | **`< 0.11` 승인, `0.11 ~ 0.63` 보류, `> 0.63` 거절** | **5.83** (보류율 19.9%) |

- 같은 하이퍼파라미터의 Random Forest를 Train Set에서 5-Fold로 다시 학습해, 각 신청을 자신을 보지 않은 모델로 예측한 확률로 0.01 간격의 모든 조합을 탐색했습니다. Test Set은 쓰지 않았습니다.
- 임계값 결정 이유:
  - 잘못 승인이 잘못 거절보다 10배 비싸서, 기본값 0.5보다 훨씬 낮은 확률에서부터 거절하거나 보류하는 것이 손실이 적습니다. 임계값 하나 정책의 최적점이 0.21로 내려온 이유입니다.
  - 보류(10)는 잘못 거절(50)보다 싸고 잘못 승인(500)보다 훨씬 싸므로, 모델이 확신하지 못하는 0.11~0.63 구간은 사람에게 넘기는 편이 이득입니다.
  - 선택된 조합의 보류율(19.9%)이 상한 20%에 붙어 있어, 심사 여력이 실제 제약으로 작동했습니다.
- 정한 임계값은 Test Set에 한 번만 적용했고, 결과를 본 뒤 다시 조정하지 않았습니다.

#### (3) Test Set 정책 비교표 (같은 비용 500 / 50 / 10)

승인율·보류율·거절률은 %, 기대 손실은 Test Set(2,000건) 신청 1건당 평균 비용(만원)입니다.

| 정책 | 승인율 | 보류율 | 거절률 | 기대 손실 | 잘못 승인 | 잘못 거절 | 보류 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 규칙 기반 베이스라인 | 57.15 | 0.00 | 42.85 | 19.27 | 14건 | 631건 | 0건 |
| RF 임계값 하나 0.5 (기본값) | 83.45 | 0.00 | 16.55 | 16.58 | 52건 | 143건 | 0건 |
| RF 임계값 하나 0.21 | 73.65 | 0.00 | 26.35 | 12.95 | 21건 | 308건 | 0건 |
| **RF 임계값 둘 0.11 / 0.63 (배포)** | **66.60** | **20.10** | **13.30** | **6.41** | **8건** | **96건** | **402건** |

#### (4) 배포 정책과 선정 이유

**배포 정책: Random Forest 임계값 둘 (승인 < 0.11, 보류 0.11~0.63, 거절 > 0.63)** — `model.joblib`에 저장되어 API가 이 기준으로 판정합니다.

1. **기대 손실이 가장 낮습니다.** 6.41만원/건으로 임계값 하나(0.21) 정책의 절반 이하이고, 가장 비싼 잘못 승인이 8건으로 줄었습니다.
2. **보류율이 심사 여력 수준입니다.** Test 보류율은 20.10%로 상한을 0.1%p 넘었지만, 임계값은 Train OOF로 정하고 Test 결과를 본 뒤 조정하지 않는다는 원칙에 따라 그대로 두었습니다. 운영 중 보류율이 계속 20%를 넘으면 심사 인력을 늘리거나 다음 학습 때 임계값을 다시 정합니다.
3. **공정성(fairness, bias) 고려**
   - Test Set 연령대별 거절률은 20~34세 14.83%, 35~49세 12.66%, 50~69세 12.61%입니다. 정상 고객 중 거절 비율은 5.69%, 4.92%, 5.70%로 차이가 작고, 20~34세 거절률이 조금 높은 것은 실제 연체율(13.18%)이 가장 높은 것으로 대부분 설명됩니다.
   - 그러나 `age`는 데이터 생성 규칙상 연체와 무관한데도 변수 중요도 0.042(6개 중 5위)를 받았고, Test Set의 나이를 모두 중앙값으로 바꾸면 판정 63건(3.15%)이 바뀝니다. 나이 때문에 판정이 달라지는 신청이 있다는 뜻이므로 bias 위험이 있습니다.
   - 바뀌는 63건은 모두 승인↔보류, 보류↔거절 같은 경계 이동이고 승인↔거절로 뒤집힌 건은 없습니다. 보류 구간이 있는 정책은 이런 경계 신청을 사람이 다시 보게 되므로, 보류 없는 정책보다 `age`로 인한 bias를 걸러 낼 기회가 많다는 점도 이 정책을 고른 이유입니다.
   - 과제 조건에 따라 입력 변수 6개와 API 입력은 그대로 두고, 운영에서는 연령대별 승인·거절률을 정기적으로 점검하고, 보류 건 수동 심사에서는 소득·부채·연체 이력을 근거로 판단하며, 다음 모델에서 `age`를 뺀 모델을 비교 검토합니다.

#### (5) 비용 민감도 — 다른 정책이 나아지는 비용 가정

임계값은 고정하고 비용만 바꿔 같은 Test Set 판정 결과의 기대 손실을 다시 계산했습니다(잘못 거절 50 고정). 칸은 가장 손실이 낮은 정책입니다.

| 잘못 승인 \ 보류 비용 | 5 | 10 | 20 | 30 | 50 | 80 |
|---|---|---|---|---|---|---|
| 100 | 임계값 둘 | 임계값 둘 | 0.5 | 0.5 | 0.5 | 0.5 |
| 200 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 0.5 | 0.5 | 0.5 |
| 300 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 0.21 | 0.21 |
| **500** | 임계값 둘 | **임계값 둘** | 임계값 둘 | 임계값 둘 | 0.21 | 0.21 |
| 800 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 0.21 |
| 1000 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 임계값 둘 | 0.21 |

- **보류 비용이 50만원 이상**(잘못 승인 300~500 기준)이면 보류 없는 **임계값 하나 0.21** 정책이 낫습니다. 수동 심사가 잘못 거절만큼 비싸지면 사람에게 넘길 이유가 사라집니다.
- **잘못 승인 비용이 200만원 이하**(회수율이 높음)이고 보류 비용이 20~30만원 이상이면, 더 많이 승인하는 **기본값 0.5** 정책이 낫습니다.
- 정한 비용(500 / 50 / 10) 근처에서는 보류 비용이 30까지 올라도 임계값 둘 정책이 1위라, 비용 추정이 조금 틀려도 결론이 쉽게 바뀌지 않습니다.

### 5.3 예측 API 테스트 및 데이터 드리프트 기준 (요구사항 8)

서버는 시작할 때 `model.joblib`에서 Random Forest 파이프라인(전처리 포함), 승인 임계값 `0.11`, 거절 임계값 `0.63`, 입력 범위, Train Set 변수별 평균·표준편차를 읽습니다. 연체 확률이 `0.11` 미만이면 `approve`, `0.63` 초과면 `reject`, 그 사이면 `hold`입니다.

#### 입력 검증 (Pydantic `Field(ge, le)` + `extra="forbid"`)
- 범위: `finance_data.csv` 전체의 변수별 최솟값·최댓값 (`age` 20~69, `annual_income` 1500~12058, `spending_score` 1~99, `debt_ratio` 0~1, `credit_card_count` 1~9, `overdue_count_6m` 0~4)
- 검증에 실패하면 모델을 호출하지 않고 422로 거절하며, `decisions.jsonl`에도 기록하지 않습니다.

```text
POST /predict  {"age":35,"annual_income":7000,"spending_score":50,"debt_ratio":0.2,"credit_card_count":3,"overdue_count_6m":0}
200  {"probability":0.0032,"decision":"approve"}
POST /predict  {"age":50,"annual_income":3500,"spending_score":60,"debt_ratio":0.6,"credit_card_count":4,"overdue_count_6m":1}
200  {"probability":0.6033,"decision":"hold"}
POST /predict  {"age":45,"annual_income":2200,"spending_score":40,"debt_ratio":0.9,"credit_card_count":5,"overdue_count_6m":3}
200  {"probability":0.965,"decision":"reject"}

POST /predict  (age 를 15 로 바꿈)             422  body.age Input should be greater than or equal to 20
POST /predict  (debt_ratio 를 1.5 로 바꿈)     422  body.debt_ratio Input should be less than or equal to 1
POST /predict  (debt_ratio 를 뺌)              422  body.debt_ratio Field required
POST /predict  (age 를 "abc" 로 바꿈)          422  body.age Input should be a valid integer, unable to parse string as an integer
POST /predict  (credit_score 열을 더함)         422  body.credit_score Extra inputs are not permitted
```

#### 데이터 드리프트 점검 (`GET /drift`)
- 측정 방법: 변수별 `(최근 요청 평균 − Train 평균) / Train 표준편차` → 단위는 **Train 표준편차**
- 점검할 최근 요청 수: `decisions.jsonl`의 최근 **100건** (더 적으면 있는 만큼)
- 판정 기준: `|드리프트| ≥ 0.5` 이면 `drifted: true`로 표시

서버 시작 직후(기록 없음):

```text
{"checked_requests":0,"window":100,"method":"(최근 평균 - 학습 평균) / 학습 표준편차","unit":"학습 표준편차","threshold":0.5,"features":[],"drifted_features":[]}
```

부채 비율 0.6 이상이고 최근 6개월 연체가 1회 이상인 Test Set 신청 100건을 보낸 뒤 (`curl -s http://localhost:8000/drift` 원문):

```text
$ curl -s http://localhost:8000/drift
{"checked_requests":100,"window":100,"method":"(최근 평균 - 학습 평균) / 학습 표준편차","unit":"학습 표준편차","threshold":0.5,"features":[{"feature":"overdue_count_6m","train_mean":0.5061,"recent_mean":1.2,"drift_std":0.9679,"drifted":true},{"feature":"debt_ratio","train_mean":0.5009,"recent_mean":0.7703,"drift_std":0.9362,"drifted":true},{"feature":"age","train_mean":44.7638,"recent_mean":43.71,"drift_std":-0.0733,"drifted":false},{"feature":"credit_card_count","train_mean":5.0163,"recent_mean":4.86,"drift_std":-0.0607,"drifted":false},{"feature":"annual_income","train_mean":5036.5544,"recent_mean":5080.5,"drift_std":0.0226,"drifted":false},{"feature":"spending_score","train_mean":49.7524,"recent_mean":49.66,"drift_std":-0.0032,"drifted":false}],"drifted_features":["overdue_count_6m","debt_ratio"]}
```

위 응답을 표로 정리하면 다음과 같습니다:

```text
GET /drift  (최근 요청 100건, 기준 |drift| >= 0.5)
변수                  학습 평균   최근 평균   드리프트(학습 표준편차 단위)
overdue_count_6m        0.51       1.20       0.97   DRIFT
debt_ratio              0.50       0.77       0.94   DRIFT
age                    44.76      43.71      -0.07
credit_card_count       5.02       4.86      -0.06
annual_income        5036.55    5080.50       0.02
spending_score         49.75      49.66      -0.00
drifted_features: ["overdue_count_6m", "debt_ratio"]
```

- `decisions.jsonl`에는 103건이 기록되어 있지만 `/drift`는 최근 100건만 점검합니다(`checked_requests: 100`). 422로 거절된 요청은 기록되지 않습니다.

#### 드리프트 기준을 정한 이유
- **측정 방법 (평균 이동량, 학습 표준편차 단위)**: 변수마다 단위가 달라(소득은 만원, 부채 비율은 0~1) 평균 차이를 그대로 비교할 수 없습니다. Train 표준편차로 나누면 모든 변수를 같은 잣대로 비교할 수 있고, 기준 통계(평균·표준편차)가 이미 `model.joblib`에 저장되어 서버가 바로 계산할 수 있습니다.
- **최근 요청 100건**: 요청이 너무 적으면 평균이 우연히 크게 흔들립니다. 100건이면 평균의 우연한 흔들림(표준오차)이 약 `1/√100 = 0.1` 표준편차로 충분히 작고, 너무 많이 모으지 않아 분포 변화를 빨리 알아챌 수 있습니다. 요청이 100건보다 적으면 있는 만큼 점검합니다.
- **판정 기준 |드리프트| ≥ 0.5**: 100건 기준 우연한 흔들림(0.1)의 5배라, 기준을 넘으면 우연이 아니라 입력 분포가 실제로 바뀐 것으로 볼 수 있습니다. 0.5 표준편차는 일반적으로 '중간 크기' 차이로 보는 수준이며, 모델의 판정 경계를 크게 움직일 만한 변화만 경보로 잡고 작은 흔들림에는 반응하지 않도록 했습니다.
- **드리프트의 영향**: 위 점검에서는 `overdue_count_6m`과 `debt_ratio`가 학습 때보다 약 1 표준편차 높아졌습니다. 두 변수는 연체를 실제로 좌우하는 변수라, 이런 신청이 계속 들어오면 보류·거절이 늘어 심사 여력(보류율 20%)을 넘을 수 있고, 학습 때와 다른 고객층이라 모델 확률과 임계값의 신뢰도도 떨어집니다. 기준을 넘는 변수가 지속되면 최근 데이터로 재학습하고 임계값을 다시 정해야 합니다.

---

## 6. 프로젝트 결론

이 프로젝트를 통해 **정확도가 높은 모델을 만드는 것만으로는 대출 심사 문제를 해결할 수 없으며, 데이터 누수 없는 검증 → 오류 비용과 운영 제약에 맞춘 정책 설계 → 배포 후 입력 검증·공정성·드리프트 모니터링**까지 이어져야 실무에서 동작하는 의사결정 시스템이 된다는 점을 확인했습니다.

1. **규칙 기반 대비 머신러닝의 정량적 이점**: 규칙 기반 베이스라인은 정상 고객 오거절이 많아(F1 `0.4120`, AUC `0.7916`) 비용 손실이 컸습니다. 데이터 누수 없이 `ColumnTransformer`/`Pipeline`과 `class_weight='balanced'`로 학습·튜닝한 Random Forest는 동일 Test Set에서 Accuracy `0.9025`, F1 `0.6585`, ROC-AUC `0.9424`, PR-AUC `0.6666`으로 크게 개선되었습니다. 또한 Lasso 규제 회귀(`Alpha=20`)와 변수 중요도 분석 모두 `annual_income`, `overdue_count_6m`, `debt_ratio` 3개 변수가 핵심 요인임을 일관되게 보여 주었습니다.
2. **오류 비용 기반 2-임계값 정책의 효과**: 잘못 승인(`500만원`)이 잘못 거절(`50만원`)보다 10배 비싸고 보류 수동 심사(`10만원`)가 훨씬 저렴한 구조에서는 기본 임계값 `0.5`(기대 손실 `16.58만원/건`)가 비효율적입니다. Train 5-Fold OOF로 수동 심사 여력(보류율 20% 이하)을 반영해 정한 **2-임계값 정책(`승인 < 0.11`, `보류 0.11~0.63`, `거절 > 0.63`)**은 Test Set 1회 평가에서 기대 손실을 **`6.41만원/건`**으로 규칙 기반(`19.27`)의 1/3, 단일 최적 임계값(`12.95`)의 절반 이하로 낮추고 잘못 승인을 52건에서 8건으로 줄였습니다. 다만 보류 비용이 50만원 이상이거나 회수율이 높아 잘못 승인 비용이 크게 낮아지면 단일 임계값 정책이 더 유리해지므로, 비용 가정 변화에 맞춰 정책을 재검토해야 합니다.
3. **공정성과 운영 모니터링(서빙)**: `age`는 데이터 생성 규칙상 연체와 무관하지만 모델이 소폭 반영(중요도 `0.0423`, 중립화 시 경계 판정 3.15% 변동)하므로, 보류 구간 수동 심사와 정기적인 연령대별 지표 점검, 추후 `age` 제외 모델 비교가 필요합니다. 또한 FastAPI 예측 서버(`app.py`)에 입력 검증(422 차단), 판정 로깅(`decisions.jsonl`), 최근 100건 기준 드리프트 점검(`GET /drift`, `|drift| ≥ 0.5` 표준편차)을 갖춰, 고위험 신청 유입 시 핵심 변수의 분포 변화를 조기에 감지하고 재학습·임계값 재조정 시점을 판단할 수 있는 운영 기반을 완성했습니다.
