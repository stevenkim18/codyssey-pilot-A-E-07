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
| 5 | 불균형 분류 (연체 위험 예측) | `notebooks/03_overdue_classification.ipynb` (셀 출력 그래프) | `credit_score` 제외 6개 변수, `class_weight='balanced'` 또는 `SMOTE`, Confusion Matrix / ROC-AUC / PR-AUC 그래프 및 수치 명시 | [ ] |
| 6 | 앙상블 튜닝과 비교표 | `notebooks/03_overdue_classification.ipynb`, `README.md` | Random Forest `GridSearchCV`(조합 12개 이하), 동일 Test Set에서 규칙 기반/단일 모델/RF의 Accuracy·F1·AUC 비교표 | [ ] |
| 7 | 비용 기반 정책 결정 | `notebooks/04_cost_policy_and_export.ipynb`, `README.md` | 결과 확인 전 3종 비용·근거 설정, Validation/CV 기반 2-임계값 탐색, Test Set 1회 평가, 정책 3개 이상 비교표(승인/보류/거절률, 기대 손실), 배포 정책·비용 민감도·공정성(`age`) 근거 | [ ] |
| 8 | 예측 API 서빙 및 드리프트 점검 | `model.joblib`, `app.py`, `decisions.jsonl`, `README.md` | `POST /predict` 판정 및 입력 검증(누락/형식/범위/extra 422), `decisions.jsonl` 기록, `GET /drift` 출력 원문 및 드리프트 기준·근거 기록 | [ ] |

---

## 5. 실험 결과 및 의사결정 기록

*(Phase 1 ~ Phase 7 진행에 따라 아래 섹션을 실제 실행 결과와 근거로 채웁니다.)*

### 5.1 모델 성능 비교표 (요구사항 6)
- 작성 예정

### 5.2 비용 기반 승인 정책 및 배포 정책 선정 (요구사항 7)
- 작성 예정

### 5.3 예측 API 테스트 및 데이터 드리프트 기준 (요구사항 8)
- 작성 예정
