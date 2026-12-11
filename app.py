# 대출 심사 예측 API 서버
# - POST /predict : 입력 변수 6개 -> 연체 확률(probability)과 판정(decision: approve, hold, reject)
# - GET  /drift   : decisions.jsonl 최근 요청과 학습 데이터(Train Set)의 변수별 데이터 드리프트
# 실행: uvicorn app:app --port 8000

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DECISIONS_PATH = BASE_DIR / "decisions.jsonl"

# 드리프트 점검 설정 (근거는 README 5.3)
# 측정 방법: (최근 요청 평균 - 학습 평균) / 학습 표준편차  -> 단위: 학습 표준편차
DRIFT_WINDOW = 100     # 점검할 최근 요청 수 (요청이 더 적으면 있는 만큼)
DRIFT_THRESHOLD = 0.5  # |드리프트| >= 0.5 표준편차면 드리프트로 표시

# 앱이 시작할 때(모듈을 불러올 때) model.joblib 을 한 번 읽어 둔다.
# 입력 검증 범위(Field)도 여기 저장된 생성 데이터 전체의 최솟값, 최댓값으로 만든다.
ARTIFACT = joblib.load(MODEL_PATH)
MODEL = ARTIFACT["model"]
FEATURE_COLS: list[str] = ARTIFACT["feature_cols"]
FEATURE_BOUNDS: dict = ARTIFACT["feature_bounds"]
TRAIN_STATS: dict = ARTIFACT["train_feature_stats"]
APPROVE_THRESHOLD: float = ARTIFACT["approve_threshold"]
REJECT_THRESHOLD: float = ARTIFACT["reject_threshold"]

if APPROVE_THRESHOLD is None or REJECT_THRESHOLD is None:
    raise RuntimeError("model.joblib 에 임계값이 없습니다. 04_cost_policy_and_export.ipynb 를 먼저 실행하세요.")


def bounded(name: str, type_):
    """finance_data.csv 전체의 변수별 [최솟값, 최댓값] 범위를 가진 필드 타입"""
    b = FEATURE_BOUNDS[name]
    lo, hi = (int(b["min"]), int(b["max"])) if type_ is int else (b["min"], b["max"])
    return Annotated[type_, Field(ge=lo, le=hi)]


class LoanApplication(BaseModel):
    """신청 한 건의 입력 변수 6개 (finance_data.csv 의 열 이름과 같음)"""

    # 정해지지 않은 열(credit_score, is_overdue 등)이 있으면 422 로 거절
    model_config = ConfigDict(extra="forbid")

    age: bounded("age", int)
    annual_income: bounded("annual_income", float)
    spending_score: bounded("spending_score", int)
    debt_ratio: bounded("debt_ratio", float)
    credit_card_count: bounded("credit_card_count", int)
    overdue_count_6m: bounded("overdue_count_6m", int)


app = FastAPI(title="대출 심사 예측 API")
_log_lock = threading.Lock()


def decide(probability: float) -> str:
    # 낮은 확률부터 approve -> hold -> reject (04 노트북의 판정 규칙과 동일)
    if probability < APPROVE_THRESHOLD:
        return "approve"
    if probability > REJECT_THRESHOLD:
        return "reject"
    return "hold"


@app.post("/predict")
def predict(application: LoanApplication):
    features = application.model_dump()
    X = pd.DataFrame([features], columns=FEATURE_COLS)
    probability = float(MODEL.predict_proba(X)[0, 1])
    decision = decide(probability)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": features,
        "probability": probability,
        "decision": decision,
    }
    with _log_lock, DECISIONS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"probability": round(probability, 4), "decision": decision}


def read_recent_inputs(n: int) -> list[dict]:
    if not DECISIONS_PATH.exists():
        return []
    with _log_lock:
        lines = DECISIONS_PATH.read_text(encoding="utf-8").splitlines()
    inputs = []
    for line in lines:
        try:
            inputs.append(json.loads(line)["input"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue  # 깨진 줄은 건너뜀
    return inputs[-n:]


@app.get("/drift")
def drift():
    recent = read_recent_inputs(DRIFT_WINDOW)
    result = {
        "checked_requests": len(recent),
        "window": DRIFT_WINDOW,
        "method": "(최근 평균 - 학습 평균) / 학습 표준편차",
        "unit": "학습 표준편차",
        "threshold": DRIFT_THRESHOLD,
        "features": [],
        "drifted_features": [],
    }
    if not recent:
        return result

    recent_df = pd.DataFrame(recent, columns=FEATURE_COLS)
    rows = []
    for col in FEATURE_COLS:
        train_mean = TRAIN_STATS[col]["mean"]
        train_std = TRAIN_STATS[col]["std"]
        recent_mean = float(recent_df[col].mean())
        score = (recent_mean - train_mean) / train_std
        rows.append({
            "feature": col,
            "train_mean": round(train_mean, 4),
            "recent_mean": round(recent_mean, 4),
            "drift_std": round(score, 4),
            "drifted": abs(score) >= DRIFT_THRESHOLD,
        })
    rows.sort(key=lambda r: abs(r["drift_std"]), reverse=True)

    result["features"] = rows
    result["drifted_features"] = [r["feature"] for r in rows if r["drifted"]]
    return result
