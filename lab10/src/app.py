# run from repo root: uvicorn app:app --app-dir lab10/src
import json
import os
import time
from datetime import datetime, timezone
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from preprocess import check_input, softmax, input_hash

MODEL = os.environ.get("MODEL_PATH", "lab10/model/model.onnx")
LOG = os.environ.get("LOG_PATH", "lab10/logs/requests.jsonl")

# loaded once when the server starts
session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
os.makedirs(os.path.dirname(LOG), exist_ok=True)
app = FastAPI()


class Item(BaseModel):
    image: list


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": "body must be {\"image\": 28x28 list}"})


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/predict")
def predict(item: Item):
    start = time.perf_counter()
    try:
        x = check_input(item.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    out = session.run(None, {"x": x.reshape(1, 1, 28, 28)})[0]
    probs = softmax(out)[0]
    latency = (time.perf_counter() - start) * 1000
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "input_hash": input_hash(x),
        "prediction": int(probs.argmax()),
        "confidence": round(float(probs.max()), 4),
        "latency_ms": round(latency, 3),
        # needed for drift detection, the image itself is not stored
        "input_mean": round(float(x.mean()), 4),
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
    return {"probabilities": probs.tolist(), "prediction": row["prediction"]}
