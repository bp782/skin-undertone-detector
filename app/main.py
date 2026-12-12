import json
import logging
import os
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .monitoring import DriftMonitor, LATENCY, REQUESTS
from .pipeline import PipelineError, analyze

logging.basicConfig(level=logging.INFO, format="%(message)s")  # JSON lines -> CloudWatch / HF logs
log = logging.getLogger("skin")
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Skin undertone & depth", version="0.1.0")
monitor = DriftMonitor(os.getenv("DATA_DIR", "/tmp/skinmon"))


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui/")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/analyze")
def analyze_endpoint(file: UploadFile = File(...), ref_bbox: str | None = Form(None)):
    """ref_bbox: 'x,y,w,h' (0-1, relative to the upright image) around a white paper in frame."""
    t0 = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large (10 MB max)")
    try:
        result, timings = analyze(data, ref_bbox)
    except PipelineError as e:
        REQUESTS.labels("rejected", "none").inc()
        log.info(json.dumps({"event": "rejected", "reason": str(e)}))
        raise HTTPException(422, str(e))

    for stage, secs in timings.items():
        LATENCY.labels(stage).observe(secs)
    total = time.perf_counter() - t0
    LATENCY.labels("total").observe(total)
    REQUESTS.labels("ok", result["calibration"]["mode"]).inc()

    feats = {**result["lab"], "cast_strength": result["calibration"]["cast_strength"]}
    monitor.observe(feats)
    # Features only -- never log or store the image itself (biometric/privacy).
    log.info(json.dumps({"event": "analyze", "latency_ms": round(total * 1000, 1),
                         "mode": result["calibration"]["mode"], **feats,
                         "undertone": result["undertone"], "fitz": result["fitzpatrick_estimate"]}))
    result["latency_ms"] = round(total * 1000, 1)
    return result


app.mount("/ui", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="ui")
