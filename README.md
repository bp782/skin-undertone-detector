---
title: Skin Undertone
sdk: docker
app_port: 7860
---
# Skin undertone + depth (CIELAB, white-reference calibrated)

## Run
    docker build -t skin . && docker run -p 7860:7860 -v skin_data:/data skin
    curl -F file=@selfie.jpg -F ref_bbox=0.05,0.70,0.25,0.25 localhost:7860/analyze
    curl localhost:7860/metrics

## Calibration modes (best -> worst)
1. paper  – `ref_bbox` around plain white paper in the same frame/light. Fixes cast + exposure. Depth reliable.
2. sclera – automatic. Fixes cast only (sclera is not truly white). Undertone OK, depth NOT reliable.
3. gray_world – last resort, whole-image mean. Low quality.

## Deploy
- Hugging Face Spaces: new Space -> Docker SDK -> push this repo (the YAML header above is required).
- EC2: t3.medium, install Docker, `docker run -d -p 80:7860 -v /srv/skin:/data skin`; Docker logs -> CloudWatch agent.
- Lambda: possible with a container image + Mangum, but MediaPipe is heavy and drift state is not persistent;
  prefer EC2/App Runner/ECS, or write drift state to S3/CloudWatch.

## Before trusting outputs
- Thresholds in `colorscience.py` (HUE_*, OLIVE_A_MAX) are PLACEHOLDERS. Fit on labeled data.
- Draw the landmark masks on a few faces to verify the index sets in `face.py`.
- Drift baseline auto-bootstraps from the first 500 requests; replace with a curated `baseline.json`.

## Web UI
Open `/ui/` (the root `/` redirects there). Pick a photo, drag a box over the white paper, Analyze.

## Evaluation
    python -m scripts.evaluate labels.csv --root photos/ --fit --out report.json
Reports undertone accuracy/macro-F1/confusion (overall and per calibration mode), Fitzpatrick MAE (paper-calibrated only),
cross-image consistency per `subject_id` (mean/p95 ΔE76), and fitted hue thresholds. Fit on a train split, report on a held-out split.
