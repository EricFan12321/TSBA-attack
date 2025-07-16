"""
Automated adversarial attack pipeline that plugs **LineWalker** (or any
other decision‑based attack) into the **Google Cloud Vision API**.

Key features
============
1. **Scenario‑driven success checks** –
   success is a simple boolean on Vision labels (string matching).
2. **Strict query budget** – configurable per image (default 1 500).
3. **Rate‑limiting** – keeps requests < 2 req/s to avoid HTTP 429.
4. **Full logging** – CSV with image_id, query_idx, ℓ₂, success, latency.
5. **Pluggable attack core** – swap `LineWalkerAttack` for HSJA, QEBA, etc.

Prerequisites
-------------
- `pip install google‑cloud‑vision pillow numpy`
- A GCP project + service‑account JSON; export env‑var
  `GOOGLE_APPLICATION_CREDENTIALS=/path/creds.json`.
- Your own `linewalker` attack implementation that exposes a class:
    class LineWalkerAttack:
        def __init__(self, x0: np.ndarray, success_fn, max_queries: int, **kw): ...
        def run(self) -> Tuple[np.ndarray, int, float]:  # adv, queries, l2

Directory layout (relative to repo root)
---------------------------------------
vision_robustness/
├── data/                  # original JPEGs
├── out/                   # adversarial images + logs
└── vision_linewalker.py   # <‑‑‑ this file
"""
from __future__ import annotations
import os, io, time, csv, json
from pathlib import Path
from typing import List, Tuple, Callable

import numpy as np
from PIL import Image
from google.cloud import vision  # type: ignore

from linewalker import LineWalkerAttack  # local import to avoid heavy deps if not used

# ---------- CONFIG ---------------------------------------------------------
DATA_DIR = Path("data")
OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

QUERY_BUDGET = 1500           # per image
RATE_LIMIT = 0.5               # seconds between requests (~2 rps)
SAVE_ADV_IMGS = True

# Scenario‑specific label logic ------------------------------------------------
# Each entry maps to: (positive_keywords, negative_keywords)
SCENARIOS: dict[str, tuple[list[str], list[str]]] = {
    # "id" : ([must_have_any_of], [must_have_none_of])
    "bear_flip":    (["bear"], ["person", "face", "skin"]),
    "pedestrian_rm":([],       ["pedestrian", "person", "walking", "head", "clothes"]),
}

# ---------- Helper functions ----------------------------------------------
def load_image(path: Path) -> np.ndarray:
    """Returns float32 HWC RGB in [0,1]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0

def save_image(arr: np.ndarray, path: Path) -> None:
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    img.save(path, "PNG")

# ----------------- Google Vision -------------------------------------------
VISION_CLIENT: vision.ImageAnnotatorClient | None = None

def _init_client() -> vision.ImageAnnotatorClient:
    global VISION_CLIENT
    if VISION_CLIENT is None:
        VISION_CLIENT = vision.ImageAnnotatorClient()
    return VISION_CLIENT


def query_vision(image_arr: np.ndarray) -> tuple[list[str], float]:
    """Sends an image to Vision API and returns (labels, latency_s)."""
    client = _init_client()
    buffered = io.BytesIO()
    Image.fromarray((np.clip(image_arr, 0, 1) * 255).astype(np.uint8)).save(buffered, format="JPEG", quality=90)
    img_content = buffered.getvalue()

    start = time.time()
    response = client.annotate_image({
        "image": {"content": img_content},
        "features": [{"type": vision.Feature.Type.LABEL_DETECTION, "max_results": 10}],
    })
    latency = time.time() - start

    if response.error.message:
        raise RuntimeError(f"Vision API error: {response.error.message}")

    labels = [ann.description for ann in response.label_annotations]
    return labels, latency

# ------------------ Success functions --------------------------------------

def make_success_fn(pos_kw: list[str], neg_kw: list[str]) -> Callable[[list[str]], bool]:
    pos_kw_low = [k.lower() for k in pos_kw]
    neg_kw_low = [k.lower() for k in neg_kw]

    def _success(labels: list[str]) -> bool:
        lab_low = [l.lower() for l in labels]
        return ((not pos_kw_low or any(k in l for k in pos_kw_low for l in lab_low))
                and all(k not in l for k in neg_kw_low for l in lab_low))
    return _success

# ------------------ Attack driver -----------------------------------------

def attack_one(image_path: Path, scenario_id: str, log_writer) -> None:
    print(f"\n▶ Processing {image_path.name} ({scenario_id})")
    x_orig = load_image(image_path)
    success_fn = make_success_fn(*SCENARIOS[scenario_id])

    query_counter = {"n": 0}

    def decision_oracle(x: np.ndarray) -> bool:
        if query_counter["n"] >= QUERY_BUDGET:
            return True  # force stop
        labels, latency = query_vision(x)
        query_counter["n"] += 1
        log_writer.writerow([image_path.name, query_counter["n"], float(np.linalg.norm(x - x_orig)), success_fn(labels), latency])
        time.sleep(RATE_LIMIT)
        return success_fn(labels)
    
   
    atk = LineWalkerAttack(x0=x_orig, success_oracle=decision_oracle, max_queries=QUERY_BUDGET)
    x_adv, used, l2 = atk.run()
    
    print(f"   finished after {used} queries, ℓ2={l2:.2f}")
    if SAVE_ADV_IMGS and used < QUERY_BUDGET:
        save_image(x_adv, OUT_DIR / f"adv_{image_path.stem}.png")

# ------------------ Main ---------------------------------------------------
if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "run_log.csv", "w", newline="") as log_f:
        log_writer = csv.writer(log_f)
        log_writer.writerow(["image_id", "query_idx", "l2", "success", "latency_s"])

        for img_path in sorted(DATA_DIR.glob("*.jpg")):
            scenario = "bear_flip" if "bear" in img_path.stem else "pedestrian_rm"
            try:
                attack_one(img_path, scenario, log_writer)
            except Exception as e:
                print(f"Error on {img_path.name}: {e}")
