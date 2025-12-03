# Q1: What is the purpose of this experiment?
# A1: To test the performance of the LineWalker attack against real online models and compare it with 

# Q2: workflow of this experiment?
'''
-----dataset
|----models
|----attacks
-----results
'''
#----------------------------------Datasets----------------------------------------------
# Q1: What datasets do we use?
# Use any face dataset with multiple images per identity, e.g. your own collected set, LFW-style data, VGGFace2, CASIA, etc.

#------------------------------------Models----------------------------------------------
# Q1: What online models do we use, and why?
# We use two models: Face++ and Azure 
# Because these two models are popular(add citations here)

# Q2: How does Face++ work? What is the input and output? 
# Face++ has many features, we are going to use for Face Comparing(whether the clean image and adversarial image belong the same person)
# Untargeted verification attack: make the genuine pair be classified as “not the same person”.
# Targeted impersonation: make an impostor image be accepted as the target identity.

# Q3: How does Azure work? What is the input and output? 
# same as the Face++

#------------------------------------Attacks----------------------------------------------
#Q1: What attacks should we use?
#A1: LineWalker attack, baseline attacks()


#------------------------------------Results----------------------------------------------
# Q1: What would the results look like?
# 1 clean image, 1 adversarial image, L2 norm for each attack, classification result

# given to the attack: query budget

# Q5: what model do we use to generate adversarial example: we use the output of the target model to update our adversarial example


"""
Directory layout (relative to repo root)
---------------------------------------
vision_robustness/
├── data/                  # original JPEGs
├── out/                   # adversarial images + logs
└── vision_linewalker.py   # <‑‑‑ this file
"""
from __future__ import annotations
import os, io, time, csv, json
import numpy as np

from pathlib import Path
from typing import List, Tuple, Callable
from PIL import Image
from google.cloud import vision  # type: ignore
from LineWalker import LineWalker  # local import to avoid heavy deps if not used

from robustbench.utils import load_model
from foolbox import PyTorchModel

model_std = load_model('Standard_R50', dataset='imagenet', threat_model='Linf')
fmodel = PyTorchModel(model_std, bounds=(0, 1))
# ---------- CONFIG ---------------------------------------------------------
DATA_DIR = Path("./data/experiment3_data")   # the path of images is 'data'
OUT_DIR = Path("./data/experiment3_out")     # the path of ouput is 'out'
OUT_DIR.mkdir(exist_ok=True)              

QUERY_BUDGET = 1500           # 1500 queries per image
RATE_LIMIT = 0.5               # seconds between requests (2 queries/second)
SAVE_ADV_IMGS = True                     

# Scenario‑specific label logic ------------------------------------------------
# Each entry maps to: (positive_keywords, negative_keywords)
SCENARIOS: dict[str, tuple[list[str], list[str]]] = {
    # "id" : ([must_have_any_of], [must_have_none_of])
    "bear_flip":    (["bear"], ["person", "face", "skin"]),
    "pedestrian_rm":([],       ["pedestrian", "person", "walking", "head", "clothes"]),
}

# ---------- Helper functions ----------------------------------------------
# what do those functions do? 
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
    print("Querying Google Vision API...")
    client = _init_client()
    buffered = io.BytesIO()
    Image.fromarray((np.clip(image_arr, 0, 1) * 255).astype(np.uint8)).save(buffered, format="JPEG", quality=90)
    img_content = buffered.getvalue()

    start = time.time()
    try:
        response = client.annotate_image({
            "image": {"content": img_content},
            "features": [{"type": vision.Feature.Type.LABEL_DETECTION, "max_results": 10}],
        })
    except Exception as e:
        print(f"Exception during Vision API call: {e}")
        raise
    latency = time.time() - start

    if response.error.message:
        print(f"Vision API error: {response.error.message}")
        raise RuntimeError(f"Vision API error: {response.error.message}")

    labels = [ann.description for ann in response.label_annotations]
    print(f"Labels received: {labels}")
    return labels, latency
def make_success_fn(positive_keywords, negative_keywords):
    """
    Returns a function that takes a list of labels and returns True if:
    - Any positive keyword is present in labels
    - AND none of the negative keywords is present in labels
    """
    def success_fn(labels):
        has_positive = any(pk in labels for pk in positive_keywords) if positive_keywords else True
        has_negative = any(nk in labels for nk in negative_keywords) if negative_keywords else False
        return has_positive and not has_negative
    return success_fn
def attack_one(image_path: Path, scenario_id: str, log_writer) -> None:
    print(f"\n▶ Processing {image_path.name} ({scenario_id})")
    x_orig = load_image(image_path)
    print("Loaded image.")
    success_fn = make_success_fn(*SCENARIOS[scenario_id])

    query_counter = {"n": 0}

    def decision_oracle(x: np.ndarray) -> bool:
        if query_counter["n"] >= QUERY_BUDGET:
            print("Query budget reached.")
            return True  # force stop
        labels, latency = query_vision(x)
        query_counter["n"] += 1
        log_writer.writerow([image_path.name, query_counter["n"], float(np.linalg.norm(x - x_orig)), success_fn(labels), latency])
        time.sleep(RATE_LIMIT)
        return success_fn(labels)
    
    print("Starting LineWalkerAttack...")
    attack = LineWalker()
    adv_images = attack(fmodel, images, labels)
    print(f"LineWalkerAttack finished: {used} queries, l2={l2}")
    if SAVE_ADV_IMGS and used < QUERY_BUDGET:
        save_image(x_adv, OUT_DIR / f"adv_{image_path.stem}.png")

if __name__ == "__main__":
    print("Starting experiment3.py main loop")
    labels = ["bear"]  # or whatever label is appropriate for the image/scenario
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "run_log.csv", "w", newline="") as log_f:
        log_writer = csv.writer(log_f)
        log_writer.writerow(["image_id", "query_idx", "l2", "success", "latency_s"])
        images = list(sorted(DATA_DIR.glob("*.jpg")))
        print(f"Found {len(images)} images in {DATA_DIR}")
        for img_path in images:
            scenario = "bear_flip" if "bear" in img_path.stem else "pedestrian_rm"
            try:
                attack_one(img_path, scenario, log_writer)
            except Exception as e:
                print(f"Error on {img_path.name}: {e}")
