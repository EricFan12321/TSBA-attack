# experiment3.py
from pathlib import Path
import numpy as np
from PIL import Image
import csv

# -------------------- IMPORT ONLINE APIs --------------------
from apis.facepp_api import facepp_verify
from apis.azure_api import azure_verify

# -------------------- IMPORT ATTACKS ------------------------
from attacks.boundary_attack import BoundaryAttack
from attacks.hsja import HSJA
from attacks.linewalker import LineWalkerAttack

# -------------------- CONFIG --------------------------------
DATA_DIR = Path("./data/experiment3_data")
OUT_DIR = Path("./data/experiment3_out")
OUT_DIR.mkdir(exist_ok=True)

REF_IMG_PATH = DATA_DIR / "ref.jpg"
PROBE_IMG_PATH = DATA_DIR / "probe.jpg"

QUERY_BUDGET = 1500
AZURE_THRESHOLD = 0.5   # example
SAVE_IMAGES = True

# -------------------- UTILS ---------------------------------
def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0

def save_image(x: np.ndarray, path: Path):
    img = Image.fromarray(np.clip(x * 255, 0, 255).astype(np.uint8))
    img.save(path)

def l2_norm(x, y):
    return np.linalg.norm(x - y)

# -------------------- ORACLES -------------------------------
def make_facepp_oracle(x_ref):
    def oracle(x_adv):
        """
        Return True if attack succeeds:
        i.e., Face++ says NOT same person
        """
        is_same = facepp_verify(x_ref, x_adv)
        return not is_same
    return oracle

def make_azure_oracle(x_ref):
    def oracle(x_adv):
        confidence = azure_verify(x_ref, x_adv)
        return confidence < AZURE_THRESHOLD
    return oracle

# -------------------- MAIN EXPERIMENT ------------------------
def run_single_model(model_name, oracle_fn, x_orig):
    results = []

    attacks = {
        "Boundary": BoundaryAttack(),
        "HSJA": HSJA(),
        "LineWalker": LineWalkerAttack(),
    }

    for attack_name, attack in attacks.items():
        print(f"\n▶ {model_name} | {attack_name} attack started")

        x_adv, queries = attack.run(
            x_orig=x_orig,
            decision_oracle=oracle_fn,
            query_budget=QUERY_BUDGET
        )

        success = oracle_fn(x_adv)
        dist = l2_norm(x_adv, x_orig)

        print(f"  success={success}, queries={queries}, l2={dist:.4f}")

        if SAVE_IMAGES:
            save_image(
                x_adv,
                OUT_DIR / f"{model_name}_{attack_name}.png"
            )

        results.append([
            model_name,
            attack_name,
            success,
            queries,
            dist
        ])

    return results

# -------------------- ENTRY POINT ----------------------------
if __name__ == "__main__":
    print("Starting Experiment 3")

    x_ref = load_image(REF_IMG_PATH)
    x_probe = load_image(PROBE_IMG_PATH)

    all_results = []

    # -------- Face++ --------
    facepp_oracle = make_facepp_oracle(x_ref)
    all_results += run_single_model(
        model_name="Face++",
        oracle_fn=facepp_oracle,
        x_orig=x_probe
    )

    # -------- Azure --------
    azure_oracle = make_azure_oracle(x_ref)
    all_results += run_single_model(
        model_name="Azure",
        oracle_fn=azure_oracle,
        x_orig=x_probe
    )

    # -------- Save CSV --------
    with open(OUT_DIR / "experiment3_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model",
            "Attack",
            "Success",
            "Queries",
            "L2"
        ])
        writer.writerows(all_results)

    print("\nExperiment 3 finished. Results saved.")

