import numpy as np

class BoundaryAttackOracle:
    def __init__(self, step_size=0.02):
        self.step_size = step_size

    def run(self, x_orig, oracle, query_budget):
        """
        Oracle-based Boundary Attack (untargeted)
        """
        queries = 0

        # Step 1: find an initial adversarial point
        x_adv = np.random.rand(*x_orig.shape).astype(np.float32)
        x_adv = np.clip(x_adv, 0, 1)

        while queries < query_budget:
            queries += 1
            if oracle(x_adv):
                break
            x_adv = np.random.rand(*x_orig.shape)

        if queries >= query_budget:
            return x_orig, queries

        # Step 2: walk along the boundary
        while queries < query_budget:
            direction = x_orig - x_adv
            direction /= (np.linalg.norm(direction) + 1e-8)

            candidate = x_adv + self.step_size * direction
            candidate = np.clip(candidate, 0, 1)

            queries += 1
            if oracle(candidate):
                x_adv = candidate

        return x_adv, queries



class HSJAOracle:
    def __init__(self, sigma=0.01, step_size=0.02):
        self.sigma = sigma
        self.step_size = step_size

    def run(self, x_orig, oracle, query_budget):
        queries = 0

        # Step 1: find initial adversarial
        x_adv = np.random.rand(*x_orig.shape).astype(np.float32)

        while queries < query_budget:
            queries += 1
            if oracle(x_adv):
                break
            x_adv = np.random.rand(*x_orig.shape)

        if queries >= query_budget:
            return x_orig, queries

        # Step 2: iterative refinement
        while queries < query_budget:
            # Gradient estimation via random directions
            u = np.random.randn(*x_orig.shape)
            u /= (np.linalg.norm(u) + 1e-8)

            candidate = x_adv + self.sigma * u
            candidate = np.clip(candidate, 0, 1)

            queries += 1
            success = oracle(candidate)

            # Move towards original if still adversarial
            if success:
                direction = x_orig - x_adv
                direction /= (np.linalg.norm(direction) + 1e-8)
                x_adv = x_adv + self.step_size * direction
                x_adv = np.clip(x_adv, 0, 1)

        return x_adv, queries







# experiment3.py
from pathlib import Path
import numpy as np
from PIL import Image
import csv

# -------------------- IMPORT ONLINE APIs --------------------
from apis.facepp_api import facepp_verify
from apis.azure_api import azure_verify

# -------------------- IMPORT ATTACKS ------------------------
from foolbox.attacks import HopSkipJumpAttack, BoundaryAttack


# -------------------- CONFIG --------------------------------
DATA_DIR = Path("./experiment3_data")
OUT_DIR = Path("./experiment3_out")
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
        "Boundary": BoundaryAttackOracle(),
        "HSJA": HSJAOracle(),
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

