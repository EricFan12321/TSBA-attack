# apis/facepp_api.py
import requests
import io
from PIL import Image
import numpy as np

# 🔐 你需要自己填
FACEPP_API_KEY = "2LJwayEp852N9ZoORWHMYm_Fk1dvKXzm"
FACEPP_API_SECRET = "t6yqN4X6e8WMIheOqVOY7YTBbsMH4Fzg"

FACEPP_URL = "https://api-us.faceplusplus.com/facepp/v3/compare"

def _img_to_bytes(x: np.ndarray):
    img = Image.fromarray((x * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

def facepp_verify(x_ref: np.ndarray, x_probe: np.ndarray) -> bool:
    """
    Returns True if Face++ thinks same person
    """
    files = {
        "image_file1": _img_to_bytes(x_ref),
        "image_file2": _img_to_bytes(x_probe),
    }

    data = {
        "api_key": FACEPP_API_KEY,
        "api_secret": FACEPP_API_SECRET,
    }

    r = requests.post(FACEPP_URL, data=data, files=files)
    r.raise_for_status()
    result = r.json()

    # Face++ 返回 confidence + threshold
    confidence = result["confidence"]
    threshold = result["thresholds"]["1e-3"]  # 常用

    return confidence > threshold
