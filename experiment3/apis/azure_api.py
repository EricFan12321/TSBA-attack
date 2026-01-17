# apis/azure_api.py
import requests
import io
from PIL import Image
import numpy as np
import cv2

AZURE_ENDPOINT = "https://azure-face-attack.cognitiveservices.azure.com"
AZURE_KEY = "GE6eRQkFs9Ued4EeWkbnRcXbeuTujsGt52npnwNbThHCKuXVfRdFJQQJ99CAACi0881XJ3w3AAAKACOG9LKp"

VERIFY_URL = AZURE_ENDPOINT + "/face/v1.0/verify"
DETECT_URL = AZURE_ENDPOINT + "/face/v1.0/detect"

headers = {
    "Ocp-Apim-Subscription-Key": AZURE_KEY,
}

def _img_to_bytes(x: np.ndarray):
    img = Image.fromarray((x * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

# def _detect_face(image_bytes):
#     r = requests.post(
#         DETECT_URL,
#         headers={**headers, "Content-Type": "application/octet-stream"},
#         data=image_bytes,
#     )
#     r.raise_for_status()
#     faces = r.json()
#     if len(faces) == 0:
#         raise RuntimeError("No face detected")
#     return faces[0]["faceId"]






def _detect_face(img: np.ndarray):
    """
    img: float32 numpy array in [0,1], shape (H,W,3)
    returns: faceId (str)
    """

    # Convert numpy image → JPEG bytes
    img_uint8 = (img * 255).astype(np.uint8)
    success, encoded = cv2.imencode(".jpg", img_uint8)
    if not success:
        raise RuntimeError("Failed to encode image")

    image_bytes = encoded.tobytes()

    url = AZURE_ENDPOINT + "/face/v1.0/detect"
    headers = {
        "Ocp-Apim-Subscription-Key": AZURE_KEY,
        "Content-Type": "application/octet-stream",
    }
    params = {
        "returnFaceId": "true",
        "detectionModel": "detection_03",
    }

    r = requests.post(
        url,
        params=params,
        headers=headers,
        data=image_bytes,   # ✅ bytes, NOT numpy array
        timeout=10,
    )
    r.raise_for_status()

    faces = r.json()
    if len(faces) == 0:
        raise RuntimeError("No face detected")

    return faces[0]["faceId"]


def azure_verify(x_ref: np.ndarray, x_probe: np.ndarray) -> float:
    """
    Returns confidence score (higher = more similar)
    """
    face_id1 = _detect_face(_img_to_bytes(x_ref))
    face_id2 = _detect_face(_img_to_bytes(x_probe))

    payload = {
        "faceId1": face_id1,
        "faceId2": face_id2,
    }

    r = requests.post(VERIFY_URL, headers=headers, json=payload)
    r.raise_for_status()
    result = r.json()

    return result["confidence"]
