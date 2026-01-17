# from apis.azure_api import _detect_face
from PIL import Image
import numpy as np


import requests
import numpy as np
import cv2



def _detect_face(img: np.ndarray, AZURE_ENDPOINT, AZURE_KEY):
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


def load(p):
    return np.asarray(Image.open(p).convert("RGB")) / 255.0


AZURE_ENDPOINT = "https://azure-face-attack.cognitiveservices.azure.com"
AZURE_KEY = "GE6eRQkFs9Ued4EeWkbnRcXbeuTujsGt52npnwNbThHCKuXVfRdFJQQJ99CAACi0881XJ3w3AAAKACOG9LKp"

img = load("data/probe.jpg")

face_id = _detect_face(img, AZURE_ENDPOINT, AZURE_KEY)
print("Face detected, face_id =", face_id)
