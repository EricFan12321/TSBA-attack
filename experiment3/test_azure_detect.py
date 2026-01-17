from apis.azure_api import _detect_face
from PIL import Image
import numpy as np

def load(p):
    return np.asarray(Image.open(p).convert("RGB")) / 255.0

img = load("data/probe.jpg")

face_id = _detect_face(img)
print("Face detected, face_id =", face_id)
