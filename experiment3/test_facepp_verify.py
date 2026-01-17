from apis.facepp_api import facepp_verify
from PIL import Image
import numpy as np

def load(p):
    return np.asarray(Image.open(p).convert("RGB")) / 255.0

ref = load("data/ref.jpg")
probe = load("data/probe.jpg")

print(facepp_verify(ref, probe))
