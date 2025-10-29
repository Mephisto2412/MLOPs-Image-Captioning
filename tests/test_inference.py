# tests/test_inference.py
import pytest
from PIL import Image
from scripts.inference import Captioner

def test_captioner_loads():
    c = Captioner(model_dir="models")  # ensure models exists (stub test)
    img = Image.new("RGB", (224,224), (255,255,255))
    out = c.caption(img)
    assert isinstance(out, str)
