# scripts/inference.py
import torch
from transformers import VisionEncoderDecoderModel, AutoTokenizer, AutoFeatureExtractor
from PIL import Image

class Captioner:
    def __init__(self, model_dir="models"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.device = device

    def caption(self, pil_image, max_length=32, num_beams=4):
        pixel_values = self.feature_extractor(images=pil_image, return_tensors="pt").pixel_values.to(self.device)
        output_ids = self.model.generate(pixel_values, max_length=max_length, num_beams=num_beams)
        preds = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return preds[0]
