import json
import torch
import numpy as np
from PIL import Image
from groundingdino.util.inference import load_model, load_image, predict
from embedder import ProductEmbedder
from ocr_fallback import extract_text, match_by_text
import os
import urllib.request

GDINO_CONFIG = ""
GDINO_WEIGHTS = "groundingdino_swint_ogc.pth"
GDINO_WEIGHTS_URL = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
EMBED_THRESHOLD = 0.65
OCR_THRESHOLD = 0.3

def get_gdino_config():
    import groundingdino
    base = os.path.dirname(groundingdino.__file__)
    return os.path.join(base, "config", "GroundingDINO_SwinT_OGC.py")

def download_weights():
    if not os.path.exists(GDINO_WEIGHTS):
        print("Downloading GroundingDINO weights (~700MB)...")
        urllib.request.urlretrieve(GDINO_WEIGHTS_URL, GDINO_WEIGHTS)
        print("Done.")

class ShelfPipeline:
    def __init__(self, products_json="products.json"):
        with open(products_json) as f:
            self.products = json.load(f)["products"]

        download_weights()
        config_path = get_gdino_config()
        print(f"Loading GroundingDINO from {config_path}...")
        self.gdino = load_model(config_path, GDINO_WEIGHTS, device="cpu")

        print("Loading embedder...")
        self.embedder = ProductEmbedder()
        if not self.embedder.load_index():
            print("No index found. Build index first via the app.")

    def detect_products(self, image: Image.Image, prompt="product . cosmetic . bottle . tube . box"):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            image.save(f.name)
            tmp_path = f.name

        image_source, image_tensor = load_image(tmp_path)
        boxes, logits, phrases = predict(
            model=self.gdino,
            image=image_tensor,
            caption=prompt,
            box_threshold=0.25,
            text_threshold=0.2,
            device="cpu"
        )
        os.unlink(tmp_path)

        h, w = image_source.shape[:2]
        boxes_cpu = boxes.cpu()
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        boxes_xyxy = boxes_cpu * scale
        cx, cy, bw, bh = boxes_xyxy.unbind(-1)
        x1 = (cx - bw / 2).int()
        y1 = (cy - bh / 2).int()
        x2 = (cx + bw / 2).int()
        y2 = (cy + bh / 2).int()

        crops = []
        for i in range(len(boxes)):
            x1i = max(0, int(x1[i]))
            y1i = max(0, int(y1[i]))
            x2i = min(w, int(x2[i]))
            y2i = min(h, int(y2[i]))
            if x2i > x1i and y2i > y1i:
                crop = image.crop((x1i, y1i, x2i, y2i))
                crops.append({
                    "crop": crop,
                    "box": (x1i, y1i, x2i, y2i),
                    "score": float(logits[i])
                })
        return crops

    def identify_crop(self, crop_info: dict) -> dict:
        crop = crop_info["crop"]
        result = {"box": crop_info["box"], "detection_score": crop_info["score"]}

        if self.embedder.index is not None:
            match, emb_score, top3 = self.embedder.search(crop, threshold=EMBED_THRESHOLD)
            result["embed_score"] = emb_score
            result["embed_top3"] = top3
            if match and emb_score >= EMBED_THRESHOLD:
                result["product"] = match
                result["method"] = "embedding"
                result["confidence"] = emb_score
                return result

        ocr_text = extract_text(crop)
        result["ocr_text"] = ocr_text
        match, ocr_score = match_by_text(ocr_text, self.products)
        result["ocr_score"] = ocr_score
        if match and ocr_score >= OCR_THRESHOLD:
            result["product"] = match
            result["method"] = "ocr"
            result["confidence"] = ocr_score
            return result

        result["product"] = None
        result["method"] = "unknown"
        result["confidence"] = 0.0
        return result

    def run(self, image: Image.Image):
        crops = self.detect_products(image)
        results = [self.identify_crop(c) for c in crops]
        counts = {}
        for r in results:
            if r["product"]:
                name = r["product"]["name"]
                counts[name] = counts.get(name, 0) + 1
        return results, counts
