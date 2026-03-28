import os
import json
import numpy as np
import faiss
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel
from pathlib import Path
import pickle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/dinov2-base"
INDEX_PATH = "faiss_index.bin"
META_PATH = "faiss_meta.pkl"

class ProductEmbedder:
    def __init__(self):
        print(f"Loading DINOv2 on {DEVICE}...")
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
        self.model.eval()
        self.index = None
        self.metadata = []

    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        faiss.normalize_L2(embedding)
        return embedding

    def build_index(self, reference_dir: str, products_json: str):
        with open(products_json) as f:
            products = json.load(f)["products"]

        product_map = {p["name"].lower(): p for p in products}
        embeddings = []
        self.metadata = []

        ref_path = Path(reference_dir)
        print("Building index from reference images...")

        for sku_folder in sorted(ref_path.iterdir()):
            if not sku_folder.is_dir():
                continue
            sku_name = sku_folder.name.replace("_", " ").lower()
            matched = None
            for pname, pdata in product_map.items():
                if sku_name in pname or pname in sku_name:
                    matched = pdata
                    break
            if not matched:
                matched = {"id": -1, "name": sku_folder.name, "brand": "Unknown", "tags": []}

            for img_file in sku_folder.glob("*.jpg"):
                img = Image.open(img_file).convert("RGB")
                emb = self.encode_image(img)
                embeddings.append(emb[0])
                self.metadata.append(matched)
                print(f"  Indexed: {img_file.name} → {matched['name']}")

            for img_file in sku_folder.glob("*.png"):
                img = Image.open(img_file).convert("RGB")
                emb = self.encode_image(img)
                embeddings.append(emb[0])
                self.metadata.append(matched)

        if not embeddings:
            print("No images found in reference_images/. Add subfolders with product photos.")
            return

        embeddings_np = np.array(embeddings).astype("float32")
        dim = embeddings_np.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings_np)

        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"Index built: {len(embeddings)} vectors, {dim} dims")

    def load_index(self):
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "rb") as f:
                self.metadata = pickle.load(f)
            print(f"Index loaded: {self.index.ntotal} vectors")
            return True
        return False

    def search(self, image: Image.Image, top_k: int = 3, threshold: float = 0.6):
        if self.index is None:
            return None, 0.0
        emb = self.encode_image(image)
        scores, indices = self.index.search(emb, top_k)
        best_score = float(scores[0][0])
        best_match = self.metadata[indices[0][0]] if best_score >= threshold else None
        results = [(self.metadata[indices[0][i]], float(scores[0][i])) for i in range(top_k)]
        return best_match, best_score, results
