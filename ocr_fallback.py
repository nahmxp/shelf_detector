from PIL import Image
import numpy as np

ocr_engine = None

def get_ocr():
    global ocr_engine
    if ocr_engine is None:
        import easyocr
        ocr_engine = easyocr.Reader(['en'], gpu=True)
    return ocr_engine

def extract_text(image: Image.Image) -> str:
    ocr = get_ocr()
    img_np = np.array(image)
    result = ocr.readtext(img_np, detail=0, paragraph=False)
    return " ".join(result).strip()

def match_by_text(ocr_text: str, products: list) -> tuple:
    if not ocr_text:
        return None, 0.0
    ocr_lower = ocr_text.lower()
    best_score = 0.0
    best_match = None
    for product in products:
        score = 0.0
        name_words = product["name"].lower().split()
        for word in name_words:
            if len(word) > 3 and word in ocr_lower:
                score += 1.0
        for tag in product.get("tags", []):
            if tag.lower() in ocr_lower:
                score += 0.5
        if product["brand"].lower() in ocr_lower:
            score += 2.0
        score = score / (len(name_words) + 1)
        if score > best_score:
            best_score = score
            best_match = product
    return best_match, min(best_score, 1.0)
