# Shelf Product Detector

Streamlit app for detecting and counting shelf products using:
- GroundingDINO for object detection
- DINOv2 + FAISS for embedding-based product matching
- EasyOCR fallback when embedding confidence is low

## Project Structure

- `app.py`: Streamlit UI
- `pipeline.py`: End-to-end detection + identification pipeline
- `embedder.py`: DINOv2 embeddings and FAISS index build/search
- `ocr_fallback.py`: OCR extraction and text-based fallback matching
- `products.json`: Product catalog metadata
- `reference_images/`: Per-product reference images used to build the embedding index

## Prerequisites

- Linux (recommended for current dependency set)
- Python 3.10+
- Internet access on first run (to download model weights)

## 1. Clone

```bash
git clone <your-repo-url>
cd shelf_detector
```

## 2. Create and activate virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Add reference images

Create product folders inside `reference_images/` and add 3-5 images per product:

```text
reference_images/
  himalaya_neem/
    img1.jpg
    img2.jpg
  simple_gel/
    img1.jpg
```

Folder names should roughly match product names in `products.json`.

## 5. Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (typically http://localhost:8501).

## 6. Build index and detect

- In the app, select **Build / rebuild index** and click **Build index now**.
- Switch to **Detect from photo** and upload a shelf image.

## Notes

- `groundingdino_swint_ogc.pth` is downloaded automatically if missing.
- Large model/index files are excluded by `.gitignore`.
- If GPU-specific packages fail to install, use a machine with compatible CUDA support or replace GPU packages with CPU alternatives.
