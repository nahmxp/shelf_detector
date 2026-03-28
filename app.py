import streamlit as st
import json
from PIL import Image, ImageDraw
import os

st.set_page_config(page_title="Shelf Product Detector", layout="wide")
st.title("Shelf Product Detector")
st.caption("GroundingDINO → DINOv2 Embedding → OCR fallback")

@st.cache_resource
def load_pipeline():
    from pipeline import ShelfPipeline
    return ShelfPipeline()

with st.sidebar:
    st.header("Controls")
    mode = st.radio("Mode", ["Detect from photo", "Build / rebuild index"])
    embed_thresh = st.slider("Embedding threshold", 0.3, 1.0, 0.65, 0.01)
    ocr_thresh = st.slider("OCR threshold", 0.1, 1.0, 0.3, 0.01)
    st.markdown("---")
    st.markdown("**Reference images folder structure:**")
    st.code("reference_images/\n  himalaya_neem/\n    img1.jpg\n    img2.jpg\n  simple_gel/\n    img1.jpg")

if mode == "Build / rebuild index":
    st.header("Build product index")
    st.info("Add 3–5 photos per SKU into reference_images/<product_name>/ folders, then click build.")
    if st.button("Build index now", type="primary"):
        with st.spinner("Building index..."):
            from embedder import ProductEmbedder
            emb = ProductEmbedder()
            emb.build_index("reference_images", "products.json")
        st.success("Index built successfully.")

else:
    st.header("Detect products")
    uploaded = st.file_uploader("Upload shelf photo", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Input")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Detections")
            if st.button("Run pipeline", type="primary"):
                with st.spinner("Running..."):
                    pipe = load_pipeline()
                    pipe.embedder.EMBED_THRESHOLD = embed_thresh
                    results, counts = pipe.run(image)

                draw = ImageDraw.Draw(image.copy())
                annotated = image.copy()
                draw2 = ImageDraw.Draw(annotated)

                for r in results:
                    x1, y1, x2, y2 = r["box"]
                    color = "green" if r["product"] else "red"
                    draw2.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    label = r["product"]["name"][:20] if r["product"] else "unknown"
                    draw2.text((x1, max(0, y1-15)), label, fill=color)

                st.image(annotated, use_container_width=True)

                st.subheader("Product count")
                if counts:
                    for name, count in sorted(counts.items(), key=lambda x: -x[1]):
                        st.metric(name, count)
                else:
                    st.warning("No client products detected.")

                st.subheader("Per-detection debug")
                for i, r in enumerate(results):
                    with st.expander(f"Detection {i+1} — {r.get('method','?')} — conf: {r['confidence']:.2f}"):
                        c1, c2 = st.columns(2)
                        c1.image(r["box"] and image.crop(r["box"]), width=150)
                        c2.write(f"**Product:** {r['product']['name'] if r['product'] else 'Unknown'}")
                        c2.write(f"**Method:** {r['method']}")
                        c2.write(f"**Confidence:** {r['confidence']:.3f}")
                        if "ocr_text" in r:
                            c2.write(f"**OCR text:** {r['ocr_text']}")
                        if "embed_score" in r:
                            c2.write(f"**Embed score:** {r['embed_score']:.3f}")
