# app.py
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import tensorflow as tf
import os, glob, io, csv
import cv2
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ---------------- CONFIG ----------------
MODEL_PATH = "inceptionv3_final.h5"
IMG_SIZE = (299, 299)
CONFIDENCE_THRESHOLD = 0.60

CLASS_NAMES = [
    "cci_caterpillar",
    "gray_leaf_spot",
    "healthy_leaves",
    "leaf_rot",
    "wcleaf_wilt"
]

# Farmer-friendly recommendations
RECOMMEND_FULL = {
    "cci_caterpillar": {
        "do_now": [
            "Handpick visible caterpillars and eggs; burn or bury them away from palms.",
            "Prune and remove very damaged leaves and burn them.",
            "Spray Neem oil (2.5–5 ml per litre) over the plant (wet all leaf surfaces)."
        ],
        "prevent": [
            "Keep field clean; remove old debris and dry fronds where larvae hide.",
            "Encourage natural enemies (avoid unnecessary spraying).",
            "Use low-cost light traps at night to catch adult moths."
        ],
        "traditional": [
            "Soap water spray to dislodge small larvae; night light traps."
        ],
        "chemical_note": "If population is high, use a labeled product like Chlorantraniliprole carefully."
    },
    "gray_leaf_spot": {
        "do_now": [
            "Remove and burn severely infected leaves.",
            "Avoid overhead watering; water early to allow drying.",
            "Spray neem extract weekly to reduce spread."
        ],
        "prevent": [
            "Improve spacing for airflow.",
            "Remove weeds and debris.",
            "Use balanced fertilizers for strong plant health."
        ],
        "traditional": [
            "Cow urine diluted sprays or mild copper home-mix used traditionally."
        ],
        "chemical_note": "If spreading fast, apply Mancozeb or Copper oxychloride as per label."
    },
    "healthy_leaves": {
        "do_now": ["No action needed."],
        "prevent": ["Monthly neem spray.", "Balanced NPK and proper irrigation."],
        "traditional": ["Use compost/mulch for soil improvement."],
        "chemical_note": "No chemical needed."
    },
    "leaf_rot": {
        "do_now": [
            "Remove rotted tissue and keep crown dry.",
            "Avoid waterlogging or water stagnation."
        ],
        "prevent": [
            "Improve drainage.",
            "Use compost and organic matter to strengthen plant."
        ],
        "traditional": ["Apply turmeric-coconut paste on small lesions."],
        "chemical_note": "Copper fungicides may help (follow label guidance)."
    },
    "wcleaf_wilt": {
        "do_now": [
            "Water deeply but less frequently.",
            "Apply compost or cow dung slurry around root zone."
        ],
        "prevent": [
            "Fix drainage issues.",
            "Regular soil testing and balanced fertilizer."
        ],
        "traditional": ["Green manuring and organic amendments help roots."],
        "chemical_note": "Often physiological; consult extension officer."
    }
}

# ---------------- UTILITIES ----------------
@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

def enhance_image_pil(img_pil):
    img = img_pil.convert("RGB")
    img = img.resize(IMG_SIZE)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.3)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0)
    img = img.filter(ImageFilter.DETAIL)
    return img

def preprocess_for_model(img_pil):
    img = enhance_image_pil(img_pil)
    arr = img_to_array(img).astype(np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_single(img_pil, model):
    x = preprocess_for_model(img_pil)
    preds = model.predict(x)
    idx = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0]))
    return CLASS_NAMES[idx], confidence, preds[0]

def estimate_severity_exg_pil(img_pil):
    img = np.array(img_pil.convert("RGB"))
    img_small = cv2.resize(img, IMG_SIZE)
    r = img_small[:,:,0].astype(np.float32)
    g = img_small[:,:,1].astype(np.float32)
    b = img_small[:,:,2].astype(np.float32)
    exg = 2*g - r - b
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, leaf_mask = cv2.threshold(exg_norm, 40, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    cond = (g < 0.85 * ((r + b) / 2.0))
    diseased_mask = np.zeros_like(leaf_mask)
    diseased_mask[np.logical_and(cond, leaf_mask==255)] = 255

    leaf_area = np.count_nonzero(leaf_mask)
    diseased_area = np.count_nonzero(diseased_mask)
    severity = (diseased_area / leaf_area * 100.0) if leaf_area > 0 else 0.0

    return {
        "leaf_pixels": int(leaf_area),
        "infected_pixels": int(diseased_area),
        "severity_percent": float(severity),
        "leaf_mask": leaf_mask,
        "diseased_mask": diseased_mask
    }

def build_csv_bytes(rows, header):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(header)
    for r in rows:
        writer.writerow(r)
    return output.getvalue().encode('utf-8')

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="Coconut Leaf Disease Detector", layout="centered")
st.markdown("""
    <style>
      .stApp { background-color:#000000; color:#e6f7e6; }
      .title { font-size:34px; color:#7CFC00; font-weight:800; text-align:center; }
      .card { background:#021a02; padding:12px; border-radius:10px; border:1px solid #0f6b0f; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🌿 Coconut Leaf Disease Detector</div>', unsafe_allow_html=True)
st.write("Upload leaf images (jpg/png). Uses the same preprocessing & severity logic as training.")

uploaded_files = st.file_uploader("📤 Upload leaf image(s)", type=["jpg","jpeg","png"], accept_multiple_files=True)

if not os.path.exists(MODEL_PATH):
    st.error("Model file missing.")
    st.stop()

with st.spinner("Loading model..."):
    model = load_model(MODEL_PATH)

results_rows = []

def handle_and_show(img_pil, source_name="uploaded"):
    st.image(img_pil, caption=source_name, width=320)

    label, confidence, probs = predict_single(img_pil, model)

    if label != "healthy_leaves":
        sev_info = estimate_severity_exg_pil(img_pil)
    else:
        sev_info = {"severity_percent": 0.0, "leaf_pixels": 0, "infected_pixels": 0}

    sev_pct = sev_info["severity_percent"]

    # ---------------- PREDICTION + SEVERITY (vertical layout) ----------------
    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(f"⚠️ Low confidence ({confidence*100:.1f}%). Better lighting or clearer angle recommended.")
    else:
        st.success(f"Predicted: **{label}**  |  Confidence: **{confidence*100:.2f}%**")

    # ✔ ONLY SHOW PERCENT — no mild/moderate/severe
    st.info(f"Severity: **{sev_pct:.2f}%**")

    # ---------------- RECOMMENDATIONS BELOW (your request) ----------------
    st.markdown("### 🌱 What to do now")
    for step in RECOMMEND_FULL[label]["do_now"]:
        st.markdown(f"- {step}")

    st.markdown("### 🌦 How to reduce / prevent the disease")
    for step in RECOMMEND_FULL[label]["prevent"]:
        st.markdown(f"- {step}")

    st.markdown("### 🧪 Low-cost / traditional options")
    for step in RECOMMEND_FULL[label]["traditional"]:
        st.markdown(f"- {step}")

    st.markdown(f"**Note:** {RECOMMEND_FULL[label]['chemical_note']}")

    # ---------------- Severity explanation ----------------
    st.markdown("### 📘 How severity was calculated")
    st.write(f"- Leaf pixels detected: {sev_info['leaf_pixels']}")
    st.write(f"- Infected pixels: {sev_info['infected_pixels']}")
    st.write(f"- Severity = infected / leaf × 100 = **{sev_pct:.2f}%**")

    results_rows.append([
        source_name,
        label,
        f"{confidence*100:.2f}",
        f"{sev_pct:.2f}",
        sev_info['leaf_pixels'],
        sev_info['infected_pixels']
    ])

# ---------------- PROCESS FILES ----------------
if uploaded_files:
    st.header("Results")
    for f in uploaded_files:
        try:
            img = Image.open(f).convert("RGB")
            handle_and_show(img, f.name)
            st.markdown("---")
        except:
            st.error(f"Error reading {f.name}")

# ---------------- CSV DOWNLOAD ----------------
if results_rows:
    header = ["filename", "predicted_class", "confidence_pct", "severity_pct", "leaf_pixels", "infected_pixels"]
    csv_bytes = build_csv_bytes(results_rows, header)
    st.download_button("⬇️ Download CSV", csv_bytes, "predictions.csv", "text/csv")

st.markdown("---")
st.subheader("Tips for best detection")
st.markdown("- Take photo in daylight, no flash.")
st.markdown("- Hold leaf close (15–30 cm).")
st.markdown("- Keep leaf centered and sharp.")
