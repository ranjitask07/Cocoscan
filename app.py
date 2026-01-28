# app.py
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import tensorflow as tf
import os, io, csv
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

# ---------------- RECOMMENDATIONS ----------------
RECOMMEND_FULL = {
    "cci_caterpillar": {
        "do_now": [
            "Handpick visible caterpillars and eggs; burn or bury them away from palms.",
            "Prune and remove very damaged leaves and burn them.",
            "Spray Neem oil (2.5–5 ml per litre) over the plant."
        ],
        "prevent": [
            "Keep field clean; remove old debris and dry fronds.",
            "Encourage natural enemies.",
            "Use low-cost light traps at night."
        ],
        "traditional": ["Soap water spray; night light traps."],
        "chemical_note": "If population is high, use Chlorantraniliprole carefully."
    },
    "gray_leaf_spot": {
        "do_now": [
            "Remove and burn severely infected leaves.",
            "Avoid overhead watering.",
            "Spray neem extract weekly."
        ],
        "prevent": [
            "Improve spacing for airflow.",
            "Remove weeds and debris.",
            "Balanced fertilizers."
        ],
        "traditional": ["Traditional copper or cow urine sprays."],
        "chemical_note": "Use Mancozeb or Copper oxychloride if required."
    },
    "healthy_leaves": {
        "do_now": ["No action needed."],
        "prevent": ["Monthly neem spray.", "Balanced nutrition."],
        "traditional": ["Use compost or mulch."],
        "chemical_note": "No chemical needed."
    },
    "leaf_rot": {
        "do_now": [
            "Remove rotted tissue.",
            "Avoid water stagnation."
        ],
        "prevent": [
            "Improve drainage.",
            "Organic compost usage."
        ],
        "traditional": ["Turmeric-coconut paste on lesions."],
        "chemical_note": "Copper fungicides may help."
    },
    "wcleaf_wilt": {
        "do_now": [
            "Water deeply but less frequently.",
            "Apply compost or cow dung slurry."
        ],
        "prevent": [
            "Fix drainage issues.",
            "Balanced fertilizers."
        ],
        "traditional": ["Green manuring."],
        "chemical_note": "Often physiological; consult experts."
    }
}

# ---------------- UTILITIES ----------------
@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

def enhance_image_pil(img_pil):
    img = img_pil.convert("RGB").resize(IMG_SIZE)
    img = ImageEnhance.Contrast(img).enhance(1.3)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    img = img.filter(ImageFilter.DETAIL)
    return img

def preprocess_for_model(img_pil):
    img = enhance_image_pil(img_pil)
    arr = img_to_array(img).astype(np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

def predict_single(img_pil, model):
    preds = model.predict(preprocess_for_model(img_pil))
    idx = int(np.argmax(preds[0]))
    return CLASS_NAMES[idx], float(np.max(preds[0])), preds[0]

def estimate_severity_exg_pil(img_pil):
    img = cv2.resize(np.array(img_pil.convert("RGB")), IMG_SIZE)
    r, g, b = img[:,:,0], img[:,:,1], img[:,:,2]
    exg = 2*g - r - b
    exg = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, leaf_mask = cv2.threshold(exg, 40, 255, cv2.THRESH_BINARY)

    cond = g < 0.85 * ((r + b) / 2)
    diseased_mask = np.zeros_like(leaf_mask)
    diseased_mask[(cond) & (leaf_mask == 255)] = 255

    leaf_area = np.count_nonzero(leaf_mask)
    infected = np.count_nonzero(diseased_mask)
    severity = (infected / leaf_area * 100) if leaf_area else 0

    return {
        "leaf_pixels": int(leaf_area),
        "infected_pixels": int(infected),
        "severity_percent": float(severity)
    }

def build_csv_bytes(rows, header):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="Coconut Leaf Disease Detector", layout="centered")

st.markdown("""
<style>
.stApp {
    background-color: #ffffff;
    color: #000000;
}

.title {
    font-size: 34px;
    color: #1b8f1b;
    font-weight: 800;
    text-align: center;
}

/* 🔥 MAKE TEXT INSIDE ALERT BOXES BOLD */
.stAlert p {
    font-weight: 800 !important;
    font-size: 17px;
}

button {
    background-color: #1b8f1b !important;
    color: white !important;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🌿 Coconut Leaf Disease Detector</div>', unsafe_allow_html=True)
st.write("Upload coconut leaf images (JPG / PNG) for disease detection.")

uploaded_files = st.file_uploader(
    "📤 Upload leaf image(s)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found.")
    st.stop()

model = load_model(MODEL_PATH)
results_rows = []

def handle_and_show(img, name):
    st.image(img, caption=name, width=320)
    label, confidence, _ = predict_single(img, model)

    sev = estimate_severity_exg_pil(img) if label != "healthy_leaves" else {
        "severity_percent": 0, "leaf_pixels": 0, "infected_pixels": 0
    }

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(f"Low confidence: {confidence*100:.1f}%")
    else:
        st.success(f"Predicted: {label} | Confidence: {confidence*100:.2f}%")

    st.info(f"Severity: {sev['severity_percent']:.2f}%")

    st.markdown("### 🌱 What to do now")
    for s in RECOMMEND_FULL[label]["do_now"]:
        st.markdown(f"- {s}")

    st.markdown("### 🌦 Prevention")
    for s in RECOMMEND_FULL[label]["prevent"]:
        st.markdown(f"- {s}")

    st.markdown("### 🧪 Traditional options")
    for s in RECOMMEND_FULL[label]["traditional"]:
        st.markdown(f"- {s}")

    st.markdown(f"**Note:** {RECOMMEND_FULL[label]['chemical_note']}")

    results_rows.append([
        name, label, f"{confidence*100:.2f}",
        f"{sev['severity_percent']:.2f}",
        sev["leaf_pixels"], sev["infected_pixels"]
    ])

# ---------------- PROCESS ----------------
if uploaded_files:
    st.header("Results")
    for f in uploaded_files:
        img = Image.open(f).convert("RGB")
        handle_and_show(img, f.name)
        st.markdown("---")

# ---------------- CSV ----------------
if results_rows:
    csv_bytes = build_csv_bytes(
        results_rows,
        ["filename", "class", "confidence", "severity", "leaf_pixels", "infected_pixels"]
    )
    st.download_button("⬇️ Download CSV", csv_bytes, "predictions.csv", "text/csv")

st.markdown("---")
st.subheader("📸 Tips for best detection")
st.markdown("- Use daylight")
st.markdown("- Keep leaf centered")
st.markdown("- Avoid blur")
