import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import pandas as pd

# ===== CONFIG =====
st.set_page_config(page_title="CatDog AI", page_icon="🐾", layout="wide")

# ===== LOAD MODEL =====
@st.cache_resource
def load_my_model():
    model = load_model("vggmodel.h5")
    model.load_weights("weights-33-0.88.hdf5")
    return model

model = load_my_model()

# ===== UI =====
st.title("🐱🐶 Cat vs Dog AI - Table View")

uploaded_files = st.file_uploader(
    "📤 Drag & Drop nhiều ảnh",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:

    if st.button("🚀 Predict All"):

        results = []

        for file in uploaded_files:
            image = Image.open(file)

            # ===== PREPROCESS =====
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            img_resized = cv2.resize(img, (128, 128))
            img_resized = img_resized.astype("float32") / 255.0
            img_resized = np.expand_dims(img_resized, axis=0)

            # ===== PREDICT =====
            pred = model.predict(img_resized)[0][0]

            if pred >= 0.5:
                label = "DOG"
                confidence = pred * 100
            else:
                label = "CAT"
                confidence = (1 - pred) * 100

            # ===== LƯU KẾT QUẢ =====
            results.append({
                "Ảnh": image,
                "Kết quả": label,
                "Độ tin cậy (%)": f"{confidence:.2f}"
            })

        # ===== HIỂN THỊ BẢNG =====
        st.subheader("📊 Kết quả dự đoán")

        for row in results:
            col1, col2, col3 = st.columns([1, 1, 1])

            with col1:
                st.image(row["Ảnh"], use_container_width=True)

            with col2:
                st.markdown(f"### {row['Kết quả']}")

            with col3:
                st.markdown(f"### {row['Độ tin cậy (%)']}%")