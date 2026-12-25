from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LinearRegression
import streamlit as st
import tf_keras

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.keras"
LABELS_PATH = BASE_DIR / "labels.txt"
METADATA_PATH = BASE_DIR / "train_metadata.csv"
EVAL_PATH = BASE_DIR / "evaluation_results.xlsx"
IMG_SIZE = (224, 224)


def clean_label(raw_label: str) -> str:
    return re.sub(r"^\d+\s*", "", raw_label).strip()


@st.cache_resource
def load_all_models():
    cls_model = tf_keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    df_meta = pd.read_csv(METADATA_PATH).dropna(
        subset=["width", "height", "aspect_ratio", "label_id", "size_kb"]
    )
    size_reg = LinearRegression().fit(
        df_meta[["width", "height", "aspect_ratio", "label_id"]],
        df_meta["size_kb"],
    )

    df_eval = pd.read_excel(EVAL_PATH, sheet_name="Folder Summary")
    df_eval = df_eval[df_eval["folder_name"] != "OVERALL"].copy()
    acc_reg = LinearRegression().fit(
        df_eval[["average_confidence", "num_of_images"]],
        df_eval["average_accuracy"],
    )
    return cls_model, class_names, size_reg, acc_reg


def predict_image(pil_img: Image.Image, actual_kb=None):
    orig_w, orig_h = pil_img.size
    aspect_ratio = orig_w / orig_h if orig_h else 1.0

    rgb = pil_img.convert("RGB")
    resized = ImageOps.fit(rgb, IMG_SIZE, Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    data = np.expand_dims((arr / 127.5) - 1.0, axis=0)

    preds = cls_model.predict(data, verbose=0)[0]
    label_id = int(np.argmax(preds))
    label = clean_label(class_names[label_id])
    conf = float(preds[label_id])

    X_size = pd.DataFrame(
        [[orig_w, orig_h, aspect_ratio, label_id]],
        columns=["width", "height", "aspect_ratio", "label_id"],
    )
    pred_size = float(size_reg.predict(X_size)[0])

    X_acc = pd.DataFrame([[conf, 100]], columns=["average_confidence", "num_of_images"])
    pred_acc = float(np.clip(acc_reg.predict(X_acc)[0], 0.0, 100.0))

    st.image(rgb, caption="Ảnh đầu vào", use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Nhãn dự đoán", label)
    col2.metric("Độ tự tin", f"{conf * 100:.2f}%")
    col3.metric("Ước lượng Accuracy", f"{pred_acc:.2f}%")

    if actual_kb is not None:
        st.info(
            f"Hồi quy dung lượng (`size_kb`): Thực tế **{actual_kb:.2f} KB** | "
            f"Dự đoán **{pred_size:.2f} KB** (sai số {abs(actual_kb - pred_size):.2f} KB)"
        )
    else:
        st.info(f"Hồi quy dung lượng (`size_kb`) dự đoán: **{pred_size:.2f} KB**")


st.set_page_config(page_title="GREEN AI Demo", page_icon="♻️", layout="centered")
st.title("GREEN AI — Phân loại Rác & Hồi quy")
st.caption("Bản demo web tích hợp mô hình Keras (11 lớp) và Scikit-Learn Linear Regression.")

cls_model, class_names, size_reg, acc_reg = load_all_models()

tab1, tab2 = st.tabs(["Tải ảnh lên", "Chụp bằng Camera"])

with tab1:
    uploaded = st.file_uploader("Chọn ảnh rác", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if uploaded is not None:
        actual_kb = uploaded.size / 1024.0
        img = Image.open(uploaded)
        predict_image(img, actual_kb=actual_kb)

with tab2:
    cam_photo = st.camera_input("Chụp trực tiếp từ webcam / điện thoại")
    if cam_photo is not None:
        actual_kb = cam_photo.size / 1024.0
        img = Image.open(cam_photo)
        predict_image(img, actual_kb=actual_kb)