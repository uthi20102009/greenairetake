from __future__ import annotations

import hashlib
import io
import random
import re
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & HẰNG SỐ
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
ORIGINAL_MODEL_PATH = BASE_DIR / "keras_model.keras"
LABELS_PATH = BASE_DIR / "labels.txt"

MODELS_DIR = BASE_DIR / "models"
ACTIVE_MODEL_FILE = MODELS_DIR / "active_model.txt"
REVIEW_DIR = BASE_DIR / "review_data"
REVIEW_IMG_DIR = REVIEW_DIR / "images"
REVIEW_LOG_PATH = REVIEW_DIR / "review_log.csv"
BACKUP_LOG_PATH = REVIEW_DIR / "retrain_history.csv"

IMG_SIZE = (224, 224)

# Danh sách domain thường có watermark để lọc bỏ khi tìm ảnh tự động
WATERMARK_BLACKLIST = (
    "shutterstock",
    "istockphoto",
    "gettyimages",
    "alamy",
    "dreamstime",
    "123rf",
    "depositphotos",
    "vecteezy",
    "pngtree",
    "freepik",
    "vectorstock",
    "bigstockphoto",
    "canstockphoto",
    "stockphoto",
    "pond5",
    "alamyimages",
    "watermark",
)

# Từ khóa gợi ý khớp với 11 lớp trong labels.txt để tự lấy ảnh ngẫu nhiên
DEFAULT_SEARCH_QUERIES: Dict[str, List[str]] = {
    "Thiet bi": [
        "old broken toaster photo",
        "used electric kettle trash",
        "old hair dryer closeup",
        "broken computer mouse photo",
    ],
    "cardboard": [
        "cardboard box waste photo",
        "flattened brown shipping box",
        "used pizza cardboard box",
    ],
    "Kim loai xay dung": [
        "rusty iron bar scrap",
        "scrap steel rebar photo",
        "old metal pipe scrap",
    ],
    "Xay dung khong phai kim loai": [
        "broken concrete rubble",
        "broken ceramic tile debris",
        "crushed red brick waste",
    ],
    "Xop": [
        "styrofoam packaging block",
        "expanded polystyrene foam box",
        "foam food container used",
    ],
    "Thuc an": [
        "food scraps compost bowl",
        "vegetable peel kitchen waste",
        "banana peel closeup photo",
    ],
    "Thuy tinh": [
        "clear glass bottle empty",
        "empty glass jar closeup",
        "green glass wine bottle",
    ],
    "Kim loai": [
        "crushed aluminum soda can",
        "empty tin food can",
        "metal beverage can closeup",
    ],
    "Khac": [
        "used rubber glove photo",
        "old worn sneaker shoe",
        "broken ceramic mug",
    ],
    "Giay": [
        "crumpled white paper sheet",
        "old newspaper stack photo",
        "used paper cup closeup",
    ],
    "Nhua": [
        "clear plastic water bottle empty",
        "empty plastic bottle crumpled",
        "transparent plastic cup",
        "plastic food container empty",
    ],
}

for d in (MODELS_DIR, REVIEW_DIR, REVIEW_IMG_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# NẠP KERAS / TF_KERAS TƯƠNG THÍCH
# ==============================================================================
def _import_keras():
    """Hỗ trợ cả Keras 3 (keras_model.keras lưu bằng Keras 3.16.0) lẫn tf_keras."""
    try:
        import keras  # type: ignore

        return keras, "keras"
    except Exception:
        import tf_keras  # type: ignore

        return tf_keras, "tf_keras"


keras_lib, KERAS_BACKEND_NAME = _import_keras()


def clean_label(raw_label: str) -> str:
    return re.sub(r"^\d+\s*", "", raw_label).strip()


def load_labels() -> List[str]:
    if not LABELS_PATH.exists():
        st.error(f"Không tìm thấy `{LABELS_PATH.name}`.")
        st.stop()
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return [clean_label(line) for line in f if line.strip()]


def get_active_model_path() -> Path:
    if ACTIVE_MODEL_FILE.exists():
        p = Path(ACTIVE_MODEL_FILE.read_text(encoding="utf-8").strip())
        if p.exists():
            return p
    return ORIGINAL_MODEL_PATH


def set_active_model_path(path: Path) -> None:
    ACTIVE_MODEL_FILE.write_text(str(path.resolve()), encoding="utf-8")


@st.cache_resource(show_spinner="Đang tải mô hình Keras...")
def load_model_cached(model_path_str: str, mtime: float):
    # mtime chỉ dùng để tự invalid cache khi file model thay đổi
    _ = mtime
    model_path = Path(model_path_str)
    try:
        return keras_lib.models.load_model(model_path, compile=False)
    except Exception:
        import tf_keras  # type: ignore

        return tf_keras.models.load_model(model_path, compile=False)


# ==============================================================================
# TIỀN XỬ LÝ & DỰ ĐOÁN
# ==============================================================================
def preprocess_pil(pil_img: Image.Image) -> np.ndarray:
    """Chuẩn hóa đúng theo Teachable Machine / MobileNetV2: [-1, 1]."""
    rgb = pil_img.convert("RGB")
    resized = ImageOps.fit(rgb, IMG_SIZE, Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    return (arr / 127.5) - 1.0


def predict_pil(model, class_names: List[str], pil_img: Image.Image) -> Dict:
    data = np.expand_dims(preprocess_pil(pil_img), axis=0)
    preds = np.asarray(model.predict(data, verbose=0)[0], dtype=np.float32)
    top_idx = np.argsort(preds)[::-1]
    top1_id = int(top_idx[0])
    top2_id = int(top_idx[1]) if len(top_idx) > 1 else top1_id
    margin = float(preds[top1_id] - preds[top2_id])
    return {
        "probs": preds,
        "label_id": top1_id,
        "label": class_names[top1_id],
        "confidence": float(preds[top1_id]),
        "top2_label": class_names[top2_id],
        "top2_conf": float(preds[top2_id]),
        "margin": margin,
        "top3": [
            (class_names[int(i)], float(preds[int(i)])) for i in top_idx[:3]
        ],
    }


def apply_weight_rule(
    pred: Dict,
    enabled: bool,
    weight_g: float,
) -> Tuple[str, Optional[str]]:
    """
    Quy tắc hậu xử lý trọng lượng (an toàn cho Ngày 5, không cần train lại backbone).
    Chỉ can thiệp các cặp hay nhầm: Nhựa / Thủy tinh / Kim loại / Xốp.
    """
    if not enabled:
        return pred["label"], None

    lbl = pred["label"]
    p_map = {name: p for name, p in pred["top3"]}

    # Chai/ly nhựa rỗng thường nhẹ (< 45g), thủy tinh thường nặng (> 120g)
    if lbl == "Thuy tinh" and weight_g < 45:
        if "Nhua" in p_map:
            return "Nhua", f"Trọng lượng nhẹ ({weight_g:.0f}g < 45g) → điều chỉnh từ Thủy tinh sang Nhựa."
        return "Nhua", f"Trọng lượng rất nhẹ ({weight_g:.0f}g < 45g), khó là thủy tinh → ưu tiên Nhựa."

    if lbl == "Nhua" and weight_g > 150:
        if "Thuy tinh" in p_map:
            return "Thuy tinh", f"Trọng lượng nặng ({weight_g:.0f}g > 150g) → điều chỉnh từ Nhựa sang Thủy tinh."
        return "Thuy tinh", f"Trọng lượng nặng ({weight_g:.0f}g > 150g) → nghiêng về Thủy tinh."

    if lbl == "Kim loai" and weight_g > 250 and "Kim loai xay dung" in p_map:
        return "Kim loai xay dung", f"Vật nặng ({weight_g:.0f}g > 250g) → gợi ý Kim loại xây dựng."

    if lbl == "Thuy tinh" and 10 <= weight_g <= 35 and "Kim loai" in p_map:
        return "Kim loai", f"Nhẹ ({weight_g:.0f}g) giống lon nhôm → gợi ý Kim loại."

    return lbl, None


# ==============================================================================
# TÌM ẢNH NGẪU NHIÊN KHÔNG WATERMARK
# ==============================================================================
def is_watermarked_url(url: str, title: str = "") -> bool:
    text = f"{url} {title}".lower()
    return any(bad in text for bad in WATERMARK_BLACKLIST)


def download_image_from_url(url: str, timeout: int = 8) -> Optional[Image.Image]:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        ctype = resp.headers.get("Content-Type", "")
        if "image" not in ctype and not url.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            return None
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        # Bỏ ảnh icon / thumbnail quá bé
        if img.width < 180 or img.height < 180:
            return None
        return img
    except Exception:
        return None


def fetch_google_cse_images(
    query: str, api_key: str, cx: str, num: int = 10
) -> List[Tuple[str, str]]:
    """Dùng Google Custom Search API chính thức nếu người dùng có key."""
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "q": f"{query} -watermark -shutterstock -istock -getty -alamy",
        "cx": cx,
        "key": api_key,
        "searchType": "image",
        "num": min(num, 10),
        "safe": "active",
        "imgSize": "medium",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    return [(it.get("link", ""), it.get("title", "")) for it in items]


def fetch_ddg_images(query: str, max_results: int = 20) -> List[Tuple[str, str]]:
    """Tìm ảnh qua DuckDuckGo (không cần API key, hỗ trợ lọc domain watermark)."""
    clean_q = f"{query} -watermark -shutterstock -istock -getty -alamy -vecteezy"
    try:
        from ddgs import DDGS  # type: ignore

        with DDGS() as ddgs:
            results = list(ddgs.images(clean_q, max_results=max_results))
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore

        with DDGS() as ddgs:
            results = list(ddgs.images(clean_q, max_results=max_results))
    return [(r.get("image", ""), r.get("title", "")) for r in results]


def fetch_wikimedia_images(query: str, limit: int = 15) -> List[Tuple[str, str]]:
    """Nguồn dự phòng hoàn toàn miễn phí, bản quyền mở, không watermark."""
    url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 640,
        "format": "json",
    }
    headers = {"User-Agent": "GreenAI-TrashSorter/1.0 (educational project)"}
    resp = requests.get(url, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    out: List[Tuple[str, str]] = []
    for p in pages.values():
        infos = p.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        link = info.get("thumburl") or info.get("url")
        if link:
            out.append((link, p.get("title", "")))
    return out


def fetch_random_clean_image(
    query: str,
    source_mode: str,
    google_api_key: str = "",
    google_cx: str = "",
    seen_urls: Optional[set] = None,
) -> Tuple[Optional[Image.Image], Optional[str], Optional[str]]:
    seen_urls = seen_urls or set()
    candidates: List[Tuple[str, str]] = []
    used_source = source_mode

    try:
        if source_mode == "Google CSE (API Key)" and google_api_key and google_cx:
            candidates = fetch_google_cse_images(query, google_api_key, google_cx)
        elif source_mode == "Tự động (DuckDuckGo → Wikimedia)":
            try:
                candidates = fetch_ddg_images(query, max_results=20)
                used_source = "DuckDuckGo"
            except Exception:
                candidates = fetch_wikimedia_images(query, limit=15)
                used_source = "Wikimedia Commons"
        else:
            candidates = fetch_wikimedia_images(query, limit=15)
            used_source = "Wikimedia Commons"
    except Exception as exc:
        return None, None, f"Lỗi khi tìm ảnh: {exc}"

    filtered = [
        (u, t)
        for u, t in candidates
        if u and u not in seen_urls and not is_watermarked_url(u, t)
    ]
    random.shuffle(filtered)

    for url, _title in filtered[:12]:
        img = download_image_from_url(url)
        if img is not None:
            return img, f"{used_source} | {url}", None

    return None, None, "Không tải được ảnh sạch nào (hãy thử từ khóa khác hoặc bấm lại)."


# ==============================================================================
# LƯU LOG REVIEW & UNDO
# ==============================================================================
def load_review_log() -> pd.DataFrame:
    cols = [
        "timestamp",
        "image_path",
        "source",
        "query",
        "predicted_label",
        "predicted_conf",
        "true_label",
        "is_correct",
        "weight_g",
        "model_used",
    ]
    if REVIEW_LOG_PATH.exists():
        df = pd.read_csv(REVIEW_LOG_PATH)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols]
    return pd.DataFrame(columns=cols)


def save_feedback(
    pil_img: Image.Image,
    source: str,
    query: str,
    predicted_label: str,
    predicted_conf: float,
    true_label: str,
    weight_g: Optional[float],
    model_used: str,
) -> Path:
    class_dir = REVIEW_IMG_DIR / re.sub(r"[^\w\-]+", "_", true_label).strip("_")
    class_dir.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=92)
    raw_bytes = buf.getvalue()
    digest = hashlib.md5(raw_bytes).hexdigest()[:10]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = class_dir / f"{ts}_{digest}.jpg"
    img_path.write_bytes(raw_bytes)

    df = load_review_log()
    new_row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "image_path": str(img_path.relative_to(BASE_DIR)),
        "source": source,
        "query": query,
        "predicted_label": predicted_label,
        "predicted_conf": round(float(predicted_conf), 4),
        "true_label": true_label,
        "is_correct": int(predicted_label == true_label),
        "weight_g": weight_g if weight_g is not None else "",
        "model_used": model_used,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(REVIEW_LOG_PATH, index=False, encoding="utf-8-sig")
    return img_path


def undo_last_feedback() -> Optional[str]:
    df = load_review_log()
    if df.empty:
        return None
    last = df.iloc[-1]
    img_p = BASE_DIR / str(last["image_path"])
    if img_p.exists():
        img_p.unlink()
    df = df.iloc[:-1]
    df.to_csv(REVIEW_LOG_PATH, index=False, encoding="utf-8-sig")
    return f"Đã hoàn tác: {last['predicted_label']} → {last['true_label']}"


# ==============================================================================
# HUẤN LUYỆN LẠI THEO BATCH & XUẤT FILE .KERAS MỚI
# ==============================================================================
def _build_augmented_batch(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Tăng cường ảnh đơn giản (lật ngang, sáng/tối nhẹ) để tránh overfit khi ít mẫu."""
    rng = np.random.default_rng(seed)
    aug_X = [X]
    aug_y = [y]

    # Lật ngang toàn bộ
    aug_X.append(X[:, :, ::-1, :])
    aug_y.append(y)

    # Biến thiên độ sáng & tương phản nhẹ trong [-1, 1]
    gain = rng.uniform(0.85, 1.15, size=(len(X), 1, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.12, 0.12, size=(len(X), 1, 1, 1)).astype(np.float32)
    bright = np.clip(X * gain + bias, -1.0, 1.0)
    aug_X.append(bright)
    aug_y.append(y)

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def safe_batch_retrain(
    base_model_path: Path,
    class_names: List[str],
    df_log: pd.DataFrame,
    epochs: int = 8,
    learning_rate: float = 1e-4,
    batch_size: int = 16,
    use_class_weight: bool = True,
    use_augmentation: bool = True,
    val_ratio: float = 0.25,
    unfreeze_last_n: int = 2,
) -> Dict:
    """
    Fine-tune AN TOÀN trên bản sao của file .keras hiện tại:
    - Mặc định ĐÓNG BĂNG backbone MobileNetV2, chỉ mở 2 layer Dense cuối (`dense_Dense11`, `dense_Dense12`).
    - Giữ tập validation riêng để so sánh Trước vs. Sau retraining.
    - KHÔNG ghi đè file gốc keras_model.keras; luôn xuất file version mới trong models/.
    """
    label_to_id = {lbl: i for i, lbl in enumerate(class_names)}

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    for _, row in df_log.iterrows():
        lbl = str(row["true_label"])
        if lbl not in label_to_id:
            continue
        img_path = BASE_DIR / str(row["image_path"])
        if not img_path.exists():
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            X_list.append(preprocess_pil(img))
            y_list.append(label_to_id[lbl])
        except Exception:
            continue

    if len(X_list) < 4:
        raise ValueError("Cần ít nhất 4 ảnh đã gắn nhãn hợp lệ để bắt đầu học lại.")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int32)

    # Tách train/val
    rng = np.random.default_rng(42)
    indices = np.arange(len(X))
    rng.shuffle(indices)
    n_val = max(1, int(len(X) * val_ratio)) if len(X) >= 6 else 0
    val_idx = indices[:n_val]
    train_idx = indices[n_val:] if n_val > 0 else indices

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = (X[val_idx], y[val_idx]) if n_val > 0 else (X_train, y_train)

    if use_augmentation:
        X_train_fit, y_train_fit = _build_augmented_batch(X_train, y_train)
    else:
        X_train_fit, y_train_fit = X_train, y_train

    # Nạp bản sao độc lập để không chạm vào model đang chạy trong RAM
    try:
        model = keras_lib.models.load_model(base_model_path, compile=False)
        opt_cls = keras_lib.optimizers.Adam
    except Exception:
        import tf_keras  # type: ignore

        model = tf_keras.models.load_model(base_model_path, compile=False)
        opt_cls = tf_keras.optimizers.Adam

    # Đánh giá trước khi train
    preds_before = np.argmax(model.predict(X_val, verbose=0), axis=1)
    acc_before = float(np.mean(preds_before == y_val)) * 100.0

    # Đóng băng toàn bộ backbone, chỉ mở `unfreeze_last_n` layer cuối
    for layer in model.layers:
        layer.trainable = False
    for layer in model.layers[-unfreeze_last_n:]:
        layer.trainable = True

    model.compile(
        optimizer=opt_cls(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class_weight = None
    if use_class_weight:
        counts = np.bincount(y_train_fit, minlength=len(class_names))
        total = float(len(y_train_fit))
        n_present = int(np.sum(counts > 0))
        class_weight = {
            i: (total / (n_present * float(c)))
            for i, c in enumerate(counts)
            if c > 0
        }

    history = model.fit(
        X_train_fit,
        y_train_fit,
        epochs=epochs,
        batch_size=min(batch_size, len(X_train_fit)),
        validation_data=(X_val, y_val) if n_val > 0 else None,
        class_weight=class_weight,
        verbose=0,
    )

    preds_after = np.argmax(model.predict(X_val, verbose=0), axis=1)
    acc_after = float(np.mean(preds_after == y_val)) * 100.0

    # Xuất file .keras mới có timestamp
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    existing_versions = sorted(MODELS_DIR.glob("keras_model_v*.keras"))
    next_ver = len(existing_versions) + 1
    out_path = MODELS_DIR / f"keras_model_v{next_ver}_{ts}.keras"
    model.save(out_path)

    # Ghi lịch sử retraining
    rec = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "base_model": base_model_path.name,
        "output_model": out_path.name,
        "total_samples": len(X),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "epochs": epochs,
        "lr": learning_rate,
        "unfreeze_last_n": unfreeze_last_n,
        "val_acc_before": round(acc_before, 2),
        "val_acc_after": round(acc_after, 2),
    }
    if BACKUP_LOG_PATH.exists():
        hist_df = pd.read_csv(BACKUP_LOG_PATH)
        hist_df = pd.concat([hist_df, pd.DataFrame([rec])], ignore_index=True)
    else:
        hist_df = pd.DataFrame([rec])
    hist_df.to_csv(BACKUP_LOG_PATH, index=False, encoding="utf-8-sig")

    return {
        "output_path": out_path,
        "acc_before": acc_before,
        "acc_after": acc_after,
        "history": history.history,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_total": len(X),
        "n_val_holdout": n_val,
    }


# ==============================================================================
# GIAO DIỆN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="GREEN AI — Review & Retrain Studio",
    page_icon="♻️",
    layout="wide",
)

class_names = load_labels()
active_model_path = get_active_model_path()
model = load_model_cached(str(active_model_path), active_model_path.stat().st_mtime)

# Khởi tạo session state
if "current_img" not in st.session_state:
    st.session_state.current_img = None
if "current_source" not in st.session_state:
    st.session_state.current_source = ""
if "current_query" not in st.session_state:
    st.session_state.current_query = ""
if "current_pred" not in st.session_state:
    st.session_state.current_pred = None
if "seen_urls" not in st.session_state:
    st.session_state.seen_urls = set()
if "last_retrain" not in st.session_state:
    st.session_state.last_retrain = None

# Sidebar: trạng thái model & thiết lập nguồn ảnh
with st.sidebar:
    st.header("⚙️ Cấu hình")
    st.success(f"Model đang chạy:\n`{active_model_path.name}`")
    st.caption(f"Backend: `{KERAS_BACKEND_NAME}` | {len(class_names)} lớp")

    if active_model_path != ORIGINAL_MODEL_PATH:
        if st.button("↩️ Khôi phục model gốc", use_container_width=True):
            set_active_model_path(ORIGINAL_MODEL_PATH)
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    source_mode = st.selectbox(
        "Nguồn lấy ảnh tự động",
        [
            "Tự động (DuckDuckGo → Wikimedia)",
            "Wikimedia Commons (miễn phí, sạch)",
            "Google CSE (API Key)",
        ],
    )
    google_api_key = ""
    google_cx = ""
    if source_mode == "Google CSE (API Key)":
        google_api_key = st.text_input("Google API Key", type="password")
        google_cx = st.text_input("Search Engine ID (cx)")
        st.caption("Dùng API chính thức để lấy ảnh từ Google, tránh bị chặn CAPTCHA.")

    st.divider()
    use_weight_rule = st.checkbox("⚖️ Bật quy tắc trọng lượng (Ngày 5)", value=False)
    weight_g = st.slider(
        "Trọng lượng giả lập / cân (gram)",
        min_value=5,
        max_value=500,
        value=30,
        step=5,
        disabled=not use_weight_rule,
    )

    st.divider()
    df_sidebar = load_review_log()
    st.metric("Tổng ảnh đã review", len(df_sidebar))
    if len(df_sidebar) > 0:
        acc_live = float(df_sidebar["is_correct"].mean()) * 100.0
        st.metric("Độ chính xác tích lũy", f"{acc_live:.1f}%")
        if st.button("⏪ Hoàn tác lần đánh giá vừa rồi", use_container_width=True):
            msg = undo_last_feedback()
            if msg:
                st.toast(msg)
                st.rerun()

st.title("♻️ GREEN AI — Kiểm tra, Sửa lỗi & Xuất file `.keras` mới")
st.caption(
    "Lấy ảnh không watermark → AI đoán → bạn xác nhận Đúng/Sai → lưu vào bộ dữ liệu sửa lỗi → "
    "huấn luyện lại theo batch an toàn và xuất file `.keras` mới."
)

tab_auto, tab_upload, tab_retrain, tab_history = st.tabs(
    [
        "🎲 Lấy ảnh random & Review",
        "📤 Tải ảnh / Camera",
        "🧠 Học lại & Xuất .keras",
        "📊 Lịch sử review",
    ]
)

# ==============================================================================
# TAB 1: LẤY ẢNH RANDOM KHÔNG WATERMARK & CHẤM ĐIỂM
# ==============================================================================
with tab_auto:
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 2, 1.4])
    with c_ctrl1:
        target_pick = st.selectbox(
            "Chủ đề / nhóm rác muốn test",
            ["Ngẫu nhiên tất cả 11 lớp"] + class_names,
        )
    with c_ctrl2:
        custom_query = st.text_input(
            "Từ khóa riêng (bỏ trống để tự chọn)",
            placeholder="vd: clear plastic bottle empty",
        )
    with c_ctrl3:
        st.write("")
        fetch_clicked = st.button(
            "🎲 Lấy ảnh mới & Đoán", type="primary", use_container_width=True
        )

    if fetch_clicked:
        if custom_query.strip():
            q = custom_query.strip()
        else:
            picked_cls = (
                random.choice(class_names)
                if target_pick == "Ngẫu nhiên tất cả 11 lớp"
                else target_pick
            )
            q = random.choice(DEFAULT_SEARCH_QUERIES.get(picked_cls, [picked_cls]))

        with st.spinner(f"Đang tìm ảnh sạch cho: “{q}” ..."):
            img, src_info, err = fetch_random_clean_image(
                q,
                source_mode=source_mode,
                google_api_key=google_api_key,
                google_cx=google_cx,
                seen_urls=st.session_state.seen_urls,
            )
        if err:
            st.error(err)
        else:
            if src_info and "|" in src_info:
                st.session_state.seen_urls.add(src_info.split("|", 1)[1].strip())
            st.session_state.current_img = img
            st.session_state.current_source = src_info or source_mode
            st.session_state.current_query = q
            st.session_state.current_pred = predict_pil(model, class_names, img)

    def render_review_card(img: Image.Image, pred: Dict, source: str, query: str):
        col_img, col_res = st.columns([1.05, 1.15])
        with col_img:
            st.image(img, use_container_width=True)
            st.caption(f"Từ khóa: `{query}`")
            if source:
                st.caption(f"Nguồn: {source[:120]}")

        with col_res:
            final_label, rule_note = apply_weight_rule(pred, use_weight_rule, weight_g)
            m1, m2 = st.columns(2)
            m1.metric("AI dự đoán", final_label)
            m2.metric("Độ tự tin (Top-1)", f"{pred['confidence'] * 100:.2f}%")

            if rule_note:
                st.info(f"⚖️ {rule_note}")

            if pred["confidence"] < 0.70 or pred["margin"] < 0.25:
                st.warning(
                    f"⚠️ Chênh lệch Top-1 và Top-2 thấp ({pred['label']} vs. {pred['top2_label']}, "
                    f"margin={pred['margin']*100:.1f}%). Nên kiểm tra kỹ trước khi gắn nhãn!"
                )
            elif pred["label"] == "Thiet bi":
                st.warning(
                    "Lưu ý từ đánh giá gốc: mô hình đang có xu hướng dự đoán thiên lệch về **Thiet bi** — hãy kiểm tra kỹ."
                )

            st.write("**Top-3 xác suất:**")
            top3_df = pd.DataFrame(
                [{"Nhãn": n, "Xác suất (%)": round(p * 100, 2)} for n, p in pred["top3"]]
            ).set_index("Nhãn")
            st.bar_chart(top3_df, height=160)

            st.markdown("---")
            st.write("### Đánh giá kết quả của AI")
            b_ok, b_bad = st.columns(2)
            if b_ok.button("✅ AI đoán đúng", use_container_width=True, key="btn_ok"):
                saved_to = save_feedback(
                    img,
                    source,
                    query,
                    final_label,
                    pred["confidence"],
                    final_label,
                    weight_g if use_weight_rule else None,
                    active_model_path.name,
                )
                st.success(f"Đã lưu nhãn đúng **{final_label}** (`{saved_to.name}`).")
                st.session_state.current_pred = None
                st.session_state.current_img = None
                st.rerun()

            default_idx = (
                class_names.index(final_label) if final_label in class_names else 0
            )
            correct_label = st.selectbox(
                "Nếu AI đoán sai, chọn thẻ nhãn đúng:",
                class_names,
                index=default_idx,
                key="select_true_label",
            )
            if b_bad.button(
                "❌ Lưu nhãn sửa sai", type="primary", use_container_width=True, key="btn_bad"
            ):
                saved_to = save_feedback(
                    img,
                    source,
                    query,
                    final_label,
                    pred["confidence"],
                    correct_label,
                    weight_g if use_weight_rule else None,
                    active_model_path.name,
                )
                st.success(
                    f"Đã ghi nhận sửa sai: ~~{final_label}~~ → **{correct_label}** (`{saved_to.name}`)."
                )
                st.session_state.current_pred = None
                st.session_state.current_img = None
                st.rerun()

    if st.session_state.current_img is not None and st.session_state.current_pred is not None:
        render_review_card(
            st.session_state.current_img,
            st.session_state.current_pred,
            st.session_state.current_source,
            st.session_state.current_query,
        )
    else:
        st.info("Bấm **“🎲 Lấy ảnh mới & Đoán”** ở trên để bắt đầu một lượt kiểm tra mới.")


# ==============================================================================
# TAB 2: TẢI ẢNH THỦ CÔNG / CHỤP CAMERA (DỰ PHÒNG OFFLINE)
# ==============================================================================
with tab_upload:
    up_col, cam_col = st.columns(2)
    chosen_img: Optional[Image.Image] = None
    chosen_src = ""
    with up_col:
        uploaded = st.file_uploader(
            "Tải ảnh rác từ máy", type=["jpg", "jpeg", "png", "webp", "bmp"]
        )
        if uploaded is not None:
            chosen_img = Image.open(uploaded).convert("RGB")
            chosen_src = f"upload:{uploaded.name}"
    with cam_col:
        cam_photo = st.camera_input("Chụp trực tiếp từ webcam / điện thoại")
        if cam_photo is not None:
            chosen_img = Image.open(cam_photo).convert("RGB")
            chosen_src = "camera"

    if chosen_img is not None:
        pred_u = predict_pil(model, class_names, chosen_img)
        final_u, rule_u = apply_weight_rule(pred_u, use_weight_rule, weight_g)
        c1, c2 = st.columns(2)
        with c1:
            st.image(chosen_img, use_container_width=True)
        with c2:
            st.metric("AI dự đoán", final_u)
            st.metric("Độ tự tin", f"{pred_u['confidence']*100:.2f}%")
            if rule_u:
                st.info(f"⚖️ {rule_u}")
            st.write(
                pd.DataFrame(pred_u["top3"], columns=["Nhãn", "Xác suất"]).assign(
                    **{"Xác suất (%)": lambda d: (d["Xác suất"] * 100).round(2)}
                )[["Nhãn", "Xác suất (%)"]]
            )
            lbl_u = st.selectbox(
                "Nhãn đúng để lưu vào bộ học lại:",
                class_names,
                index=class_names.index(final_u) if final_u in class_names else 0,
                key="upload_true_lbl",
            )
            if st.button("💾 Lưu ảnh này vào bộ dữ liệu sửa lỗi", use_container_width=True):
                save_feedback(
                    chosen_img,
                    chosen_src,
                    "manual",
                    final_u,
                    pred_u["confidence"],
                    lbl_u,
                    weight_g if use_weight_rule else None,
                    active_model_path.name,
                )
                st.success(f"Đã lưu với nhãn **{lbl_u}**.")


# ==============================================================================
# TAB 3: HUẤN LUYỆN LẠI THEO BATCH & XUẤT FILE .KERAS MỚI
# ==============================================================================
with tab_retrain:
    df_log = load_review_log()
    st.subheader("1. Dữ liệu đã thu thập để học lại")
    if df_log.empty:
        st.info("Chưa có ảnh nào được đánh giá. Hãy sang tab **Lấy ảnh random & Review** trước nhé.")
    else:
        counts = df_log["true_label"].value_counts().reindex(class_names, fill_value=0)
        st.bar_chart(counts, height=200)
        wrong_cnt = int((df_log["is_correct"] == 0).sum())
        st.caption(
            f"Tổng: **{len(df_log)}** ảnh | Trong đó **{wrong_cnt}** ca sửa sai "
            f"(nên ưu tiên gom đều 5–10 ảnh mỗi lớp hay nhầm trước khi bấm học lại)."
        )

    st.subheader("2. Cấu hình Retrain an toàn (không ghi đè model gốc)")
    p1, p2, p3, p4 = st.columns(4)
    epochs = p1.number_input("Số epoch", min_value=1, max_value=50, value=8)
    lr = p2.select_slider(
        "Learning rate", options=[1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3], value=1e-4
    )
    unfreeze_n = p3.selectbox(
        "Số layer cuối mở khóa",
        [1, 2, 4],
        index=1,
        help="2 = chỉ fine-tune Dense(100) và Dense(11), đóng băng toàn bộ MobileNetV2.",
    )
    use_cw = p4.checkbox("Cân bằng trọng số lớp", value=True)
    use_aug = st.checkbox("Tăng cường ảnh (lật ngang + chỉnh sáng nhẹ)", value=True)

    if st.button(
        "🚀 Bắt đầu học lại & Xuất file .keras mới",
        type="primary",
        disabled=len(df_log) < 4,
    ):
        with st.spinner("Đang fine-tune các layer cuối và xuất file .keras mới..."):
            try:
                res = safe_batch_retrain(
                    base_model_path=active_model_path,
                    class_names=class_names,
                    df_log=df_log,
                    epochs=int(epochs),
                    learning_rate=float(lr),
                    use_class_weight=use_cw,
                    use_augmentation=use_aug,
                    unfreeze_last_n=int(unfreeze_n),
                )
                st.session_state.last_retrain = res
            except Exception as exc:
                st.error(f"Huấn luyện thất bại: {exc}")

    if st.session_state.last_retrain is not None:
        res = st.session_state.last_retrain
        out_p: Path = res["output_path"]
        delta = res["acc_after"] - res["acc_before"]
        st.success(f"Đã tạo model mới: **`{out_p.name}`**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Val Accuracy trước", f"{res['acc_before']:.1f}%")
        m2.metric("Val Accuracy sau", f"{res['acc_after']:.1f}%", delta=f"{delta:+.1f}%")
        m3.metric("Mẫu train / val", f"{res['n_train']} / {res['n_val']}")

        hist = res["history"]
        if "loss" in hist:
            st.line_chart(pd.DataFrame(hist))

        c_use, c_dl = st.columns(2)
        with c_use:
            if st.button("✅ Đặt model mới này làm mặc định", use_container_width=True):
                set_active_model_path(out_p)
                st.cache_resource.clear()
                st.success(f"Đã chuyển sang chạy `{out_p.name}`.")
                st.rerun()
        with c_dl:
            st.download_button(
                "⬇️ Tải file .keras mới về máy",
                data=out_p.read_bytes(),
                file_name=out_p.name,
                mime="application/octet-stream",
                use_container_width=True,
            )

    st.subheader("3. Các phiên bản model đã lưu (`models/`)")
    saved_models = sorted(MODELS_DIR.glob("keras_model_v*.keras"), reverse=True)
    if saved_models:
        for mp in saved_models:
            col_n, col_act, col_dl = st.columns([3, 1.4, 1.4])
            col_n.write(
                f"`{mp.name}` ({mp.stat().st_size / (1024*1024):.2f} MB)"
                + ("  ← **đang chạy**" if mp.resolve() == active_model_path.resolve() else "")
            )
            if col_act.button("Dùng bản này", key=f"use_{mp.name}", use_container_width=True):
                set_active_model_path(mp)
                st.cache_resource.clear()
                st.rerun()
            col_dl.download_button(
                "Tải .keras",
                data=mp.read_bytes(),
                file_name=mp.name,
                mime="application/octet-stream",
                key=f"dl_{mp.name}",
                use_container_width=True,
            )
    else:
        st.caption("Chưa có phiên bản `.keras` mới nào được xuất.")


# ==============================================================================
# TAB 4: LỊCH SỬ REVIEW & RETRAIN
# ==============================================================================
with tab_history:
    df_h = load_review_log()
    st.subheader("Nhật ký kiểm tra ảnh")
    if df_h.empty:
        st.info("Chưa có dữ liệu.")
    else:
        st.dataframe(df_h.iloc[::-1], use_container_width=True, height=340)
        st.download_button(
            "⬇️ Xuất review_log.csv",
            data=REVIEW_LOG_PATH.read_bytes(),
            file_name="review_log.csv",
            mime="text/csv",
        )

    if BACKUP_LOG_PATH.exists():
        st.subheader("Lịch sử xuất file .keras")
        st.dataframe(pd.read_csv(BACKUP_LOG_PATH).iloc[::-1], use_container_width=True)