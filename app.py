"""Aplikasi Web Interaktif Streamlit — UAS Text Mining:
Perbandingan Performa Machine Learning Klasik dan Transformer untuk Klasifikasi
Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG).
"""
import importlib.util
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Path & Impor Modul Preprocessing (TANPA mengubah file di data/ maupun model/)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "model"
INDOBERT_DIR = MODEL_DIR / "indobert"
FIG_DIR = ROOT_DIR / "notebook" / "fig"


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat modul {module_name} dari {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_prep_klasik_mod = _load_module_from_path("_uas_preprocess_klasik", MODEL_DIR / "preprocess_klasik.py")
VARIAN = _prep_klasik_mod.VARIAN
bersihkan = _prep_klasik_mod.bersihkan
muat_cache = _prep_klasik_mod.muat_cache

_prep_ib_mod = _load_module_from_path("_uas_preprocess_indobert", INDOBERT_DIR / "preprocess_indobert.py")
bersihkan_p1 = _prep_ib_mod.bersihkan_p1

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Sistem Desain Editorial-Modern (100% Flat)
# Palet: Ivory Mist (#F7F2E0), Night Bordeaux (#5B0015), Cool Horizon (#80AEE8)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis Sentimen MBG — ML Klasik vs IndoBERT",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABELS = ["Negatif", "Netral", "Positif"]
LABEL_STYLES = {
    "Positif": {
        "pill_bg": "#80AEE8",
        "pill_border": "1.5px solid #5B0015",
        "pill_text": "#5B0015",
        "bar": "#80AEE8",
    },
    "Netral": {
        "pill_bg": "#F7F2E0",
        "pill_border": "1.5px solid #5B0015",
        "pill_text": "#5B0015",
        "bar": "#5C474B",
    },
    "Negatif": {
        "pill_bg": "#5B0015",
        "pill_border": "1.5px solid #5B0015",
        "pill_text": "#F7F2E0",
        "bar": "#5B0015",
    },
}

CONTOH_KOMENTAR = {
    "Positif": "wahh enak bgt mbg nya lezat dan juga yummy lagi😊😊😊😊",
    "Negatif": "Secara nalar aja bansos aja di korupsi sama pejabat apalagi makan gratis ini😅",
    "Netral": "Rikques nasi udug telur ayam sama apel semoga di baca ☺️👍",
    "Sarkasme": "Nyata di lapangan isi belatung 😂",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #2A0D13;
    }

    h1, h2, h3, .font-display {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }

    /* Kanvas Utama Ivory Mist (#F7F2E0) */
    .stApp {
        background-color: #F7F2E0 !important;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3.25rem !important;
        max-width: 1280px !important;
    }
    header[data-testid="stHeader"] {
        background-color: #F7F2E0 !important;
    }
    footer {
        visibility: hidden;
    }
    #MainMenu {
        visibility: hidden;
    }

    /* Sidebar Night Bordeaux (#5B0015) */
    [data-testid="stSidebar"] {
        background-color: #5B0015 !important;
        border-right: 1.5px solid #5B0015 !important;
    }
    [data-testid="stSidebar"] * {
        color: #F7F2E0;
    }
    .sidebar-brand {
        padding: 0.2rem 0 1.25rem 0;
        border-bottom: 1px solid rgba(247, 242, 224, 0.22);
        margin-bottom: 1.15rem;
    }
    .sidebar-pill-tag {
        display: inline-block;
        background-color: #80AEE8;
        color: #5B0015 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .sidebar-brand-title {
        color: #F7F2E0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.3rem 0;
    }
    .sidebar-brand-sub {
        color: #E2DAC5 !important;
        font-size: 0.8rem;
        line-height: 1.45;
        margin: 0;
    }
    .sidebar-section-label {
        color: #80AEE8 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0 0 0.55rem 0;
    }

    /* Navigasi Vertikal di Sidebar: Aktif = Pill Cool Horizon (#80AEE8) + Teks #5B0015 */
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.4rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        background-color: transparent !important;
        border: 1px solid rgba(247, 242, 224, 0.16) !important;
        border-radius: 999px !important;
        padding: 0.62rem 1rem !important;
        margin: 0 !important;
        cursor: pointer !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: rgba(247, 242, 224, 0.1) !important;
        border-color: #80AEE8 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
        color: #F7F2E0 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #80AEE8 !important;
        border-color: #80AEE8 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #5B0015 !important;
        font-weight: 700 !important;
    }

    /* Info Model Aktif di Sidebar Bawah */
    .sidebar-footer {
        margin-top: 1.75rem;
        padding-top: 1.15rem;
        border-top: 1px solid rgba(247, 242, 224, 0.22);
    }
    .sidebar-badge {
        background-color: rgba(247, 242, 224, 0.08);
        border: 1px solid rgba(247, 242, 224, 0.2);
        border-radius: 14px;
        padding: 0.72rem 0.9rem;
        margin-bottom: 0.6rem;
    }
    .sidebar-badge-head {
        color: #F7F2E0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.82rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #80AEE8;
    }
    .status-dot-warn {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #F7F2E0;
    }
    .sidebar-badge-meta {
        color: #E2DAC5 !important;
        font-size: 0.74rem;
        line-height: 1.38;
        margin: 0;
    }

    /* Hero Banner / Header Tiap Halaman */
    .page-header {
        margin-bottom: 1.6rem;
        padding-bottom: 1.15rem;
        border-bottom: 1.5px solid #5B0015;
    }
    .page-tag-pill {
        display: inline-block;
        background-color: #5B0015;
        color: #F7F2E0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .page-title {
        color: #5B0015 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 0 0 0.35rem 0;
        line-height: 1.15;
    }
    .page-subtitle {
        color: #5C474B !important;
        font-size: 0.94rem;
        line-height: 1.55;
        margin: 0;
    }
    .section-title {
        color: #5B0015 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.18rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 1.35rem 0 0.8rem 0;
    }

    /* 3 Gaya Kartu Flat (border-radius: 18px, Tanpa Shadow) */
    .flat-card {
        border-radius: 18px;
        padding: 1.3rem 1.4rem;
        margin-bottom: 0.9rem;
        box-shadow: none !important;
    }
    .card-white {
        background-color: #FFFFFF;
        border: 1.5px solid #E2DAC5;
        color: #2A0D13;
    }
    .card-white-strong {
        background-color: #FFFFFF;
        border: 1.5px solid #5B0015;
        color: #2A0D13;
    }
    .card-horizon {
        background-color: #80AEE8;
        border: 1.5px solid #5B0015;
        color: #5B0015;
    }
    .card-bordeaux {
        background-color: #5B0015;
        border: 1.5px solid #5B0015;
        color: #F7F2E0;
    }

    .card-kicker {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 0 0 0.3rem 0;
    }
    .card-white .card-kicker, .card-white-strong .card-kicker {
        color: #5C474B;
    }
    .card-horizon .card-kicker {
        color: #5B0015;
    }
    .card-bordeaux .card-kicker {
        color: #80AEE8;
    }

    .card-title {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.06rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.3rem 0;
    }
    .card-white .card-title, .card-white-strong .card-title {
        color: #5B0015;
    }
    .card-horizon .card-title {
        color: #5B0015;
    }
    .card-bordeaux .card-title {
        color: #F7F2E0;
    }

    .card-metric-big {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin: 0.2rem 0 0.35rem 0;
        line-height: 1.1;
    }
    .card-white .card-metric-big, .card-white-strong .card-metric-big, .card-horizon .card-metric-big {
        color: #5B0015;
    }
    .card-bordeaux .card-metric-big {
        color: #F7F2E0;
    }

    .card-sub {
        font-size: 0.84rem;
        line-height: 1.48;
        margin: 0;
    }
    .card-white .card-sub, .card-white-strong .card-sub {
        color: #5C474B;
    }
    .card-horizon .card-sub {
        color: #2A0D13;
        font-weight: 500;
    }
    .card-bordeaux .card-sub {
        color: #F7F2E0;
    }

    /* Tombol Utama (#5B0015, Teks #F7F2E0, Hover #7A001E) & Tombol Pill (#80AEE8, Teks #5B0015) */
    div.stButton > button[kind="primary"], div.stDownloadButton > button {
        background-color: #5B0015 !important;
        color: #F7F2E0 !important;
        border: 1.5px solid #5B0015 !important;
        border-radius: 999px !important;
        padding: 0.58rem 1.45rem !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="primary"] *, div.stDownloadButton > button * {
        color: #F7F2E0 !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button:hover {
        background-color: #7A001E !important;
        border-color: #7A001E !important;
        color: #F7F2E0 !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #80AEE8 !important;
        color: #5B0015 !important;
        border: 1.5px solid #5B0015 !important;
        border-radius: 999px !important;
        padding: 0.45rem 0.95rem !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="secondary"] * {
        color: #5B0015 !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #6B9EE0 !important;
        color: #5B0015 !important;
    }

    /* Input Area Putih Bersih dengan Border #E2DAC5 / Fokus #5B0015 */
    .stTextArea textarea, .stTextInput input, [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1.5px solid #E2DAC5 !important;
        border-radius: 14px !important;
        color: #2A0D13 !important;
        font-size: 0.92rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #5B0015 !important;
        box-shadow: none !important;
    }
    .stTextArea label, .stTextInput label, .stSelectbox label, .stFileUploader label {
        color: #5B0015 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
    }

    /* Badge Sentimen & Bar Probabilitas Flat */
    .pred-label-pill {
        display: inline-block;
        padding: 0.38rem 0.95rem;
        border-radius: 999px;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700;
        font-size: 0.88rem;
        margin: 0.35rem 0 0.95rem 0;
    }
    .prob-row {
        margin-bottom: 0.6rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        font-weight: 700;
        color: #2A0D13;
        margin-bottom: 0.22rem;
    }
    .prob-track {
        width: 100%;
        height: 9px;
        background-color: #F7F2E0;
        border: 1px solid #E2DAC5;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .preproc-code {
        background-color: #FFFFFF;
        border: 1.5px solid #E2DAC5;
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.83rem;
        color: #2A0D13;
        word-break: break-word;
    }

    /* Tabel Minimalis pada Kartu Putih (#FFFFFF) */
    .table-card-wrapper {
        background-color: #FFFFFF;
        border: 1.5px solid #E2DAC5;
        border-radius: 18px;
        padding: 0.6rem 1.1rem;
        margin: 0.4rem 0 1.2rem 0;
    }
    .minimal-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
    }
    .minimal-table th {
        text-align: left;
        color: #5B0015;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 0.8rem 0.85rem;
        border-bottom: 1.5px solid #5B0015;
        background-color: #FFFFFF;
    }
    .minimal-table td {
        color: #2A0D13;
        padding: 0.82rem 0.85rem;
        border-bottom: 1px solid #E2DAC5;
        vertical-align: top;
        line-height: 1.48;
    }
    .minimal-table tr:last-child td {
        border-bottom: none;
    }
    .row-highlight td {
        background-color: #80AEE8;
        color: #5B0015;
        font-weight: 700;
    }

    hr.thin-divider {
        border: none;
        border-top: 1.5px solid #5B0015;
        margin: 1.85rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pemuatan Model & Data dengan Cache (@st.cache_resource & @st.cache_data)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Logistic Regression V3...")
def load_klasik_model():
    """Muat bundel model/klasik_terbaik.pkl dan stem_cache.json secara read-only."""
    cache_path = MODEL_DIR / "stem_cache.json"
    if cache_path.exists():
        muat_cache(str(cache_path))

    pkl_path = MODEL_DIR / "klasik_terbaik.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"File model klasik tidak ditemukan di: {pkl_path}")

    bundel = joblib.load(pkl_path)
    pipeline = bundel["pipeline"] if isinstance(bundel, dict) else bundel
    opsi_v3 = VARIAN["V3_norm_negasi_stem"]
    labels = bundel.get("labels", LABELS) if isinstance(bundel, dict) else LABELS
    meta = bundel.get("metadata", {}) if isinstance(bundel, dict) else {}
    return {
        "pipeline": pipeline,
        "opsi": opsi_v3,
        "varian": "V3_norm_negasi_stem",
        "labels": labels,
        "metadata": meta,
    }


def _ambil_hf_model_id() -> str:
    """Ambil HF_MODEL_ID dari environment variable atau st.secrets secara aman."""
    env_id = os.environ.get("HF_MODEL_ID", "").strip()
    if env_id:
        return env_id
    try:
        secret_id = str(st.secrets.get("HF_MODEL_ID", "")).strip()
        if secret_id:
            return secret_id
    except Exception:
        pass
    return ""


@st.cache_resource(show_spinner="Memuat model IndoBERT (E4b - Focal Loss, P1)...")
def load_indobert_model():
    """Muat IndoBERT dari model/indobert lokal jika model.safetensors tersedia;
    jika tidak tersedia (mis. di Streamlit Cloud), muat dari Hugging Face Hub via HF_MODEL_ID.
    """
    local_safetensors = INDOBERT_DIR / "model.safetensors"
    hf_model_id = _ambil_hf_model_id()

    if local_safetensors.exists():
        sumber = str(INDOBERT_DIR)
        mode_sumber = "Lokal (model/indobert)"
    elif hf_model_id:
        sumber = hf_model_id
        mode_sumber = f"HF Hub ({hf_model_id})"
    else:
        return {
            "ready": False,
            "sumber": None,
            "error": (
                "File lokal model/indobert/model.safetensors tidak ditemukan dan variabel HF_MODEL_ID belum diatur. "
                "Untuk deployment di Streamlit Community Cloud, tambahkan HF_MODEL_ID = \"username/repo-indobert\" "
                "pada App Settings > Secrets atau atur environment variable HF_MODEL_ID."
            ),
        }

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(sumber)
        model = AutoModelForSequenceClassification.from_pretrained(sumber)
        model.to(device)
        model.eval()
        vocab = set(tokenizer.get_vocab().keys())
        return {
            "ready": True,
            "sumber": mode_sumber,
            "device": str(device),
            "tokenizer": tokenizer,
            "model": model,
            "vocab": vocab,
            "max_length": 128,
            "error": None,
        }
    except Exception as exc:
        return {
            "ready": False,
            "sumber": mode_sumber,
            "error": f"Gagal memuat model IndoBERT dari {sumber}: {exc}",
        }


@st.cache_data(show_spinner=False)
def load_csv_data(rel_path: str) -> pd.DataFrame:
    full_path = ROOT_DIR / rel_path
    if not full_path.exists():
        return pd.DataFrame()
    return pd.read_csv(full_path, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_image_cached(rel_path: str):
    full_path = ROOT_DIR / rel_path
    if not full_path.exists():
        return None
    return Image.open(full_path)


# ---------------------------------------------------------------------------
# Fungsi Inferensi (Single & Batch) dengan Preprocessing Identik Training
# ---------------------------------------------------------------------------
def prediksi_klasik(teks_list: list[str], klasik_bundle: dict) -> list[dict]:
    opsi_v3 = klasik_bundle["opsi"]
    pipeline = klasik_bundle["pipeline"]
    labels = klasik_bundle["labels"]

    teks_bersih_list = [bersihkan(t, **opsi_v3) for t in teks_list]
    probs_all = pipeline.predict_proba(teks_bersih_list)
    preds_idx = np.argmax(probs_all, axis=1)

    hasil = []
    for t_asli, t_bersih, p_vec, idx in zip(teks_list, teks_bersih_list, probs_all, preds_idx):
        lbl = labels[int(idx)]
        prob_map = {labels[i]: float(p_vec[i]) for i in range(len(labels))}
        hasil.append(
            {
                "teks_asli": t_asli,
                "teks_bersih": t_bersih,
                "label": lbl,
                "confidence": float(p_vec[int(idx)]),
                "probs": prob_map,
            }
        )
    return hasil


def prediksi_indobert(teks_list: list[str], ib_bundle: dict, batch_size: int = 32) -> list[dict]:
    if not ib_bundle.get("ready"):
        return []

    tokenizer = ib_bundle["tokenizer"]
    model = ib_bundle["model"]
    vocab = ib_bundle["vocab"]
    max_len = ib_bundle.get("max_length", 128)
    device = next(model.parameters()).device

    teks_p1_list = [bersihkan_p1(t, vocab) for t in teks_list]
    hasil = []

    with torch.no_grad():
        for start in range(0, len(teks_p1_list), batch_size):
            chunk_asli = teks_list[start : start + batch_size]
            chunk_p1 = teks_p1_list[start : start + batch_size]
            enc = tokenizer(
                chunk_p1,
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds_idx = np.argmax(probs, axis=1)

            for t_asli, t_p1, p_vec, idx in zip(chunk_asli, chunk_p1, probs, preds_idx):
                lbl = LABELS[int(idx)]
                prob_map = {LABELS[i]: float(p_vec[i]) for i in range(len(LABELS))}
                hasil.append(
                    {
                        "teks_asli": t_asli,
                        "teks_bersih": t_p1,
                        "label": lbl,
                        "confidence": float(p_vec[int(idx)]),
                        "probs": prob_map,
                    }
                )
    return hasil


def render_kartu_prediksi(judul_model: str, subjudul_model: str, hasil: dict, is_highlight: bool = False) -> str:
    label = hasil["label"]
    conf = hasil["confidence"] * 100
    probs = hasil["probs"]
    st_cfg = LABEL_STYLES.get(label, LABEL_STYLES["Netral"])
    card_cls = "card-white-strong" if is_highlight else "card-white"

    bars_html = ""
    for k in ["Positif", "Netral", "Negatif"]:
        pct = probs.get(k, 0.0) * 100
        bar_color = LABEL_STYLES[k]["bar"]
        bars_html += (
            f'<div class="prob-row">'
            f'<div class="prob-header"><span>{k}</span><span>{pct:.1f}%</span></div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%; background:{bar_color};"></div></div>'
            f"</div>"
        )

    return (
        f'<div class="flat-card {card_cls}">'
        f'<p class="card-kicker">{subjudul_model}</p>'
        f'<p class="card-title">{judul_model}</p>'
        f'<div class="pred-label-pill" style="background-color:{st_cfg["pill_bg"]}; '
        f'border:{st_cfg["pill_border"]}; color:{st_cfg["pill_text"]};">'
        f"Prediksi: {label} &nbsp;&middot;&nbsp; Confidence {conf:.2f}%"
        f"</div>"
        f"{bars_html}"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Inisialisasi Model & Navigasi Sidebar Night Bordeaux (#5B0015)
# ---------------------------------------------------------------------------
klasik_bundle = load_klasik_model()
ib_bundle = load_indobert_model()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <span class="sidebar-pill-tag">TEXT MINING UAS</span>
            <p class="sidebar-brand-title">Sentimen Kebijakan MBG</p>
            <p class="sidebar-brand-sub">Komparasi ML Klasik dan Transformer pada Komentar YouTube</p>
        </div>
        <p class="sidebar-section-label">Menu Navigasi</p>
        """,
        unsafe_allow_html=True,
    )

    halaman = st.radio(
        "Navigasi",
        options=[
            "Prediksi Sentimen",
            "Evaluasi Model",
            "Eksplorasi Data",
            "Error Analysis",
        ],
        label_visibility="collapsed",
    )

    ib_dot_cls = "status-dot" if ib_bundle.get("ready") else "status-dot-warn"
    ib_status_txt = ib_bundle.get("sumber") if ib_bundle.get("ready") else "Belum Terhubung"

    st.markdown(
        f"""
        <div class="sidebar-footer">
            <p class="sidebar-section-label">Status Model Aktif</p>
            <div class="sidebar-badge">
                <p class="sidebar-badge-head"><span class="status-dot"></span>Logistic Regression V3</p>
                <p class="sidebar-badge-meta">TF-IDF (1,2)-gram &middot; Balanced &middot; 10.052 fitur</p>
            </div>
            <div class="sidebar-badge">
                <p class="sidebar-badge-head"><span class="{ib_dot_cls}"></span>IndoBERT Base P1 (E4b)</p>
                <p class="sidebar-badge-meta">Focal Loss (gamma=2,0) &middot; {ib_status_txt}</p>
            </div>
            <div class="sidebar-badge">
                <p class="sidebar-badge-head">Dataset Terstratifikasi</p>
                <p class="sidebar-badge-meta">1.300 komentar (1.040 latih / 260 uji, seed=42)</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# HALAMAN 1: PREDIKSI SENTIMEN
# ===========================================================================
if halaman == "Prediksi Sentimen":
    st.markdown(
        """
        <div class="page-header">
            <span class="page-tag-pill">INFERENSI INTERAKTIF</span>
            <h1 class="page-title">Prediksi Sentimen Komentar</h1>
            <p class="page-subtitle">
                Uji klasifikasi sentimen secara simultan menggunakan model Machine Learning Klasik terbaik
                (Logistic Regression V3) dan Transformer (IndoBERT Seed 42).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "input_komentar" not in st.session_state:
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Positif"]

    col_input, col_quick = st.columns([2, 1], gap="large")

    with col_quick:
        st.markdown(
            """
            <div class="flat-card card-bordeaux">
                <p class="card-kicker">SAMPEL UJI AKTUAL</p>
                <p class="card-title">Contoh Komentar Cepat</p>
                <p class="card-sub">
                    Pilih salah satu sampel komentar YouTube di bawah ini untuk mengisi kolom input secara otomatis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        q1, q2 = st.columns(2)
        if q1.button("Sampel Positif", type="secondary", width="stretch"):
            st.session_state["input_komentar"] = CONTOH_KOMENTAR["Positif"]
        if q2.button("Sampel Negatif", type="secondary", width="stretch"):
            st.session_state["input_komentar"] = CONTOH_KOMENTAR["Negatif"]

        q3, q4 = st.columns(2)
        if q3.button("Sampel Netral", type="secondary", width="stretch"):
            st.session_state["input_komentar"] = CONTOH_KOMENTAR["Netral"]
        if q4.button("Sampel Sarkasme", type="secondary", width="stretch"):
            st.session_state["input_komentar"] = CONTOH_KOMENTAR["Sarkasme"]

    with col_input:
        teks_input = st.text_area(
            "Teks Komentar YouTube",
            key="input_komentar",
            height=145,
            placeholder="Masukkan komentar mengenai Program Makan Bergizi Gratis (MBG)...",
        )
        jalankan_pred = st.button("Analisis Sentimen", type="primary")

    if jalankan_pred:
        if not teks_input or not teks_input.strip():
            st.warning("Kolom komentar masih kosong. Silakan masukkan teks komentar terlebih dahulu.")
        else:
            hasil_lr = prediksi_klasik([teks_input], klasik_bundle)[0]
            hasil_ib = prediksi_indobert([teks_input], ib_bundle)[0] if ib_bundle.get("ready") else None

            st.markdown('<p class="section-title">Hasil Klasifikasi Model</p>', unsafe_allow_html=True)
            out_kiri, out_kanan = st.columns(2, gap="large")

            with out_kiri:
                st.markdown(
                    render_kartu_prediksi(
                        "Logistic Regression (V3 Balanced)",
                        "Machine Learning Klasik Terbaik CV",
                        hasil_lr,
                        is_highlight=False,
                    ),
                    unsafe_allow_html=True,
                )
                with st.expander("Lihat Teks Hasil Preprocessing V3 (Norm + Proteksi Negasi + Stemming)"):
                    t_v3 = hasil_lr["teks_bersih"] if hasil_lr["teks_bersih"] else "(kosong setelah stopword removal)"
                    st.markdown(f'<div class="preproc-code">{t_v3}</div>', unsafe_allow_html=True)
                    st.caption(
                        "V3 menerapkan case folding, penghapusan URL/mention/hashtag/emoji/angka/tanda baca, "
                        "normalisasi kata informal, stopword removal dengan proteksi kata negasi, dan stemming Sastrawi."
                    )

            with out_kanan:
                if hasil_ib is not None:
                    st.markdown(
                        render_kartu_prediksi(
                            "IndoBERT Base P1 (E4b - Seed 42)",
                            "Transformer Fine-Tuned dengan Focal Loss",
                            hasil_ib,
                            is_highlight=True,
                        ),
                        unsafe_allow_html=True,
                    )
                    with st.expander("Lihat Teks Hasil Preprocessing Minimal P1"):
                        t_p1 = hasil_ib["teks_bersih"] if hasil_ib["teks_bersih"] else "(kosong)"
                        st.markdown(f'<div class="preproc-code">{t_p1}</div>', unsafe_allow_html=True)
                        st.caption(
                            "P1 mempertahankan tanda baca, stopword, dan struktur klausa asli; hanya menghapus URL, "
                            "mention, karakter zero-width, serta emoji di luar kosakata tokenizer."
                        )
                else:
                    st.markdown(
                        f"""
                        <div class="flat-card card-bordeaux">
                            <p class="card-kicker">Transformer IndoBERT</p>
                            <p class="card-title">Model Belum Tersedia</p>
                            <p class="card-sub">{ib_bundle.get("error", "")}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Prediksi Batch melalui File CSV</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle" style="margin-bottom:0.85rem;">'
        "Unggah file CSV yang memuat kolom <code>teks</code> untuk memproses klasifikasi sentimen secara massal "
        "pada kedua model."
        "</p>",
        unsafe_allow_html=True,
    )

    uploaded_csv = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            df_upload = pd.read_csv(uploaded_csv, encoding="utf-8-sig")
        except Exception:
            uploaded_csv.seek(0)
            df_upload = pd.read_csv(uploaded_csv)

        col_map = {c.lower().strip(): c for c in df_upload.columns}
        if "teks" not in col_map:
            st.error(f"Kolom 'teks' tidak ditemukan. Kolom yang tersedia di file: {list(df_upload.columns)}")
        else:
            kol_teks = col_map["teks"]
            st.caption(f"File dimuat: {len(df_upload)} baris komentar.")

            if st.button("Jalankan Prediksi Batch", type="primary"):
                teks_batch = df_upload[kol_teks].fillna("").astype(str).tolist()
                with st.spinner("Memproses prediksi batch pada kedua model..."):
                    out_lr = prediksi_klasik(teks_batch, klasik_bundle)
                    df_hasil = df_upload.copy()
                    df_hasil["clean_V3"] = [r["teks_bersih"] for r in out_lr]
                    df_hasil["pred_LR_V3"] = [r["label"] for r in out_lr]
                    df_hasil["conf_LR_V3"] = [round(r["confidence"], 4) for r in out_lr]

                    if ib_bundle.get("ready"):
                        out_ib = prediksi_indobert(teks_batch, ib_bundle)
                        df_hasil["clean_P1"] = [r["teks_bersih"] for r in out_ib]
                        df_hasil["pred_IndoBERT"] = [r["label"] for r in out_ib]
                        df_hasil["conf_IndoBERT"] = [round(r["confidence"], 4) for r in out_ib]

                st.dataframe(df_hasil.head(50), width="stretch", hide_index=True)
                csv_bytes = df_hasil.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    label="Unduh Hasil Prediksi CSV",
                    data=csv_bytes,
                    file_name="hasil_prediksi_batch_mbg.csv",
                    mime="text/csv",
                )


# ===========================================================================
# HALAMAN 2: EVALUASI MODEL
# ===========================================================================
elif halaman == "Evaluasi Model":
    st.markdown(
        """
        <div class="page-header">
            <span class="page-tag-pill">KOMPARASI METRIK UJI</span>
            <h1 class="page-title">Evaluasi dan Perbandingan Model</h1>
            <p class="page-subtitle">
                Perbandingan metrik kinerja antara tiga algoritma Machine Learning Klasik (varian V3_norm_negasi_stem)
                dan Transformer IndoBERT pada 260 data uji terstratifikasi.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(
            """
            <div class="flat-card card-white">
                <p class="card-kicker">Naive Bayes (V3)</p>
                <p class="card-metric-big">0,6780</p>
                <p class="card-sub">Macro F1 &middot; Accuracy 75,77%<br>Prior Seragam (alpha=0,1)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="flat-card card-white-strong">
                <p class="card-kicker">Logistic Regression (V3)</p>
                <p class="card-metric-big">0,6962</p>
                <p class="card-sub">Macro F1 &middot; Accuracy 75,77%<br>Terbaik CV Latih (0,6573)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="flat-card card-white">
                <p class="card-kicker">SVM LinearSVC (V3)</p>
                <p class="card-metric-big">0,6975</p>
                <p class="card-sub">Macro F1 &middot; Accuracy 76,54%<br>Balanced Weight (C=1)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            """
            <div class="flat-card card-horizon">
                <p class="card-kicker">IndoBERT (Seed 42)</p>
                <p class="card-metric-big">0,7237</p>
                <p class="card-sub">Macro F1 &middot; Accuracy 77,69%<br>Rerata 3 Seed: 0,7382 &plusmn; 0,0128</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-title">Tabel Perbandingan Metrik pada Data Uji (n = 260)</p>', unsafe_allow_html=True)
    df_comp = load_csv_data("data/tabel_perbandingan_akhir.csv")
    if not df_comp.empty:
        rows_html = ""
        for _, r in df_comp.iterrows():
            is_best = "IndoBERT" in str(r["Model"])
            tr_cls = ' class="row-highlight"' if is_best else ""
            rows_html += (
                f"<tr{tr_cls}>"
                f"<td>{r['Model']}</td>"
                f"<td>{r['Accuracy']:.4f}</td>"
                f"<td>{r['Precision']:.4f}</td>"
                f"<td>{r['Recall']:.4f}</td>"
                f"<td>{r['F1-score']:.4f}</td>"
                f"<td>{r['F1 Negatif']:.4f}</td>"
                f"<td>{r['F1 Netral']:.4f}</td>"
                f"<td>{r['F1 Positif']:.4f}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="table-card-wrapper">
                <table class="minimal-table">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>Macro Precision</th>
                            <th>Macro Recall</th>
                            <th>Macro F1-score</th>
                            <th>F1 Negatif</th>
                            <th>F1 Netral</th>
                            <th>F1 Positif</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-title">Visualisasi Metrik dan Confusion Matrix</p>', unsafe_allow_html=True)
    img_comp = load_image_cached("notebook/fig/perbandingan_model_akhir.png")
    if img_comp is not None:
        st.image(
            img_comp,
            caption="Perbandingan Metrik Utama dan F1-Score per Kelas Sentimen pada 260 Data Uji",
            width="stretch",
        )

    img_cm = load_image_cached("notebook/fig/cm_klasik_vs_indobert.png")
    if img_cm is not None:
        st.image(
            img_cm,
            caption="Perbandingan Confusion Matrix Data Uji (n = 260): Logistic Regression V3 vs IndoBERT Seed 42",
            width="stretch",
        )

    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-title">Uji Signifikansi Paired Bootstrap (5.000 Resampel Berpasangan, Seed = 42)</p>',
        unsafe_allow_html=True,
    )

    b_left, b_right = st.columns([3, 2], gap="large")
    with b_left:
        st.markdown(
            """
            <div class="table-card-wrapper">
                <table class="minimal-table">
                    <thead>
                        <tr>
                            <th>Perbandingan (A - B)</th>
                            <th>F1 A</th>
                            <th>F1 B</th>
                            <th>Delta F1</th>
                            <th>CI 95% Persentil</th>
                            <th>p-value</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>IndoBERT (Seed 42) - Logistic Regression (V3)</td>
                            <td>0,7237</td>
                            <td>0,6962</td>
                            <td>+0,0275</td>
                            <td>[-0,0390, +0,0927]</td>
                            <td>0,4148</td>
                        </tr>
                        <tr>
                            <td>IndoBERT (Seed 42) - SVM LinearSVC (V3)</td>
                            <td>0,7237</td>
                            <td>0,6975</td>
                            <td>+0,0263</td>
                            <td>[-0,0485, +0,1034]</td>
                            <td>0,4840</td>
                        </tr>
                        <tr>
                            <td>IndoBERT (Rerata 3 Seed) - Logistic Regression (V3)</td>
                            <td>0,7382</td>
                            <td>0,6962</td>
                            <td>+0,0419</td>
                            <td>[-0,0161, +0,0998]</td>
                            <td>0,1540</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b_right:
        st.markdown(
            """
            <div class="flat-card card-bordeaux">
                <p class="card-kicker">Rincian Irisan Kesalahan (n = 260)</p>
                <p class="card-title">Logistic Regression V3 vs IndoBERT</p>
                <p class="card-sub">
                    &middot; Salah di Logistic Regression V3: <strong>63 komentar (24,23%)</strong><br>
                    &middot; Salah di IndoBERT Seed 42: <strong>58 komentar (22,31%)</strong><br>
                    &middot; Salah di kedua model: <strong>34 komentar</strong><br>
                    &middot; Diperbaiki oleh IndoBERT: <strong>29 komentar</strong><br>
                    &middot; Benar di LR V3 saat IndoBERT salah: <strong>24 komentar</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-title">Temuan Analisis Evaluasi UAS</p>', unsafe_allow_html=True)
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown(
            """
            <div class="flat-card card-horizon">
                <p class="card-kicker">1. Performa Terbaik</p>
                <p class="card-title">IndoBERT E4b (Focal Loss, P1)</p>
                <p class="card-sub">
                    IndoBERT meraih skor tertinggi pada seluruh metrik utama (Seed 42: Accuracy 0,7769, Macro F1 0,7237;
                    rerata 3 seed: Accuracy 0,7910, Macro F1 0,7382 &plusmn; 0,0128). Peningkatan terbesar terjadi pada
                    kelas minoritas Positif (F1 naik dari 0,5667 pada LR V3 menjadi 0,6129).
                </p>
            </div>
            <div class="flat-card card-white-strong">
                <p class="card-kicker">3. Kalimat yang Sering Salah Diprediksi</p>
                <p class="card-title">Sarkasme, Mixed Sentiment, dan Kritik Implisit</p>
                <p class="card-sub">
                    Kesalahan paling banyak terjadi pada sindiran yang memakai kata pujian, komentar dengan dua klausa
                    berlawanan (memuji niat tetapi mengkritik implementasi), keluhan berbentuk narasi/humor tanpa kata
                    negatif eksplisit, serta dukungan yang bergantung pada deretan emoji.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="flat-card card-white-strong">
                <p class="card-kicker">2. Apakah Transformer Selalu Lebih Baik?</p>
                <p class="card-title">Tidak Secara Mutlak pada Setiap Kondisi</p>
                <p class="card-sub">
                    Selang kepercayaan 95% paired bootstrap [-0,0390, +0,0927] masih memuat nol akibat ukuran kelas
                    minoritas Positif yang kecil (28 sampel uji, rasio imbalance 5,68:1). Selain itu, terdapat 24 sampel
                    uji di mana LR V3 benar saat IndoBERT salah, dengan biaya komputasi klasik yang jauh lebih rendah.
                </p>
            </div>
            <div class="flat-card card-bordeaux">
                <p class="card-kicker">4. Faktor Penyebab Kesalahan</p>
                <p class="card-title">Bias Leksikal, Penghapusan Emoji P1, dan Typo</p>
                <p class="card-sub">
                    Kata bermuatan konflik/masalah (dikorupsi, sabotase, miskin) memicu prediksi Negatif meskipun
                    konteks kalimat mendukung atau netral. Penghapusan emoji di luar vocab pada P1 serta ejaan tidak
                    baku yang memecah subword juga mengurangi akurasi.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# HALAMAN 3: EKSPLORASI DATA
# ===========================================================================
elif halaman == "Eksplorasi Data":
    st.markdown(
        """
        <div class="page-header">
            <span class="page-tag-pill">PROFIL KORPUS YOUTUBE</span>
            <h1 class="page-title">Eksplorasi Data (EDA)</h1>
            <p class="page-subtitle">
                Karakteristik distribusi sentimen, panjang token subword, frekuensi kosakata, dan pola temporal
                pada 1.300 komentar YouTube terkait Program Makan Bergizi Gratis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    e1, e2, e3, e4 = st.columns(4, gap="medium")
    with e1:
        st.markdown(
            """
            <div class="flat-card card-horizon">
                <p class="card-kicker">Ukuran Korpus</p>
                <p class="card-metric-big">1.300</p>
                <p class="card-sub">Komentar YouTube bersih<br>0 nilai kosong &middot; 0 duplikat</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            """
            <div class="flat-card card-white-strong">
                <p class="card-kicker">Distribusi 3 Kelas</p>
                <p class="card-metric-big">60% / 29% / 11%</p>
                <p class="card-sub">Netral 784 &middot; Negatif 378 &middot; Positif 138</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e3:
        st.markdown(
            """
            <div class="flat-card card-bordeaux">
                <p class="card-kicker">Rasio Imbalance</p>
                <p class="card-metric-big">5,68 : 1</p>
                <p class="card-sub">Netral terhadap Positif<br>Menuntut evaluasi Macro F1</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e4:
        st.markdown(
            """
            <div class="flat-card card-white">
                <p class="card-kicker">Rentang Waktu</p>
                <p class="card-metric-big">2024 – 2026</p>
                <p class="card-sub">Maret 2024 s.d. November 2026<br>33 bulan kalender kontinu</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-title">Visualisasi Distribusi dan Frekuensi Kata</p>', unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        img_lbl = load_image_cached("notebook/fig/eda_label.png")
        if img_lbl is not None:
            st.image(img_lbl, caption="Distribusi Label Sentimen (n = 1.300)", width="stretch")
    with g2:
        img_top = load_image_cached("notebook/fig/eda_top20.png")
        if img_top is not None:
            st.image(img_top, caption="20 Kata Paling Sering Muncul", width="stretch")

    img_len = load_image_cached("notebook/fig/eda_panjang.png")
    if img_len is not None:
        st.image(
            img_len,
            caption="Distribusi Panjang Kata vs Token Subword IndoBERT (Median 14 Token, Coverage max_length=128 sebesar 99,31%)",
            width="stretch",
        )

    g3, g4 = st.columns(2, gap="medium")
    with g3:
        img_wc = load_image_cached("notebook/fig/eda_wc_all.png")
        if img_wc is not None:
            st.image(img_wc, caption="Word Cloud Keseluruhan Korpus Komentar MBG", width="stretch")
    with g4:
        img_wkt = load_image_cached("notebook/fig/eda_waktu.png")
        if img_wkt is not None:
            st.image(img_wkt, caption="Distribusi Temporal Bulanan (Maret 2024 – November 2026)", width="stretch")

    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Penjelajah Sampel Dataset (data/data_label.csv)</p>', unsafe_allow_html=True)

    df_label = load_csv_data("data/data_label.csv")
    if not df_label.empty:
        f1, f2 = st.columns([1, 2], gap="medium")
        with f1:
            filter_lbl = st.selectbox(
                "Filter Kelas Sentimen",
                options=["Semua Kelas", "Positif", "Netral", "Negatif"],
            )
        with f2:
            kata_cari = st.text_input(
                "Cari Kata Kunci",
                placeholder="Ketik kata kunci (contoh: gizi, susu, keracunan, korupsi)...",
            )

        df_view = df_label.copy()
        if filter_lbl != "Semua Kelas":
            df_view = df_view[df_view["label"] == filter_lbl]
        if kata_cari.strip():
            df_view = df_view[df_view["teks"].str.contains(kata_cari.strip(), case=False, na=False)]

        st.caption(f"Menampilkan {len(df_view)} dari {len(df_label)} komentar (teks asli beserta emoji).")
        st.dataframe(
            df_view[["id", "tanggal", "label", "teks"]],
            width="stretch",
            hide_index=True,
            height=380,
        )


# ===========================================================================
# HALAMAN 4: ERROR ANALYSIS
# ===========================================================================
elif halaman == "Error Analysis":
    st.markdown(
        """
        <div class="page-header">
            <span class="page-tag-pill">DIAGNOSTIK KESALAHAN PREDIKSI</span>
            <h1 class="page-title">Error Analysis Kualitatif</h1>
            <p class="page-subtitle">
                Analisis mendalam terhadap 12 sampel salah prediksi IndoBERT (Seed 42) yang mewakili seluruh
                6 kombinasi kesalahan antar-kelas pada data uji.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        st.markdown(
            """
            <div class="flat-card card-bordeaux">
                <p class="card-kicker">Pola 1</p>
                <p class="card-title">Sarkasme Implisit</p>
                <p class="card-sub">
                    Penggunaan kata pujian permukaan ("iklan pasti sangat bagus") untuk menyindir realitas implementasi
                    di lapangan (ID 232).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="flat-card card-white-strong">
                <p class="card-kicker">Pola 2</p>
                <p class="card-title">Mixed Sentiment</p>
                <p class="card-sub">
                    Komentar memuat pujian terhadap niat kebijakan sekaligus penolakan terhadap pengelolaan atau syarat
                    anti-korupsi (ID 742, ID 126).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            """
            <div class="flat-card card-horizon">
                <p class="card-kicker">Pola 3</p>
                <p class="card-title">Hilangnya Emoji di P1</p>
                <p class="card-sub">
                    Kalimat deklaratif yang ekspresi afeksinya dibawa oleh deretan emoji kehilangan sinyal sentimen saat
                    emoji dihapus (ID 1009, ID 193, ID 254).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            """
            <div class="flat-card card-white">
                <p class="card-kicker">Pola 4</p>
                <p class="card-title">Bias Kata Kunci</p>
                <p class="card-sub">
                    Kemunculan leksikon negatif/konflik (sabotase, miskin, turunkan harga) menggeser prediksi ke Negatif
                    pada komentar pembelaan atau netral (ID 528, ID 29, ID 54).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-title">Daftar 12 Kasus Salah Prediksi Representatif</p>', unsafe_allow_html=True)
    df_err = load_csv_data("data/error_analysis_final.csv")
    if not df_err.empty:
        df_err["Pasangan Kesalahan"] = df_err["Label Sebenarnya"] + " -> " + df_err["Prediksi"]
        opsi_pasangan = ["Semua Pasangan Kesalahan"] + sorted(df_err["Pasangan Kesalahan"].unique().tolist())

        col_f, _ = st.columns([1, 2])
        with col_f:
            filter_err = st.selectbox("Filter Pasangan Kesalahan (Aktual -> Prediksi)", options=opsi_pasangan)

        df_err_tampil = (
            df_err if filter_err == "Semua Pasangan Kesalahan" else df_err[df_err["Pasangan Kesalahan"] == filter_err]
        )
        st.caption(f"Menampilkan {len(df_err_tampil)} dari {len(df_err)} sampel analisis kesalahan (beserta emoji asli).")

        rows_err_html = ""
        for _, r in df_err_tampil.iterrows():
            rows_err_html += (
                f"<tr>"
                f"<td><strong>{int(r['ID'])}</strong></td>"
                f"<td>{r['Label Sebenarnya']}</td>"
                f"<td>{r['Prediksi']}</td>"
                f"<td>{r['Teks']}</td>"
                f"<td>{r['Analisis']}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="table-card-wrapper">
                <table class="minimal-table">
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Aktual</th>
                            <th>Prediksi</th>
                            <th>Teks Komentar</th>
                            <th>Analisis Penyebab Kesalahan</th>
                        </tr>
                    </thead>
                    <tbody>{rows_err_html}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("File data/error_analysis_final.csv tidak ditemukan.")
