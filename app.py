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
# Konfigurasi Halaman & Sistem Desain Analytics Admin Dashboard
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MBG Sentiment Dashboard — ML Klasik vs IndoBERT",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABELS = ["Negatif", "Netral", "Positif"]
LABEL_STYLES = {
    "Positif": {
        "badge_bg": "#22C55E",
        "badge_text": "#FFFFFF",
        "bar": "#22C55E",
    },
    "Netral": {
        "badge_bg": "#38BDF8",
        "badge_text": "#FFFFFF",
        "bar": "#38BDF8",
    },
    "Negatif": {
        "badge_bg": "#EC4899",
        "badge_text": "#FFFFFF",
        "bar": "#EC4899",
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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #1E293B;
    }

    h1, h2, h3, .font-heading {
        font-family: 'Poppins', 'Inter', sans-serif !important;
        color: #1E293B;
    }

    /* Kanvas Utama (#F5F6FA) */
    .stApp {
        background-color: #F5F6FA !important;
    }
    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px !important;
    }
    header[data-testid="stHeader"] {
        background-color: #F5F6FA !important;
    }
    footer {
        visibility: hidden;
    }
    #MainMenu {
        visibility: hidden;
    }

    /* Sidebar Putih Bersih (#FFFFFF) + Header Brand Pink-Ungu */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #EAECEF !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0 !important;
    }
    .sidebar-brand-banner {
        background: linear-gradient(135deg, #EC407A 0%, #8E44AD 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.25rem;
        border-radius: 12px;
        margin: 0.25rem 0 1.25rem 0;
        box-shadow: 0 4px 12px rgba(233, 58, 125, 0.22);
    }
    .sidebar-brand-tag {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.2);
        color: #FFFFFF !important;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
    }
    .sidebar-brand-title {
        color: #FFFFFF !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.18rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        letter-spacing: -0.01em;
    }
    .sidebar-brand-sub {
        color: rgba(255, 255, 255, 0.88) !important;
        font-size: 0.76rem;
        line-height: 1.4;
        margin: 0;
    }
    .sidebar-section-label {
        color: #94A3B8 !important;
        font-size: 0.71rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin: 0 0 0.5rem 0.25rem;
    }

    /* Menu Navigasi Sidebar: Aktif = Pink #E93A7D + Garis Kiri 3px + BG #FDF2F8 */
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.3rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        background-color: transparent !important;
        border-left: 3px solid transparent !important;
        border-radius: 0 8px 8px 0 !important;
        padding: 0.65rem 0.9rem !important;
        margin: 0 !important;
        cursor: pointer !important;
        width: 100% !important;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
        color: #64748B !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #FDF2F8 !important;
        border-left: 3px solid #E93A7D !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #E93A7D !important;
        font-weight: 700 !important;
    }

    /* Kartu Status Model di Sidebar Bawah */
    .sidebar-footer {
        margin-top: 1.5rem;
        padding-top: 1.15rem;
        border-top: 1px solid #EAECEF;
    }
    .sidebar-info-card {
        background-color: #F8FAFC;
        border: 1px solid #EAECEF;
        border-radius: 10px;
        padding: 0.68rem 0.85rem;
        margin-bottom: 0.55rem;
    }
    .sidebar-info-head {
        color: #1E293B !important;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 0 0.18rem 0;
        display: flex;
        align-items: center;
        gap: 0.42rem;
    }
    .dot-online {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #22C55E;
    }
    .dot-offline {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #F59E0B;
    }
    .sidebar-info-sub {
        color: #64748B !important;
        font-size: 0.73rem;
        line-height: 1.35;
        margin: 0;
    }

    /* Header Halaman Dashboard */
    .dashboard-header {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        border: 1px solid #EAECEF;
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
    }
    .header-breadcrumb {
        color: #E93A7D;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin: 0;
    }
    .header-title {
        color: #1E293B !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.015em;
    }
    .header-desc {
        color: #64748B !important;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: 0;
    }
    .section-heading {
        color: #1E293B !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.05rem;
        font-weight: 600;
        margin: 1.25rem 0 0.75rem 0;
    }

    /* Kartu Konten Putih Bersih (White Admin Card) */
    .white-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.3rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        border: 1px solid #EAECEF;
    }
    .white-card-kicker {
        color: #64748B;
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0 0 0.25rem 0;
    }
    .white-card-title {
        color: #1E293B;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.02rem;
        font-weight: 600;
        margin: 0 0 0.35rem 0;
    }
    .white-card-text {
        color: #64748B;
        font-size: 0.84rem;
        line-height: 1.5;
        margin: 0;
    }

    /* 4 Warna Kartu Metrik Utama (KPI Cards, Teks Putih) */
    .kpi-card {
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    .kpi-pink {
        background: linear-gradient(135deg, #F04386 0%, #C72C7E 100%);
    }
    .kpi-purple {
        background: linear-gradient(135deg, #7353BA 0%, #5B43B8 100%);
    }
    .kpi-blue {
        background: linear-gradient(135deg, #29B6F6 0%, #4285F4 100%);
    }
    .kpi-orange {
        background: linear-gradient(135deg, #FFB74D 0%, #FF7043 100%);
    }
    .kpi-label {
        color: rgba(255, 255, 255, 0.88) !important;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0 0 0.3rem 0;
    }
    .kpi-value {
        color: #FFFFFF !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        line-height: 1.15;
    }
    .kpi-meta {
        color: rgba(255, 255, 255, 0.92) !important;
        font-size: 0.79rem;
        line-height: 1.4;
        margin: 0;
    }

    /* Badge Pill Status Sentimen (Hijau #22C55E, Biru #38BDF8, Pink #EC4899) */
    .status-pill {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #FFFFFF !important;
        letter-spacing: 0.01em;
    }
    .pill-positif {
        background-color: #22C55E;
    }
    .pill-netral {
        background-color: #38BDF8;
    }
    .pill-negatif {
        background-color: #EC4899;
    }

    /* Hasil Prediksi Berdampingan & Bar Probabilitas */
    .pred-header-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 0.45rem 0 1rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .conf-number {
        color: #1E293B;
        font-family: 'Poppins', sans-serif !important;
        font-size: 1.35rem;
        font-weight: 700;
    }
    .conf-caption {
        color: #64748B;
        font-size: 0.74rem;
        font-weight: 500;
    }
    .prob-row {
        margin-bottom: 0.6rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.79rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.22rem;
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background-color: #F1F5F9;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .preproc-code {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        color: #1E293B;
        word-break: break-word;
    }

    /* Tombol Utama Pink (#E93A7D, Hover #D81B60) & Tombol Sekunder */
    div.stButton > button[kind="primary"], div.stDownloadButton > button {
        background-color: #E93A7D !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.35rem !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        box-shadow: 0 2px 6px rgba(233, 58, 125, 0.25) !important;
    }
    div.stButton > button[kind="primary"] *, div.stDownloadButton > button * {
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button:hover {
        background-color: #D81B60 !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #F8FAFC !important;
        color: #1E293B !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        padding: 0.45rem 0.85rem !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="secondary"] * {
        color: #1E293B !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #FDF2F8 !important;
        border-color: #E93A7D !important;
    }
    div.stButton > button[kind="secondary"]:hover * {
        color: #E93A7D !important;
    }

    /* Input Area, Selectbox Dropdown, Expander, & Form Kontrol */
    :root {
        --primary-color: #E93A7D !important;
        --background-color: #F5F6FA !important;
        --secondary-background-color: #FFFFFF !important;
        --text-color: #1E293B !important;
    }
    .stTextArea textarea, .stTextInput input, [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        color: #1E293B !important;
        font-size: 0.9rem !important;
    }
    [data-baseweb="select"] * {
        color: #1E293B !important;
    }
    [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], li[role="option"] {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
    }
    li[role="option"]:hover, li[role="option"][aria-selected="true"] {
        background-color: #FDF2F8 !important;
        color: #E93A7D !important;
    }
    [data-testid="stExpander"] details {
        background-color: #FFFFFF !important;
        border: 1px solid #EAECEF !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #E93A7D !important;
        box-shadow: 0 0 0 2px rgba(233, 58, 125, 0.12) !important;
    }
    .stTextArea label, .stTextInput label, .stSelectbox label, .stFileUploader label {
        color: #1E293B !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }

    /* File Uploader Dropzone (Compact, High Contrast, Pink Browse Button) */
    [data-testid="stFileUploader"] {
        max-width: 480px !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1.5px dashed #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #E93A7D !important;
        background-color: #FDF2F8 !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzone"] p {
        color: #475569 !important;
    }
    [data-testid="stFileUploaderDropzone"] svg {
        fill: #64748B !important;
        color: #64748B !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #E93A7D !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.42rem 0.95rem !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        box-shadow: none !important;
    }
    [data-testid="stFileUploaderDropzone"] button * {
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #D81B60 !important;
        color: #FFFFFF !important;
    }

    /* Tabel Data Bergaya Order Status Table (Header Gelap #262D40) */
    .admin-table-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        border: 1px solid #EAECEF;
        margin-bottom: 1.15rem;
    }
    .admin-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
    }
    .admin-table th {
        background-color: #262D40;
        color: #FFFFFF;
        text-align: left;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.85rem 1rem;
    }
    .admin-table td {
        background-color: #FFFFFF;
        color: #1E293B;
        padding: 0.85rem 1rem;
        border-bottom: 1px solid #F1F5F9;
        vertical-align: top;
        line-height: 1.48;
    }
    .admin-table tr:last-child td {
        border-bottom: none;
    }
    .admin-table tr:hover td {
        background-color: #F8FAFC;
    }
    .admin-row-best td {
        background-color: #FDF2F8;
        font-weight: 600;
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


def render_pill_badge(label: str) -> str:
    cls_map = {
        "Positif": "pill-positif",
        "Netral": "pill-netral",
        "Negatif": "pill-negatif",
    }
    pill_cls = cls_map.get(label, "pill-netral")
    return f'<span class="status-pill {pill_cls}">{label}</span>'


def render_kartu_prediksi(judul_model: str, subjudul_model: str, hasil: dict) -> str:
    label = hasil["label"]
    conf = hasil["confidence"] * 100
    probs = hasil["probs"]
    badge_html = render_pill_badge(label)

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
        f'<div class="white-card">'
        f'<p class="white-card-kicker">{subjudul_model}</p>'
        f'<p class="white-card-title">{judul_model}</p>'
        f'<div class="pred-header-row">'
        f"<div>{badge_html}</div>"
        f'<div style="text-align:right;">'
        f'<span class="conf-caption">CONFIDENCE</span><br>'
        f'<span class="conf-number">{conf:.2f}%</span>'
        f"</div>"
        f"</div>"
        f"{bars_html}"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Inisialisasi Model & Navigasi Sidebar Putih Bersih
# ---------------------------------------------------------------------------
klasik_bundle = load_klasik_model()
ib_bundle = load_indobert_model()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-banner">
            <span class="sidebar-brand-tag">UAS TEXT MINING</span>
            <p class="sidebar-brand-title">MBG Sentiment</p>
            <p class="sidebar-brand-sub">Analytics Dashboard: ML Klasik vs Transformer IndoBERT</p>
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

    ib_dot_cls = "dot-online" if ib_bundle.get("ready") else "dot-offline"
    ib_status_txt = ib_bundle.get("sumber") if ib_bundle.get("ready") else "Belum Terhubung"

    st.markdown(
        f"""
        <div class="sidebar-footer">
            <p class="sidebar-section-label">Status Model Aktif</p>
            <div class="sidebar-info-card">
                <p class="sidebar-info-head"><span class="dot-online"></span>Logistic Regression V3</p>
                <p class="sidebar-info-sub">TF-IDF (1,2)-gram &middot; Balanced &middot; 10.052 fitur</p>
            </div>
            <div class="sidebar-info-card">
                <p class="sidebar-info-head"><span class="{ib_dot_cls}"></span>IndoBERT Base P1 (E4b)</p>
                <p class="sidebar-info-sub">Focal Loss (gamma=2,0) &middot; {ib_status_txt}</p>
            </div>
            <div class="sidebar-info-card">
                <p class="sidebar-info-head">Dataset Terstratifikasi</p>
                <p class="sidebar-info-sub">1.300 komentar (1.040 latih / 260 uji, seed=42)</p>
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
        <div class="dashboard-header">
            <p class="header-breadcrumb">INFERENSI MODEL REAL-TIME</p>
            <h1 class="header-title">Prediksi Sentimen Komentar</h1>
            <p class="header-desc">
                Uji klasifikasi sentimen komentar YouTube secara simultan menggunakan model Machine Learning Klasik
                terbaik (Logistic Regression V3) dan Transformer (IndoBERT Seed 42).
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
            <div class="white-card" style="margin-bottom:0.65rem;">
                <p class="white-card-kicker">SAMPEL UJI CEPAT</p>
                <p class="white-card-title">Contoh Komentar YouTube</p>
                <p class="white-card-text">
                    Pilih salah satu kategori sampel komentar di bawah ini untuk mengisi kotak input secara otomatis.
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
            "Masukkan Teks Komentar YouTube",
            key="input_komentar",
            height=145,
            placeholder="Ketik atau tempel komentar mengenai Program Makan Bergizi Gratis (MBG)...",
        )
        jalankan_pred = st.button("Analisis Sentimen", type="primary")

    if jalankan_pred:
        if not teks_input or not teks_input.strip():
            st.warning("Kolom komentar masih kosong. Silakan masukkan teks komentar terlebih dahulu.")
        else:
            hasil_lr = prediksi_klasik([teks_input], klasik_bundle)[0]
            hasil_ib = prediksi_indobert([teks_input], ib_bundle)[0] if ib_bundle.get("ready") else None

            st.markdown('<p class="section-heading">Hasil Klasifikasi Berdampingan</p>', unsafe_allow_html=True)
            out_kiri, out_kanan = st.columns(2, gap="large")

            with out_kiri:
                st.markdown(
                    render_kartu_prediksi(
                        "Logistic Regression (V3 Balanced)",
                        "Machine Learning Klasik Terbaik CV",
                        hasil_lr,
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
                        <div class="white-card">
                            <p class="white-card-kicker">Transformer IndoBERT</p>
                            <p class="white-card-title">Model Belum Tersedia</p>
                            <p class="white-card-text">{ib_bundle.get("error", "")}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown('<p class="section-heading">Prediksi Batch melalui Upload CSV</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="white-card" style="margin-bottom:0.75rem;">
            <p class="white-card-kicker">PEMROSESAN MASSAL</p>
            <p class="white-card-title">Unggah File CSV Komentar</p>
            <p class="white-card-text">
                Unggah file <code>.csv</code> yang memiliki kolom <code>teks</code> untuk menjalankan prediksi sentimen
                secara massal pada Logistic Regression V3 dan IndoBERT Seed 42.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, _ = st.columns([1.2, 1])
    with col_up:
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

                rows_batch_html = ""
                for _, rb in df_hasil.head(50).iterrows():
                    pill_lr = render_pill_badge(str(rb["pred_LR_V3"]))
                    pill_ib = render_pill_badge(str(rb["pred_IndoBERT"])) if "pred_IndoBERT" in df_hasil.columns else "-"
                    conf_ib_txt = f"{rb['conf_IndoBERT']:.4f}" if "conf_IndoBERT" in df_hasil.columns else "-"
                    rows_batch_html += (
                        f"<tr>"
                        f"<td>{rb[kol_teks]}</td>"
                        f"<td>{pill_lr}</td>"
                        f"<td>{rb['conf_LR_V3']:.4f}</td>"
                        f"<td>{pill_ib}</td>"
                        f"<td>{conf_ib_txt}</td>"
                        f"</tr>"
                    )
                st.markdown(
                    f"""
                    <div class="admin-table-card" style="max-height:420px; overflow-y:auto;">
                        <table class="admin-table">
                            <thead>
                                <tr>
                                    <th>Teks Komentar (Maks 50 Baris Pertama)</th>
                                    <th>Prediksi LR V3</th>
                                    <th>Conf LR V3</th>
                                    <th>Prediksi IndoBERT</th>
                                    <th>Conf IndoBERT</th>
                                </tr>
                            </thead>
                            <tbody>{rows_batch_html}</tbody>
                        </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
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
        <div class="dashboard-header">
            <p class="header-breadcrumb">KOMPARASI PERFORMA UJI (N = 260)</p>
            <h1 class="header-title">Evaluasi dan Perbandingan Model</h1>
            <p class="header-desc">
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
            <div class="kpi-card kpi-pink">
                <p class="kpi-label">IndoBERT (Seed 42)</p>
                <p class="kpi-value">0,7237</p>
                <p class="kpi-meta">Macro F1 &middot; Accuracy 77,69%<br>Rerata 3 Seed: 0,7382 &plusmn; 0,0128</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="kpi-card kpi-purple">
                <p class="kpi-label">SVM LinearSVC (V3)</p>
                <p class="kpi-value">0,6975</p>
                <p class="kpi-meta">Macro F1 &middot; Accuracy 76,54%<br>Balanced Weight (C=1)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="kpi-card kpi-blue">
                <p class="kpi-label">Logistic Regression (V3)</p>
                <p class="kpi-value">0,6962</p>
                <p class="kpi-meta">Macro F1 &middot; Accuracy 75,77%<br>Terbaik CV Latih (0,6573)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            """
            <div class="kpi-card kpi-orange">
                <p class="kpi-label">Naive Bayes (V3)</p>
                <p class="kpi-value">0,6780</p>
                <p class="kpi-meta">Macro F1 &middot; Accuracy 75,77%<br>Prior Seragam (alpha=0,1)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-heading">Visualisasi Metrik Utama dan Confusion Matrix</p>', unsafe_allow_html=True)
    img_comp = load_image_cached("notebook/fig/perbandingan_model_akhir.png")
    if img_comp is not None:
        st.image(
            img_comp,
            caption="Perbandingan Metrik Utama (Macro) dan F1-Score per Kelas Sentimen pada 260 Data Uji",
            width="stretch",
        )

    img_cm = load_image_cached("notebook/fig/cm_klasik_vs_indobert.png")
    if img_cm is not None:
        st.image(
            img_cm,
            caption="Perbandingan Confusion Matrix Data Uji (n = 260): Logistic Regression V3 vs IndoBERT Seed 42",
            width="stretch",
        )

    st.markdown('<p class="section-heading">Tabel Perbandingan Metrik Lengkap (data/tabel_perbandingan_akhir.csv)</p>', unsafe_allow_html=True)
    df_comp = load_csv_data("data/tabel_perbandingan_akhir.csv")
    if not df_comp.empty:
        rows_html = ""
        for _, r in df_comp.iterrows():
            is_best = "IndoBERT" in str(r["Model"])
            tr_cls = ' class="admin-row-best"' if is_best else ""
            status_badge = (
                '<span class="status-pill pill-positif">Terbaik</span>'
                if is_best
                else '<span class="status-pill pill-netral">Baseline V3</span>'
            )
            rows_html += (
                f"<tr{tr_cls}>"
                f"<td><strong>{r['Model']}</strong></td>"
                f"<td>{status_badge}</td>"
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
            <div class="admin-table-card">
                <table class="admin-table">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Status</th>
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

    st.markdown(
        '<p class="section-heading">Uji Signifikansi Paired Bootstrap (5.000 Resampel Berpasangan, Seed = 42)</p>',
        unsafe_allow_html=True,
    )
    b_left, b_right = st.columns([3, 2], gap="large")
    with b_left:
        st.markdown(
            """
            <div class="admin-table-card">
                <table class="admin-table">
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
                            <td><strong>IndoBERT (Seed 42) - Logistic Regression (V3)</strong></td>
                            <td>0,7237</td>
                            <td>0,6962</td>
                            <td>+0,0275</td>
                            <td>[-0,0390, +0,0927]</td>
                            <td>0,4148</td>
                        </tr>
                        <tr>
                            <td><strong>IndoBERT (Seed 42) - SVM LinearSVC (V3)</strong></td>
                            <td>0,7237</td>
                            <td>0,6975</td>
                            <td>+0,0263</td>
                            <td>[-0,0485, +0,1034]</td>
                            <td>0,4840</td>
                        </tr>
                        <tr>
                            <td><strong>IndoBERT (Rerata 3 Seed) - Logistic Regression (V3)</strong></td>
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
            <div class="white-card">
                <p class="white-card-kicker">KOMPARASI KESALAHAN (N = 260)</p>
                <p class="white-card-title">Irisan Prediksi LR V3 vs IndoBERT</p>
                <p class="white-card-text">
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

    st.markdown('<p class="section-heading">Ringkasan Jawaban Analisis Hasil UAS</p>', unsafe_allow_html=True)
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown(
            """
            <div class="white-card">
                <p class="white-card-kicker">1. MODEL TERBAIK</p>
                <p class="white-card-title">IndoBERT E4b (Focal Loss, P1)</p>
                <p class="white-card-text">
                    IndoBERT memberikan performa terbaik pada data uji (Seed 42: Accuracy 0,7769, Macro F1 0,7237;
                    rerata 3 seed: Accuracy 0,7910, Macro F1 0,7382 &plusmn; 0,0128), mengungguli SVM V3 (0,6975) dan
                    Logistic Regression V3 (0,6962) terutama pada deteksi kelas minoritas Positif (F1 0,6129).
                </p>
            </div>
            <div class="white-card">
                <p class="white-card-kicker">3. KALIMAT YANG SERING SALAH DIPREDIKSI</p>
                <p class="white-card-title">Sarkasme, Mixed Sentiment, dan Kritik Implisit</p>
                <p class="white-card-text">
                    Kesalahan terkonsentrasi pada sindiran memakai kata pujian, komentar dengan dua klausa berlawanan
                    (memuji niat tetapi menolak tata kelola), kritik berbentuk cerita/humor tanpa kata keluhan eksplisit,
                    serta kalimat singkat yang sentimennya dibawa oleh emoji.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="white-card">
                <p class="white-card-kicker">2. APAKAH TRANSFORMER SELALU LEBIH BAIK?</p>
                <p class="white-card-title">Tidak Secara Mutlak pada Setiap Kondisi</p>
                <p class="white-card-text">
                    Selang kepercayaan 95% paired bootstrap [-0,0390, +0,0927] masih memuat nol akibat class imbalance
                    5,68:1 (hanya 28 sampel uji Positif). Selain itu, terdapat 24 kasus di mana LR V3 benar saat
                    IndoBERT salah, dengan kebutuhan komputasi klasik yang jauh lebih ringan.
                </p>
            </div>
            <div class="white-card">
                <p class="white-card-kicker">4. FAKTOR PENYEBAB KESALAHAN</p>
                <p class="white-card-title">Bias Kata Kunci, Penghapusan Emoji P1, dan Typo</p>
                <p class="white-card-text">
                    Kata bermuatan masalah (dikorupsi, sabotase, miskin) menarik prediksi ke Negatif meskipun konteks
                    mendukung atau netral. Penghapusan emoji di luar vocab pada P1 serta ejaan tidak baku yang memecah
                    subword turut menurunkan akurasi.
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
        <div class="dashboard-header">
            <p class="header-breadcrumb">PROFIL DATASET KOMENTAR YOUTUBE</p>
            <h1 class="header-title">Eksplorasi Data (EDA)</h1>
            <p class="header-desc">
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
            <div class="kpi-card kpi-pink">
                <p class="kpi-label">Total Komentar</p>
                <p class="kpi-value">1.300</p>
                <p class="kpi-meta">Komentar YouTube bersih<br>0 nilai kosong &middot; 0 duplikat</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            """
            <div class="kpi-card kpi-purple">
                <p class="kpi-label">3 Kelas Sentimen</p>
                <p class="kpi-value">60% / 29% / 11%</p>
                <p class="kpi-meta">Netral 784 &middot; Negatif 378 &middot; Positif 138</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e3:
        st.markdown(
            """
            <div class="kpi-card kpi-blue">
                <p class="kpi-label">Rasio Imbalance</p>
                <p class="kpi-value">5,68 : 1</p>
                <p class="kpi-meta">Netral terhadap Positif<br>Menuntut evaluasi Macro F1</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e4:
        st.markdown(
            """
            <div class="kpi-card kpi-orange">
                <p class="kpi-label">Rentang Waktu</p>
                <p class="kpi-value">2024 – 2026</p>
                <p class="kpi-meta">Maret 2024 s.d. November 2026<br>33 bulan kalender kontinu</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-heading">Galeri Visualisasi Exploratory Data Analysis</p>', unsafe_allow_html=True)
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

    st.markdown('<p class="section-heading">Penjelajah Sampel Dataset (data/data_label.csv)</p>', unsafe_allow_html=True)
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

        st.caption(
            f"Menampilkan {min(len(df_view), 100)} dari {len(df_view)} komentar hasil filter "
            f"(total dataset: {len(df_label)} komentar, beserta emoji asli)."
        )
        rows_eda_html = ""
        for _, rl in df_view.head(100).iterrows():
            pill_lbl = render_pill_badge(str(rl["label"]))
            rows_eda_html += (
                f"<tr>"
                f"<td><strong>#{int(rl['id'])}</strong></td>"
                f"<td style='white-space:nowrap;'>{rl['tanggal']}</td>"
                f"<td>{pill_lbl}</td>"
                f"<td>{rl['teks']}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="admin-table-card" style="max-height:440px; overflow-y:auto;">
                <table class="admin-table">
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Tanggal</th>
                            <th>Label Sentimen</th>
                            <th>Teks Komentar YouTube</th>
                        </tr>
                    </thead>
                    <tbody>{rows_eda_html}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# HALAMAN 4: ERROR ANALYSIS
# ===========================================================================
elif halaman == "Error Analysis":
    st.markdown(
        """
        <div class="dashboard-header">
            <p class="header-breadcrumb">DIAGNOSTIK SALAH KLASIFIKASI</p>
            <h1 class="header-title">Error Analysis Kualitatif</h1>
            <p class="header-desc">
                Bedah mendalam terhadap 12 sampel salah prediksi IndoBERT (Seed 42) yang mewakili seluruh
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
            <div class="white-card">
                <p class="white-card-kicker">POLA KESALAHAN 1</p>
                <p class="white-card-title">Sarkasme Implisit</p>
                <p class="white-card-text">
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
            <div class="white-card">
                <p class="white-card-kicker">POLA KESALAHAN 2</p>
                <p class="white-card-title">Mixed Sentiment</p>
                <p class="white-card-text">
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
            <div class="white-card">
                <p class="white-card-kicker">POLA KESALAHAN 3</p>
                <p class="white-card-title">Hilangnya Emoji di P1</p>
                <p class="white-card-text">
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
            <div class="white-card">
                <p class="white-card-kicker">POLA KESALAHAN 4</p>
                <p class="white-card-title">Bias Kata Kunci</p>
                <p class="white-card-text">
                    Kemunculan leksikon negatif/konflik (sabotase, miskin, turunkan harga) menggeser prediksi ke Negatif
                    pada komentar pembelaan atau netral (ID 528, ID 29, ID 54).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-heading">Tabel 12 Kasus Salah Prediksi Representatif</p>', unsafe_allow_html=True)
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
            pill_akt = render_pill_badge(str(r["Label Sebenarnya"]))
            pill_prd = render_pill_badge(str(r["Prediksi"]))
            rows_err_html += (
                f"<tr>"
                f"<td><strong>#{int(r['ID'])}</strong></td>"
                f"<td>{pill_akt}</td>"
                f"<td>{pill_prd}</td>"
                f"<td>{r['Teks']}</td>"
                f"<td>{r['Analisis']}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="admin-table-card">
                <table class="admin-table">
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Label Sebenarnya</th>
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
