"""Aplikasi Web Interaktif Streamlit — UAS Text Mining:
Perbandingan Performa Machine Learning Klasik dan Transformer untuk Klasifikasi
Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG).
"""
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Path & Impor Modul Preprocessing (TANPA mengubah file di data/ maupun model/)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "model"
INDOBERT_DIR = MODEL_DIR / "indobert"
FIG_DIR = ROOT_DIR / "notebook" / "fig"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))
if str(INDOBERT_DIR) not in sys.path:
    sys.path.insert(0, str(INDOBERT_DIR))

from model.preprocess_klasik import VARIAN, bersihkan, muat_cache  # noqa: E402
from model.indobert.preprocess_indobert import bersihkan_p1  # noqa: E402

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Gaya CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sentimen MBG — ML Klasik vs IndoBERT",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABELS = ["Negatif", "Netral", "Positif"]
LABEL_COLORS = {
    "Positif": {"bg": "#dcfce7", "border": "#16a34a", "text": "#166534", "bar": "#2a9d8f", "icon": "🟢"},
    "Netral": {"bg": "#f1f5f9", "border": "#64748b", "text": "#334155", "bar": "#8d99ae", "icon": "⚪"},
    "Negatif": {"bg": "#fee2e2", "border": "#dc2626", "text": "#991b1b", "bar": "#e76f51", "icon": "🔴"},
}

CONTOH_KOMENTAR = {
    "Positif": "Menu nya MBG enak banget, saking enak nya saya kalo boleh minta nambah dong, emang top deh program nya pak prabowo. Maju terossss 😊",
    "Negatif": "Secara nalar aja bansos aja di korupsi sama pejabat apalagi makan gratis ini, di sekolah banyak yang takut keracunan",
    "Netral": "Kalau di sekolah anak ku area Balikpapan belum dapat MBG, kira-kira kapan ya jadwal pembagiannya?",
    "Sarkasme": "Kalo iklan pasti sangat bagus, tulisan menu ayam semur pas dibuka ternyata cuma telur ayam kwkwkw",
}

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f766e 100%);
        color: #ffffff;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }
    .hero-card h2 {
        color: #ffffff !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.45rem;
        font-weight: 700;
    }
    .hero-card p {
        color: #e2e8f0;
        margin: 0;
        font-size: 0.94rem;
    }
    .model-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .badge-sentimen {
        display: inline-block;
        padding: 0.45rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.02rem;
        margin: 0.35rem 0 0.65rem 0;
    }
    .preproc-box {
        background: #f8fafc;
        border-left: 4px solid #2a9d8f;
        padding: 0.6rem 0.85rem;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.86rem;
        color: #1e293b;
        word-break: break-word;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pemuatan Model & Data dengan Cache (@st.cache_resource & @st.cache_data)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model ML Klasik Terbaik (Logistic Regression V3)...")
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


@st.cache_resource(show_spinner="Memuat model Transformer IndoBERT (E4b - Focal Loss, P1)...")
def load_indobert_model():
    """Muat IndoBERT dari model/indobert lokal jika model.safetensors tersedia;
    jika tidak tersedia (mis. di Streamlit Cloud), muat dari Hugging Face Hub via HF_MODEL_ID.
    """
    local_safetensors = INDOBERT_DIR / "model.safetensors"
    hf_model_id = _ambil_hf_model_id()

    if local_safetensors.exists():
        sumber = str(INDOBERT_DIR)
        mode_sumber = "Lokal (model/indobert/model.safetensors)"
    elif hf_model_id:
        sumber = hf_model_id
        mode_sumber = f"Hugging Face Hub ({hf_model_id})"
    else:
        return {
            "ready": False,
            "sumber": None,
            "error": (
                "File lokal `model/indobert/model.safetensors` tidak ditemukan dan `HF_MODEL_ID` belum diset. "
                "Untuk deployment di Streamlit Community Cloud, tambahkan `HF_MODEL_ID = \"username/nama-repo-indobert\"` "
                "pada **App Settings → Secrets** atau set environment variable `HF_MODEL_ID`."
            ),
        }

    try:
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
            "error": f"Gagal memuat model IndoBERT dari `{sumber}`: {exc}",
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


def buat_chart_probabilitas(prob_map: dict, judul: str):
    """Buat horizontal bar chart kecil untuk probabilitas 3 kelas sentimen."""
    fig, ax = plt.subplots(figsize=(4.6, 1.85), dpi=110)
    urutan = ["Positif", "Netral", "Negatif"]
    nilai = [prob_map.get(k, 0.0) * 100 for k in urutan]
    warna = [LABEL_COLORS[k]["bar"] for k in urutan]

    bars = ax.barh(urutan, nilai, color=warna, height=0.55, edgecolor="white")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilitas (%)", fontsize=8)
    ax.set_title(judul, fontsize=8.8, fontweight="bold", pad=5)
    ax.tick_params(axis="both", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    for bar, v in zip(bars, nilai):
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color="#1e293b",
        )
    plt.tight_layout()
    return fig


def render_badge_sentimen(label: str, confidence: float) -> str:
    cfg = LABEL_COLORS.get(label, LABEL_COLORS["Netral"])
    return (
        f'<div class="badge-sentimen" style="background:{cfg["bg"]}; '
        f'border:1.5px solid {cfg["border"]}; color:{cfg["text"]};">'
        f'{cfg["icon"]} {label} &nbsp;|&nbsp; Confidence: {confidence * 100:.2f}%'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Sidebar Informasi Proyek & Status Model
# ---------------------------------------------------------------------------
klasik_bundle = load_klasik_model()
ib_bundle = load_indobert_model()

with st.sidebar:
    st.markdown("### 🍱 Sentimen Kebijakan MBG")
    st.caption(
        "Proyek Akhir (UAS) Text Mining — Klasifikasi Sentimen Komentar YouTube terhadap "
        "**Program Makan Bergizi Gratis (MBG)**."
    )
    st.divider()

    st.markdown("#### ⚙️ Status Model Aktif")
    st.success(
        "**ML Klasik Terbaik (CV):**\n"
        "- Logistic Regression (`balanced`, `C=10`)\n"
        "- Varian: `V3_norm_negasi_stem`\n"
        "- Fitur TF-IDF: `10.052` `(1,2)-gram`"
    )

    if ib_bundle.get("ready"):
        st.success(
            "**Transformer Terbaik:**\n"
            "- `indobenchmark/indobert-base-p1`\n"
            "- Konfigurasi: `E4b` (*Focal Loss* $\\gamma=2,0$)\n"
            "- Preprocessing: `P1` (`max_length=128`)\n"
            f"- Sumber: `{ib_bundle['sumber']}`"
        )
    else:
        st.warning("**IndoBERT Belum Aktif**\n\n" + str(ib_bundle.get("error", "")))

    st.divider()
    st.markdown("#### 📊 Ringkasan Dataset")
    st.markdown(
        "- **Sumber**: YouTube Data API v3\n"
        "- **Total Data**: `1.300` komentar\n"
        "- **Split**: `1.040` Latih / `260` Uji (*Stratified*, `seed=42`)\n"
        "- **Distribusi**: Netral `60,31%`, Negatif `29,08%`, Positif `10,62%` (Rasio `5,68 : 1`)"
    )

# ---------------------------------------------------------------------------
# Header Utama
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h2>🍱 Analisis Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG)</h2>
        <p>Perbandingan Performa Machine Learning Klasik (TF-IDF + Naive Bayes, Logistic Regression, SVM)
        dan Transformer (IndoBERT) pada Komentar YouTube</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 4 Tab Utama Aplikasi
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 1. Prediksi Sentimen (Interaktif)",
        "📈 2. Perbandingan Model & Evaluasi",
        "📊 3. Eksplorasi Data (EDA)",
        "🧪 4. Error Analysis",
    ]
)

# ===========================================================================
# TAB 1: PREDIKSI SENTIMEN INTERAKTIF (SINGLE & BATCH CSV)
# ===========================================================================
with tab1:
    st.subheader("🔍 Uji Prediksi Sentimen Secara Langsung (ML Klasik V3 vs IndoBERT)")
    st.write(
        "Masukkan komentar terkait **Program Makan Bergizi Gratis (MBG)** atau klik salah satu tombol "
        "contoh cepat di bawah ini untuk membandingkan hasil prediksi kedua pendekatan secara berdampingan."
    )

    if "input_komentar" not in st.session_state:
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Positif"]

    st.markdown("**Pilih Contoh Komentar Cepat:**")
    c_btn1, c_btn2, c_btn3, c_btn4 = st.columns(4)
    if c_btn1.button("🟢 Contoh Positif", use_container_width=True):
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Positif"]
    if c_btn2.button("🔴 Contoh Negatif", use_container_width=True):
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Negatif"]
    if c_btn3.button("⚪ Contoh Netral", use_container_width=True):
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Netral"]
    if c_btn4.button("🎭 Contoh Sarkasme", use_container_width=True):
        st.session_state["input_komentar"] = CONTOH_KOMENTAR["Sarkasme"]

    teks_input = st.text_area(
        "Teks Komentar YouTube:",
        key="input_komentar",
        height=110,
        placeholder="Ketik atau tempel komentar tentang program Makan Bergizi Gratis (MBG)...",
    )

    jalankan_pred = st.button("🚀 Analisis Sentimen", type="primary", use_container_width=True)

    if jalankan_pred:
        if not teks_input or not teks_input.strip():
            st.warning("Silakan masukkan teks komentar terlebih dahulu sebelum menjalankan analisis.")
        else:
            hasil_lr = prediksi_klasik([teks_input], klasik_bundle)[0]
            hasil_ib = prediksi_indobert([teks_input], ib_bundle)[0] if ib_bundle.get("ready") else None

            col_kiri, col_kanan = st.columns(2, gap="large")

            # --- Kolom Kiri: ML Klasik Terbaik (Logistic Regression V3) ---
            with col_kiri:
                st.markdown('<div class="model-box">', unsafe_allow_html=True)
                st.markdown("#### 🧠 ML Klasik Terbaik — Logistic Regression (V3)")
                st.caption("TF-IDF `(1,2)-gram` + `class_weight='balanced'` | Varian `V3_norm_negasi_stem`")
                st.markdown(
                    render_badge_sentimen(hasil_lr["label"], hasil_lr["confidence"]),
                    unsafe_allow_html=True,
                )

                fig_lr = buat_chart_probabilitas(hasil_lr["probs"], "Distribusi Probabilitas Kelas (LR V3)")
                st.pyplot(fig_lr, use_container_width=True)
                plt.close(fig_lr)

                st.markdown("**Pratinjau Teks Hasil Preprocessing `V3_norm_negasi_stem`:**")
                teks_v3_tampil = hasil_lr["teks_bersih"] if hasil_lr["teks_bersih"] else "(kosong setelah stopword removal)"
                st.markdown(f'<div class="preproc-box">{teks_v3_tampil}</div>', unsafe_allow_html=True)
                st.caption(
                    "Tahapan V3: *case folding*, hapus URL/mention/hashtag/emoji/angka/tanda baca, "
                    "normalisasi *slang* & huruf berulang, *stopword removal* dengan **proteksi kata negasi**, "
                    "dan *stemming* Sastrawi."
                )
                st.markdown("</div>", unsafe_allow_html=True)

            # --- Kolom Kanan: Transformer (IndoBERT E4b) ---
            with col_kanan:
                st.markdown('<div class="model-box">', unsafe_allow_html=True)
                st.markdown("#### 🤖 Transformer — IndoBERT (Seed 42, E4b)")
                st.caption("`indobenchmark/indobert-base-p1` | *Focal Loss* ($\\gamma=2,0$) | Preprocessing `P1`")

                if hasil_ib is not None:
                    st.markdown(
                        render_badge_sentimen(hasil_ib["label"], hasil_ib["confidence"]),
                        unsafe_allow_html=True,
                    )

                    fig_ib = buat_chart_probabilitas(hasil_ib["probs"], "Distribusi Probabilitas Kelas (IndoBERT)")
                    st.pyplot(fig_ib, use_container_width=True)
                    plt.close(fig_ib)

                    st.markdown("**Pratinjau Teks Hasil Preprocessing Minimal `P1`:**")
                    teks_p1_tampil = hasil_ib["teks_bersih"] if hasil_ib["teks_bersih"] else "(kosong)"
                    st.markdown(f'<div class="preproc-box">{teks_p1_tampil}</div>', unsafe_allow_html=True)
                    st.caption(
                        "Tahapan P1: hanya menghapus URL, `@mention`, karakter *zero-width*, serta emoji yang tidak ada "
                        "di kosakata *tokenizer* (tanpa *stopword removal* & tanpa *stemming* agar struktur klausa utuh)."
                    )
                else:
                    st.info(str(ib_bundle.get("error", "Model IndoBERT belum tersedia.")))
                st.markdown("</div>", unsafe_allow_html=True)

            if hasil_ib is not None:
                if hasil_lr["label"] == hasil_ib["label"]:
                    st.success(
                        f"✅ **Kedua model sepakat** memprediksi sentimen **{hasil_ib['label']}** "
                        f"(LR V3: `{hasil_lr['confidence']*100:.1f}%` | IndoBERT: `{hasil_ib['confidence']*100:.1f}%`)."
                    )
                else:
                    st.warning(
                        f"⚖️ **Perbedaan Prediksi:** Logistic Regression V3 memprediksi **{hasil_lr['label']}** "
                        f"(`{hasil_lr['confidence']*100:.1f}%`), sedangkan IndoBERT memprediksi **{hasil_ib['label']}** "
                        f"(`{hasil_ib['confidence']*100:.1f}%`). Perhatikan perbedaan teks hasil preprocessing `V3` vs `P1` di atas."
                    )

    st.divider()

    # --- Fitur Prediksi Batch File CSV ---
    st.subheader("📂 Prediksi Batch via Upload File CSV")
    st.write(
        "Unggah file `.csv` yang memiliki kolom **`teks`** untuk menjalankan prediksi massal menggunakan "
        "**Logistic Regression (V3)** dan **IndoBERT (Seed 42)** sekaligus."
    )

    uploaded_csv = st.file_uploader("Pilih file CSV (wajib memuat kolom `teks`):", type=["csv"])
    if uploaded_csv is not None:
        try:
            df_upload = pd.read_csv(uploaded_csv, encoding="utf-8-sig")
        except Exception:
            uploaded_csv.seek(0)
            df_upload = pd.read_csv(uploaded_csv)

        col_map = {c.lower().strip(): c for c in df_upload.columns}
        if "teks" not in col_map:
            st.error(
                f"Kolom `teks` tidak ditemukan pada file CSV. Kolom yang tersedia: `{list(df_upload.columns)}`."
            )
        else:
            kol_teks = col_map["teks"]
            st.info(f"File berhasil dimuat: **`{len(df_upload)}` baris**. Klik tombol di bawah untuk memproses.")

            if st.button("⚡ Jalankan Prediksi Batch CSV", type="primary"):
                teks_batch = df_upload[kol_teks].fillna("").astype(str).tolist()
                with st.spinner("Menjalankan prediksi batch pada ML Klasik V3 dan IndoBERT..."):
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

                st.success(f"Selesai memproses `{len(df_hasil)}` komentar!")
                st.dataframe(df_hasil.head(50), use_container_width=True)

                csv_bytes = df_hasil.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    label="📥 Download Hasil Prediksi Batch (.csv)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_batch_mbg.csv",
                    mime="text/csv",
                )

# ===========================================================================
# TAB 2: PERBANDINGAN MODEL & EVALUASI
# ===========================================================================
with tab2:
    st.subheader("📈 Perbandingan Performa Model pada 260 Data Uji Terstratifikasi")
    st.write(
        "Seluruh model dievaluasi pada **`260` data uji terstratifikasi** yang sama (`data/split_ids.csv`: "
        "`Negatif = 75`, `Netral = 157`, `Positif = 28`) tanpa kebocoran data (*zero data leakage*)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        label="🏆 IndoBERT (Seed 42) — Macro F1",
        value="0,7237",
        delta="+0,0275 vs LR V3",
    )
    m2.metric(
        label="🎯 IndoBERT (Seed 42) — Accuracy",
        value="77,69%",
        delta="202 / 260 benar",
    )
    m3.metric(
        label="📊 IndoBERT Rerata 3 Seed — Macro F1",
        value="0,7382 ± 0,0128",
        delta="Acc Rerata: 79,10%",
    )
    m4.metric(
        label="🧠 Klasik Terbaik (SVM / LR V3) — Macro F1",
        value="0,6975 / 0,6962",
        delta="Acc: 76,54% / 75,77%",
    )

    st.markdown("#### 📋 Tabel Perbandingan Metrik Akhir (`data/tabel_perbandingan_akhir.csv`)")
    df_comp = load_csv_data("data/tabel_perbandingan_akhir.csv")
    if not df_comp.empty:
        st.dataframe(
            df_comp.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-score": "{:.4f}",
                    "F1 Negatif": "{:.4f}",
                    "F1 Netral": "{:.4f}",
                    "F1 Positif": "{:.4f}",
                }
            ).highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1-score", "F1 Negatif", "F1 Netral", "F1 Positif"],
                color="#dcfce7",
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("File `data/tabel_perbandingan_akhir.csv` tidak ditemukan.")

    st.divider()
    st.markdown("#### 📊 Visualisasi Perbandingan Metrik & Confusion Matrix")
    img_comp = load_image_cached("notebook/fig/perbandingan_model_akhir.png")
    if img_comp is not None:
        st.image(
            img_comp,
            caption="Perbandingan Metrik Utama (Macro) dan F1-Score per Kelas Sentimen pada Data Uji (n = 260)",
            use_container_width=True,
        )

    img_cm = load_image_cached("notebook/fig/cm_klasik_vs_indobert.png")
    if img_cm is not None:
        st.image(
            img_cm,
            caption="Perbandingan Confusion Matrix Data Uji (n = 260): Logistic Regression V3 (Balanced) vs IndoBERT Seed 42 (E4b)",
            use_container_width=True,
        )

    st.divider()
    st.markdown("#### 🔬 Ringkasan Uji Signifikansi *Paired Bootstrap* (`5.000` Resampel, `seed=42`)")
    b_col1, b_col2 = st.columns([3, 2])
    with b_col1:
        df_boot_summary = pd.DataFrame(
            [
                {
                    "Perbandingan (A - B)": "IndoBERT (Seed 42) vs Logistic Regression (V3)",
                    "F1 A": "0,7237",
                    "F1 B": "0,6962",
                    "Delta F1": "+0,0275",
                    "CI 95% Persentil": "[-0,0390, +0,0927]",
                    "p-value (2-sisi)": "0,4148",
                    "Status (alpha=0,05)": "CI memuat 0 (Belum signifikan)",
                },
                {
                    "Perbandingan (A - B)": "IndoBERT (Seed 42) vs SVM LinearSVC (V3)",
                    "F1 A": "0,7237",
                    "F1 B": "0,6975",
                    "Delta F1": "+0,0263",
                    "CI 95% Persentil": "[-0,0485, +0,1034]",
                    "p-value (2-sisi)": "0,4840",
                    "Status (alpha=0,05)": "CI memuat 0 (Belum signifikan)",
                },
                {
                    "Perbandingan (A - B)": "IndoBERT (Rerata 3 Seed) vs Logistic Regression (V3)",
                    "F1 A": "0,7382",
                    "F1 B": "0,6962",
                    "Delta F1": "+0,0419",
                    "CI 95% Persentil": "[-0,0161, +0,0998]",
                    "p-value (2-sisi)": "0,1540",
                    "Status (alpha=0,05)": "CI memuat 0 (Belum signifikan)",
                },
            ]
        )
        st.dataframe(df_boot_summary, use_container_width=True, hide_index=True)

    with b_col2:
        st.info(
            "**Komparasi Kesalahan Prediksi (`n = 260`):**\n"
            "- Salah di **Logistic Regression V3**: `63` komentar (`24,23%`)\n"
            "- Salah di **IndoBERT Seed 42**: `58` komentar (`22,31%`)\n"
            "- Salah di **kedua model**: `34` komentar\n"
            "- **Diperbaiki IndoBERT** (LR salah $\\to$ IB benar): `29` komentar\n"
            "- **Benar di LR V3 saja** (IB salah $\\to$ LR benar): `24` komentar"
        )

    st.markdown("#### 💡 Jawaban 4 Pertanyaan Evaluasi Akhir UAS")
    with st.expander("1. Model manakah yang memberikan performa terbaik?", expanded=True):
        st.markdown(
            "**IndoBERT (`indobenchmark/indobert-base-p1`, konfigurasi `E4b`: preprocessing minimal `P1`, "
            "`max_length=128`, *Focal Loss* $\\gamma=2,0$)** memberikan performa terbaik. Pada **Seed 42**, IndoBERT "
            "mencapai **Accuracy `0,7769`** (`202/260` benar) dan **Macro F1 `0,7237`** (`F1 Negatif = 0,7190`, "
            "`F1 Netral = 0,8393`, `F1 Positif = 0,6129`). Pada **rerata 3 seed (`42, 100, 2026`)**, IndoBERT meraih "
            "**Accuracy `0,7910` ± `0,0135`** dan **Macro F1 `0,7382` ± `0,0128`**. Di kelompok klasik (`V3_norm_negasi_stem`), "
            "**SVM (`LinearSVC`, `balanced`)** meraih Test Macro F1 `0,6975` (Acc `0,7654`) dan **Logistic Regression (`balanced`)** "
            "meraih CV tertinggi `0,6573` serta Test Macro F1 `0,6962` (Acc `0,7577`)."
        )
    with st.expander("2. Apakah Transformer selalu lebih baik daripada machine learning klasik?", expanded=True):
        st.markdown(
            "**Tidak selalu secara mutlak.** Meskipun IndoBERT unggul `+0,0275` Macro F1 atas LR V3, uji *paired bootstrap* "
            "(`5.000` resampel) menghasilkan **CI 95% `[-0,0390, +0,0927]`** ($p = 0,4148$) yang masih memuat angka `0`, "
            "terutama karena *class imbalance* ekstrem **`5,68 : 1`** (hanya `28` sampel uji kelas `Positif`). Selain itu, "
            "terdapat **`24` komentar uji di mana LR V3 memprediksi benar ketika IndoBERT salah** (mis. saat kata kunci "
            "permukaan tegas atau saat IndoBERT kehilangan sinyal emoji pada `P1`), serta ML klasik jauh lebih ringan "
            "dijalankan di CPU."
        )
    with st.expander("3. Jenis kalimat seperti apa yang paling sering salah diprediksi?", expanded=False):
        st.markdown(
            "1. **Sarkasme & sindiran implisit dengan kata pujian** (*\"Kalo iklan pasti sangat bagus\"* — ID 232).\n"
            "2. **Kalimat *mixed sentiment*** yang memuji niat tetapi menolak pelaksanaan, atau mendukung dengan syarat anti-korupsi (ID 742, ID 126).\n"
            "3. **Kritik tersirat berbentuk cerita/humor atau pernyataan deklaratif** tanpa kata emosional eksplisit (ID 261, ID 95, ID 254).\n"
            "4. **Pembelaan program yang memakai kosakata konflik politik** (*\"politisasi, sabotase, pidanakan\"* — ID 528).\n"
            "5. **Komentar singkat yang maknanya bergantung pada deretan emoji atau memuat typo** (ID 1009, ID 193).\n"
            "6. **Komentar informatif lintas negara atau tuntutan di luar topik MBG (*off-topic*)** yang memuat kata sensitif seperti *`miskin`* atau *`turunkan harga BBM`* (ID 29, ID 54)."
        )
    with st.expander("4. Faktor apa yang menyebabkan kesalahan prediksi?", expanded=False):
        st.markdown(
            "- **Bias kata kunci negatif/masalah (*keyword bias*)** seperti *`dikorupsi, sabotase, miskin`* yang langsung menarik prediksi ke `Negatif`.\n"
            "- **Hilangnya sinyal emoji pada preprocessing `P1`** karena karakter emoji tidak ada di kosakata *tokenizer* `indobert-base-p1`.\n"
            "- **Keterbatasan pemahaman pragmatik & pengetahuan dunia** untuk menangkap kontras ekspektasi vs realitas.\n"
            "- **Ejaan tidak baku (*typo/slang*)** yang memecah *subword* WordPiece (*`Enaknyah, biyaya, hagihan`*). \n"
            "- **Ketidakseimbangan kelas (`5,68 : 1`)** di mana dominasi kelas `Netral` (`60,31%`) menarik kalimat pendek/deklaratif ke `Netral`."
        )

# ===========================================================================
# TAB 3: EKSPLORASI DATA (EDA)
# ===========================================================================
with tab3:
    st.subheader("📊 Eksplorasi Data Komentar YouTube Program MBG (`n = 1.300`)")
    df_label = load_csv_data("data/data_label.csv")

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Komentar Bersih", "1.300", "0 duplikat & 0 null")
    e2.metric("Kelas Mayoritas (Netral)", "784 (60,31%)", "Negatif: 378 (29,08%)")
    e3.metric("Kelas Minoritas (Positif)", "138 (10,62%)", "Rasio Imbalance 5,68 : 1")
    e4.metric("Rentang Waktu Komentar", "Mar 2024 – Nov 2026", "33 Bulan Kalender")

    st.divider()
    st.markdown("#### 🖼️ Visualisasi Exploratory Data Analysis (EDA)")

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        img_lbl = load_image_cached("notebook/fig/eda_label.png")
        if img_lbl:
            st.image(img_lbl, caption="Distribusi Label Sentimen (n = 1.300)", use_container_width=True)
    with r1_c2:
        img_top = load_image_cached("notebook/fig/eda_top20.png")
        if img_top:
            st.image(img_top, caption="Top 20 Kata Paling Sering Muncul", use_container_width=True)

    img_len = load_image_cached("notebook/fig/eda_panjang.png")
    if img_len:
        st.image(
            img_len,
            caption="Distribusi Panjang Kata vs Panjang Token Subword IndoBERT (Median 14 Token, Coverage 128 = 99,31%)",
            use_container_width=True,
        )

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        img_wc = load_image_cached("notebook/fig/eda_wc_all.png")
        if img_wc:
            st.image(img_wc, caption="Word Cloud Keseluruhan Korpus Komentar MBG", use_container_width=True)
    with r2_c2:
        img_wkt = load_image_cached("notebook/fig/eda_waktu.png")
        if img_wkt:
            st.image(img_wkt, caption="Distribusi Temporal Komentar per Bulan (Maret 2024 – November 2026)", use_container_width=True)

    st.divider()
    st.markdown("#### 🔎 Penjelajah Sampel Dataset (`data/data_label.csv`)")
    if not df_label.empty:
        f_col1, f_col2 = st.columns([2, 3])
        with f_col1:
            pilihan_label = st.multiselect(
                "Filter berdasarkan Label Sentimen:",
                options=["Positif", "Netral", "Negatif"],
                default=["Positif", "Netral", "Negatif"],
            )
        with f_col2:
            kata_cari = st.text_input("Cari kata kunci di dalam komentar:", placeholder="Misal: susu, keracunan, burger, korupsi...")

        df_view = df_label[df_label["label"].isin(pilihan_label)].copy()
        if kata_cari.strip():
            df_view = df_view[df_view["teks"].str.contains(kata_cari.strip(), case=False, na=False)]

        st.caption(f"Menampilkan **`{len(df_view)}`** dari `{len(df_label)}` komentar:")
        st.dataframe(df_view[["id", "tanggal", "label", "teks"]], use_container_width=True, hide_index=True, height=360)

# ===========================================================================
# TAB 4: ERROR ANALYSIS
# ===========================================================================
with tab4:
    st.subheader("🧪 Error Analysis Kualitatif: 12 Sampel Salah Prediksi IndoBERT")
    st.write(
        "Tabel berikut menyajikan **12 kasus salah prediksi IndoBERT (Seed 42)** pada data uji yang mewakili "
        "**seluruh 6 kombinasi kesalahan antar-kelas** (`Negatif -> Positif`, `Negatif -> Netral`, "
        "`Positif -> Negatif`, `Positif -> Netral`, `Netral -> Negatif`, dan `Netral -> Positif`)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.info("**1. Sarkasme Implisit**\n\nMemakai kata pujian (*\"pasti sangat bagus\"*) untuk menyindir realitas pelaksanaan (**ID 232**).")
    k2.info("**2. Mixed Sentiment**\n\nMemuji niat baik tetapi mengkritik tata kelola, atau mendukung dengan syarat anti-korupsi (**ID 742, 126**).")
    k3.info("**3. Hilangnya Emoji di P1**\n\nAfeksi positif yang bertumpu pada deretan emoji hati/wajah hilang saat emoji dihapus (**ID 1009, 193, 254**).")
    k4.info("**4. Bias Kata Kunci & Off-Topic**\n\nKata *`sabotase, miskin, turunkan harga`* memicu prediksi `Negatif` pada teks pembelaan/netral (**ID 528, 29, 54**).")

    df_err = load_csv_data("data/error_analysis_final.csv")
    if not df_err.empty:
        df_err["Pasangan Kesalahan"] = df_err["Label Sebenarnya"] + " ➔ " + df_err["Prediksi"]
        semua_pasangan = sorted(df_err["Pasangan Kesalahan"].unique().tolist())

        pilihan_pasangan = st.multiselect(
            "Filter berdasarkan Pasangan Kesalahan (Aktual ➔ Prediksi):",
            options=semua_pasangan,
            default=semua_pasangan,
        )
        df_err_tampil = df_err[df_err["Pasangan Kesalahan"].isin(pilihan_pasangan)]
        st.caption(f"Menampilkan **`{len(df_err_tampil)}`** dari `{len(df_err)}` kasus representatif:")
        st.dataframe(
            df_err_tampil[["ID", "Pasangan Kesalahan", "Label Sebenarnya", "Prediksi", "Teks", "Analisis"]],
            use_container_width=True,
            hide_index=True,
            height=460,
        )
    else:
        st.warning("File `data/error_analysis_final.csv` tidak ditemukan.")

