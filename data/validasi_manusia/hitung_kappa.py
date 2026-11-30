"""
Skrip Evaluasi Inter-Annotator Agreement (Cohen's Kappa)
Jalankan HANYA SETELAH kedua anotator manusia selesai mengisi label secara independen.

Cara pakai:
    Opsi A (jika mengisi di lembar terpisah):
        python data/validasi_manusia/hitung_kappa.py --gabung
    Opsi B (jika sudah digabung di template_anotasi_100_sampel.csv):
        python data/validasi_manusia/hitung_kappa.py
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

VALID_LABELS = {"Positif", "Negatif", "Netral"}
HERE = Path(__file__).resolve().parent
MASTER = HERE / "template_anotasi_100_sampel.csv"
SHEET1 = HERE / "lembar_anotator_1.csv"
SHEET2 = HERE / "lembar_anotator_2.csv"
DATA_LABEL = HERE.parent / "data_label.csv"


def norm_label(s):
    return str(s).strip().capitalize() if pd.notna(s) and str(s).strip() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gabung", action="store_true", help="Gabungkan lembar_anotator_1.csv dan lembar_anotator_2.csv ke template utama")
    args = ap.parse_args()

    if args.gabung:
        d1 = pd.read_csv(SHEET1, encoding="utf-8-sig")
        d2 = pd.read_csv(SHEET2, encoding="utf-8-sig")
        m = pd.read_csv(MASTER, encoding="utf-8-sig")
        m["label_anotator_1"] = d1["label_anotator_1"].map(norm_label)
        m["label_anotator_2"] = d2["label_anotator_2"].map(norm_label)
        cat1 = d1["catatan_anotator_1"].fillna("").astype(str).str.strip()
        cat2 = d2["catatan_anotator_2"].fillna("").astype(str).str.strip()
        m["catatan"] = [
            " | ".join(x for x in [c1, c2] if x)
            for c1, c2 in zip(cat1, cat2)
        ]
        m.to_csv(MASTER, index=False, encoding="utf-8-sig")
        print(f"Berhasil menggabungkan lembar Anotator 1 & 2 ke: {MASTER}")

    df = pd.read_csv(MASTER, encoding="utf-8-sig")
    df["label_anotator_1"] = df["label_anotator_1"].map(norm_label)
    df["label_anotator_2"] = df["label_anotator_2"].map(norm_label)

    kosong_1 = (df["label_anotator_1"] == "").sum()
    kosong_2 = (df["label_anotator_2"] == "").sum()
    if kosong_1 > 0 or kosong_2 > 0:
        sys.exit(
            f"BELUM SIAP DIHITUNG: Masih ada label kosong "
            f"(Anotator 1 kosong: {kosong_1}, Anotator 2 kosong: {kosong_2}). "
            f"Lengkapi seluruh {len(df)} baris secara independen terlebih dahulu."
        )

    invalid_1 = set(df["label_anotator_1"]) - VALID_LABELS
    invalid_2 = set(df["label_anotator_2"]) - VALID_LABELS
    if invalid_1 or invalid_2:
        sys.exit(f"Label tidak valid ditemukan! Hanya boleh {VALID_LABELS}. Cek A1={invalid_1}, A2={invalid_2}")

    kappa_12 = cohen_kappa_score(df["label_anotator_1"], df["label_anotator_2"])
    agree_12 = (df["label_anotator_1"] == df["label_anotator_2"]).mean() * 100

    print("=== HASIL INTER-ANNOTATOR AGREEMENT (MANUSIA vs MANUSIA) ===")
    print(f"Jumlah sampel             : {len(df)}")
    print(f"Persentase kesepakatan    : {agree_12:.2f}%")
    print(f"Cohen's Kappa (A1 vs A2)  : {kappa_12:.4f}")

    labels_order = ["Positif", "Netral", "Negatif"]
    cm = pd.DataFrame(
        confusion_matrix(df["label_anotator_1"], df["label_anotator_2"], labels=labels_order),
        index=[f"A1_{l}" for l in labels_order],
        columns=[f"A2_{l}" for l in labels_order],
    )
    print("\nMatriks Kesepakatan (Anotator 1 vs Anotator 2):")
    print(cm)

    if DATA_LABEL.exists():
        ref = pd.read_csv(DATA_LABEL, encoding="utf-8-sig")[["id", "label"]].rename(columns={"label": "label_dataset"})
        merged = df.merge(ref, on="id", how="left")
        k_a1_ref = cohen_kappa_score(merged["label_anotator_1"], merged["label_dataset"])
        k_a2_ref = cohen_kappa_score(merged["label_anotator_2"], merged["label_dataset"])
        print("\n=== PERBANDINGAN TERHADAP LABEL DATASET SAAT INI ===")
        print(f"Cohen's Kappa (Anotator 1 vs Dataset) : {k_a1_ref:.4f}")
        print(f"Cohen's Kappa (Anotator 2 vs Dataset) : {k_a2_ref:.4f}")

    beda = df[df["label_anotator_1"] != df["label_anotator_2"]]
    print(f"\nJumlah baris berbeda pendapat (perlu diskusi konsensus): {len(beda)}")
    if len(beda) > 0:
        out_konflik = HERE / "konflik_anotasi.csv"
        beda.to_csv(out_konflik, index=False, encoding="utf-8-sig")
        print(f"Daftar konflik disimpan ke: {out_konflik}")


if __name__ == "__main__":
    main()
