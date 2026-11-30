# KARTU PROYEK — tempel di awal setiap chat baru

## KONTEKS (jangan diubah)
- Tugas: Proyek Akhir Text Mining (UAS), kelompok 2–3 orang
- Judul: Perbandingan Performa Machine Learning Klasik dan Transformer untuk
  Klasifikasi Sentimen Masyarakat terhadap Kebijakan Pendidikan Berdasarkan
  Data Media Sosial
- Topik: Program Makan Bergizi Gratis (MBG)
- Platform: YouTube (komentar video), ambil via YouTube Data API v3
- Folder kerja: D:\Teks Mining\UAS
- Lingkungan: Google Colab (GPU T4 untuk IndoBERT), Streamlit Community Cloud
- Bahasa kode: Python. Penjelasan: Bahasa Indonesia.

## ATURAN TUGAS
- Data dikumpulkan sendiri, minimal 800 komentar. DILARANG pakai dataset
  publik (Kaggle, GitHub, Hugging Face, penelitian lain).
- Kolom dataset: id, tanggal, platform, topik, teks, label
- Label manual: Positif (mendukung) / Negatif (menolak/kritik) /
  Netral (informatif)
- EDA: distribusi label, distribusi panjang teks, top 20 kata, word cloud
- ML klasik: case folding, hapus URL, mention, hashtag, emoji, angka, tanda
  baca, tokenisasi, stopword removal -> TF-IDF -> Naive Bayes, Logistic
  Regression, SVM
- Transformer: preprocessing minimal, tokenizer bawaan -> IndoBERT
  (indobenchmark/indobert-base-p1)
- Train/test split SAMA untuk semua model (stratified, random_state=42)
- Metrik: accuracy, precision, recall, F1 (macro), confusion matrix
- Analisis: model terbaik? Transformer selalu lebih baik? kalimat yang sering
  salah? faktor penyebab? + error analysis minimal 10 data
- Luaran: data_raw.csv, data_label.csv, notebook Colab, app Streamlit (deploy),
  laporan (Pendahuluan, Dataset, Metodologi, Hasil & Pembahasan, Kesimpulan),
  video 10–15 menit

## STRUKTUR FOLDER (D:\Teks Mining\UAS)
```
UAS/
├── data/        data_raw.csv, data_label.csv, data_clean.csv
├── notebook/    UAS_TextMining.ipynb
├── model/       tfidf.pkl, svm.pkl, indobert/ (atau link Hugging Face)
├── app/         app.py, requirements.txt
├── laporan/     laporan.docx
└── KARTU_PROYEK.md
```

## PROGRES (update tiap selesai satu langkah)
- [x] 1. Skrip ambil data YouTube -> data_raw.csv
- [x] 2. Pedoman label + label manual -> data_label.csv
- [x] 3. EDA
- [x] 4. Preprocessing + TF-IDF + NB/LR/SVM + evaluasi
- [~] 5. Fine-tune IndoBERT + evaluasi (IMPLEMENTASI & VALIDASI LOKAL SELESAI; eksperimen GPU Colab T4 BELUM DIJALANKAN -> belum dianggap selesai)
- [ ] 6. Tabel perbandingan + analisis + error analysis
- [ ] 7. App Streamlit + deploy
- [ ] 8. Laporan
- [ ] 9. Naskah video

## HASIL SEJAUH INI (tempel ringkasan 5 baris tiap langkah)
- Langkah 1: data_raw.csv 1300 komentar YouTube, topik MBG, sumber video di video_meta.csv.
- Langkah 2: pedoman di data/PEDOMAN_LABEL.md, label di data_label.csv (Positif 138, Negatif 378, Netral 784 pasca audit; riwayat di CHANGELOG_LABEL.md).
- Label dibuat awal oleh AI, perlu dicek ulang sampel kelompok. Netral dominan, perlu dicatat di laporan.
- Langkah 3: EDA direvisi pasca-audit di notebook/UAS_TextMining.ipynb, 7 grafik bersih di notebook/fig/. Data: 1300 baris, 0 null, 0 duplikat (ID & teks case-insensitive); rentang kontinu 33 bulan (22 aktif, 11 kosong).
- Netral 60,31% (784) / Negatif 29,08% (378) / Positif 10,62% (138), rasio 5,68:1. Wajib stratified split + Macro F1 + uji tanpa bobot vs class_weight='balanced'.
- Kata: median 9, mean 13,77, maks 194. Subword IndoBERT (indobert-base-p1): median 14, mean 19,67, maks 252; 47 >64 token, 9 >128 token (coverage 128 = 99,31%). Langkah 5 uji max_length 128 vs 256. Emoji 47,31%, angka 15,54%.
- Top kata bersih: mbg (548), makan (234), anak (216), sekolah (186), gratis (132), salfok (116), makanan (101), enak (100), program (80). Noise konteks video (salfok, burger, tangga) menjelaskan dominasi Netral.
- Langkah 4 (Bagian 4 notebook, finalisasi pasca-audit): split 80/20 stratified rs=42 -> data/split_ids.csv (1040 latih / 260 uji; Positif uji hanya 28) WAJIB dipakai ulang IndoBERT. Tuning hanya di latih (Repeated Stratified 5-Fold x2, F1 macro). Baseline mayoritas: acc 0,6038, F1 0,2510. Backup awal disimpan di backup_langkah4_awal/.
- Kamus negasi diperluas berdasarkan evaluasi konteks korpus (blom, belom, blm -> belum; nggk, ngak, nggak, ngga, gak, ga, gk, tdk, enggak, kagak -> tidak). V0 F1 uji: NB 0,6641, LR 0,6789, SVM 0,6775 (awal pra-perluasan STOP_V0: NB 0,6697, LR 0,6751, SVM 0,6802).
- Ablasi 1-faktor terdekomposisi (CV LR/NB/SVM): V0 (0,6159/0,5713/0,6112) -> V1a negasi saja (0,6264/0,5891/0,6190) -> V1b norm saja (0,6168/0,5743/0,6136; stagnan krn negasi terhapus STOP_V0) -> V1 sinergi norm+negasi (0,6375/0,5984/0,6333) -> V2 emoji (0,6345/0,5822/0,6230) -> V3a stem saja (0,6462/0,6019/0,6373) -> V3 norm+negasi+stem tertinggi (0,6573/0,6173/0,6545).
- Terbaik CV: V3 + LR balanced, F1 uji 0,6962 (acc 0,7577, 63/260 salah; V3 + SVM balanced F1 uji 0,6975). Uji paired bootstrap (5000x): selisih antar-model klasik belum signifikan (p >= 0,38). Waspada shortcut kata konteks video (salfok, burger, tangga).
- Keluaran konsisten (semua artefak aktif di model/ memakai V3_norm_negasi_stem, 10.052 fitur, sklearn 1.9.0, metadata lengkap): data/{split_ids,data_clean,hasil_klasik,pred_klasik_uji,salah_klasik_terbaik}.csv, model/{tfidf,svm,klasik_terbaik}.pkl, model/{preprocess_klasik.py,info_klasik.json}, fig/klasik_*.png.
- Langkah 5 (status 2026-11-27): notebook/Langkah_5_Fine_Tuning_IndoBERT.ipynb siap dijalankan di Colab T4 (E1-E5 x seed 42/100/2026; Inner-Train 832 / Inner-Val 208 dari 1040 latih; seleksi hanya dari Macro F1 Inner-Val; test 260 dibekukan sampai konfigurasi dikunci; paired bootstrap 5000x vs LR V3 0,6962 & SVM V3 0,6975). E6 IndoBERTweet ditunda.
- Langkah 5 BELUM ada hasil IndoBERT (tidak ada metrik/durasi). Validasi lokal hanya memakai model BERT mini acak (alur, loss, split, resume). Artefak Langkah 4 tidak diubah (SHA-256 diverifikasi). Catatan: pred_klasik_uji.csv hanya berisi V0 + LR V3; prediksi SVM V3 dibangun ulang -> data/hasil_indobert/baseline_pred_svm_v3_uji.csv (F1 identik 0,69746). Detail: CHANGELOG_LANGKAH_5.md, AUDIT_INDEPENDEN_LANGKAH_5.md.
- TODO (BELUM SELESAI): validasi buta 2 anotator manusia pada 100 sampel terstratifikasi di data/validasi_manusia/ lalu jalankan hitung_kappa.py untuk Cohen's Kappa.

---

## PANDUAN MODEL (subjektif, hemat limit)

| Langkah | Model | Effort | Alasan |
|---|---|---|---|
| 1. Skrip ambil data YouTube | Sonnet 5.5 | Medium | Kode standar, API jelas |
| 2. Pedoman label | Haiku 5.5 | Low | Teks pendek, mudah |
| 3. EDA | Sonnet 5.5 | Low | Pola umum pandas/matplotlib |
| 4. ML klasik | Sonnet 5.5 | Medium | Banyak langkah, harus rapi |
| 5. IndoBERT | Sonnet 5.5 | High | Rawan error (GPU, versi library) |
| 5b. Error IndoBERT bandel | Opus 5.5 | High | Hanya jika Sonnet gagal 2x |
| 6. Analisis + error analysis | Opus 5.5 | High | Butuh nalar bahasa, sekali jalan |
| 7. Streamlit + deploy | Sonnet 5.5 | Medium | Kode + konfigurasi deploy |
| 8. Laporan | Sonnet 5.5 | Medium | Tulisan panjang, isi sudah ada |
| 9. Naskah video | Haiku 5.5 | Low | Ringkas dari laporan |
| Tanya kecil / typo / error 1 baris | Haiku 5.5 | Low | Paling hemat |

Tips hemat:
- Satu langkah = satu chat baru. Tempel kartu ini di awal.
- Jangan tempel seluruh dataset. Cukup 10 baris contoh.
- Ada error? Tempel pesan error + sel yang error saja.
- Akhiri chat: "ringkas hasil langkah ini dalam 5 baris" -> tempel ke HASIL.
