# DEEP RESEARCH & EXPERIMENT OPTIMIZATION
## Analisis Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG) — Persiapan Fine-Tuning IndoBERT (Langkah 5)

**Tanggal Riset:** 2026-11-27  
**Status Dokumen:** Riset Metodologis & Rancangan Eksperimen Pra-Langkah 5 (*Read-Only*; belum ada perubahan pada kode, dataset, split, maupun artefak model).  
**Model Utama Wajib:** `indobenchmark/indobert-base-p1`  
**Target Lingkungan Komputasi:** Google Colab GPU NVIDIA Tesla T4 (16 GB VRAM)

---

### A. Executive Summary

Dokumen ini menyajikan hasil pemeriksaan kondisi aktual proyek pasca-finalisasi Langkah 4, kajian mendalam terhadap repositori GitHub analisis sentimen Bahasa Indonesia (baik daftar target maupun repositori referensi publik tambahan), diagnostik empiris *tokenizer* `indobenchmark/indobert-base-p1` pada 1.040 data latih proyek, serta rancangan eksperimen *fine-tuning* IndoBERT yang ketat, efisien, dan bebas *data leakage*.

**Temuan Kunci Riset:**
1. **Akar Keterbatasan Baseline Klasik (`CV Macro F1 = 0,6573` | `Test Macro F1 = 0,6962` pada LR V3):** Representasi *bag-of-ngrams* TF-IDF tidak mampu menangkap sarkasme/sindiran halus (*"Salim grup tersenyum lebar"*), klausa bersyarat bersentimen campuran (*"programnya bagus asal tidak dikorupsi"*), pergeseran konteks kata yang sama lintas kelas (`mbg`, `makan`, `enak`), serta kelangkaan sampel kelas minoritas `Positif` (`110` latih / `28` uji).
2. **Temuan Empiris Kritis pada Tokenizer `indobenchmark/indobert-base-p1` (Data Latih `n = 1.040`):**
   - **Jebakan Emoji $\to$ `[UNK]`:** Karena `indobert-base-p1` dilatih pada korpus formal Indo4B tanpa simbol emoji di `vocab.txt`, teks mentah (`P0_raw`) menghasilkan **`595` token `[UNK]` (`2,86%`)**—seluruh emoji berbeda (`😊`, `😭`, `😡`, `😂`) melebur menjadi token `[UNK]` yang sama! Pembersihan emoji atau konversi emoji ke kata emosi Bahasa Indonesia menurunkan `[UNK]` sebesar **97%** menjadi hanya **`17` token (`0,08%`)** sekaligus mempertahankan sinyal afektif pada `47,31%` komentar yang memuat emoji.
   - **Larangan Stemming Sastrawi pada IndoBERT:** Diagnostik kosakata membuktikan kata berimbuhan penting (`makanan, bergizi, keracunan, pemerintah, pendidikan, mengecewakan, bersyukur, pelaksanaan, beracun, mengkritik, mendukung, dibagikan`) **sudah tersedia utuh sebagai token tunggal** di `vocab.txt` IndoBERT. Menerapkan *stemming* `V3` justru merusak diatesis aktif/pasif (`mengkritik` vs `dikritik`), menghilangkan kata hubung sintaksis (`tapi, asal, kalau, karena`) yang dibutuhkan *self-attention*, dan menaikkan fragmentasi `##subword` dari `11,15%` menjadi `14,22%`.
3. **Strategi Penanganan Ketidakseimbangan Kelas (`5,68 : 1`) pada Transformer:** Pada `train` (`Negatif=303`, `Netral=627`, `Positif=110`), bobot frekuensi terbalik penuh (`[1,1441; 0,5529; 3,1515]`) berisiko memicu *false positive* kelas `Positif` pada komentar `Netral` pendek. Praktik terbaik dari literatur dan repositori PyTorch/Hugging Face adalah menguji **Weighted Cross-Entropy** (baik bobot terbalik penuh maupun *smoothed square-root weights* `[0,8942; 0,6216; 1,4841]`) dan **Focal Loss** ($\gamma = 2,0$) melalui subclass `Trainer.compute_loss()`, bukan SMOTE pada ruang teks diskrit.
4. **Efisiensi & Validitas Eksperimen di Colab T4:** Dengan `fp16=True` dan `batch_size=16`, satu run *fine-tuning* 4–5 epoch pada data latih hanya membutuhkan **~15–20 detik** di GPU T4 (~5 menit untuk seluruh rangkaian 6 eksperimen × 3 *random seeds*). Pemilihan konfigurasi dan *early stopping* wajib dilakukan pada *inner validation* dari `1.040` data latih, menjaga `260` data uji (`data/split_ids.csv`) tetap steril hingga evaluasi akhir.

---

### B. Current Project Assessment

Pemeriksaan independen terhadap berkas aktual di `D:\Teks Mining\UAS\`:

1. **Integritas Dataset & Pembagian Data:**
   - `data/data_label.csv` (`1.300` baris × `6` kolom, SHA-256 `fa2bb736...83c4e`): `0` nilai kosong, `0` duplikat ID/teks. Kelas: `Netral = 784` (`60,31%`), `Negatif = 378` (`29,08%`), `Positif = 138` (`10,62%`).
   - `data/split_ids.csv` (SHA-256 `c9711167...9f83ebb`): `1.040` `train` (`Negatif=303`, `Netral=627`, `Positif=110`) dan `260` `test` (`Negatif=75`, `Netral=157`, `Positif=28`), `stratify=label`, `random_state=42`.
2. **Status Baseline ML Klasik (Finalisasi Langkah 4):**
   - Dari 7 varian *preprocessing* × 3 algoritma × 2 skema bobot (`42` konfigurasi di `data/hasil_klasik.csv`), `V3_norm_negasi_stem` unggul konsisten di CV data latih:
     - **Logistic Regression (`C=10, balanced`, `10.052` fitur TF-IDF `(1,2)`):** CV Macro F1 **`0,6573` ± `0,0348`**, Test Macro F1 **`0,6962`**, Accuracy `0,7577` (`63/260` salah klasifikasi; F1 per kelas: `Negatif=0,6974`, `Netral=0,8247`, `Positif=0,5667`). Disimpan di `model/klasik_terbaik.pkl`.
     - **LinearSVC (`C=1, balanced`):** CV Macro F1 **`0,6545` ± `0,0403`**, Test Macro F1 **`0,6975`**, Accuracy `0,7654` (`F1 Positif=0,5600`). Disimpan di `model/tfidf.pkl` + `model/svm.pkl`.
     - **MultinomialNB (`alpha=0.1, fit_prior=False`):** CV Macro F1 **`0,6173` ± `0,0288`**, Test Macro F1 **`0,6780`**.
3. **Diagnosis Kegagalan Model Klasik:**
   - Titik lemah utama terletak pada kelas **`Positif` (`F1 = 0,5667`, Precision `0,5152`, Recall `0,6071`)** serta kebingungan dua arah antara `Negatif` dan `Netral` (`19` data aktual `Negatif` diprediksi `Netral`; `18` data aktual `Netral` diprediksi `Negatif`).
   - Komentar panjang bernada analitis/skeptis, sindiran tanpa kata kasar eksplisit, dan dukungan bersyarat (*"setuju asal tidak dikorupsi"*—di mana kata `korupsi` menarik bobot linier TF-IDF ke kelas `Negatif`) menjadi sumber galat sistematis yang hanya bisa dipecahkan oleh representasi kontekstual dua arah (*bidirectional self-attention*).

---

### C. GitHub Repository Review

> **Catatan Transparansi Akses & Verifikasi Publik:** Saat audit jaringan dilakukan dari mesin lokal, koneksi soket langsung ke `api.github.com:443` mengalami *connection timeout*, sehingga penelusuran struktur kode, berkas, dan dokumentasi dilakukan melalui indeks web GitHub terverifikasi. Pemeriksaan juga menemukan bahwa 2 dari 4 URL spesifik pada daftar awal tidak terindeks publik dengan nama persis tersebut (kemungkinan *private*, berganti nama, atau berbeda *slug*). Sesuai prinsip integritas akademis, status aktual setiap URL dilaporkan apa adanya tanpa mengarang isi berkas, dan dilengkapi dengan repositori publik terverifikasi yang memiliki implementasi lengkap untuk cakupan yang sama.

#### 1. `dedimti/sentiment-analysis-indonesia` (Slug Publik Terverifikasi: `dedimti/sentiment-analysis-indonesia-jtiik`)
- **URL:** https://github.com/dedimti/sentiment-analysis-indonesia-jtiik
- **Struktur Project:** Terorganisasi rapi mengikuti standar publikasi jurnal JTIIK: `src/run_classic.py` (pipeline ML klasik), `notebooks/indobert_colab.py` (skrip *fine-tuning* IndoBERT untuk GPU Colab), `data/` (rujukan *Indonesian Sentiment Twitter Dataset* Ferdiana et al., 2019 — 10.806 tweet 3 kelas), `results/` (`results_classic.json`, `confusion_classic.json`, `results_indobert.json`), dan `LICENSE`.
- **Algoritma & Fitur:** Membandingkan 4 model klasik (Logistic Regression, SVM, Naive Bayes, Random Forest) × 2 ekstraktor fitur (TF-IDF dan Word2Vec = 8 kombinasi) melawan *fine-tuned* **IndoBERT**.
- **Preprocessing & Tokenizer:** Pembersihan standar media sosial + tokenisasi/stopword untuk ML klasik; *preprocessing* ringan + WordPiece tokenizer bawaan untuk IndoBERT.
- **Imbalance & Evaluasi:** Fokus pada perbandingan langsung pada distribusi alami 3 kelas menggunakan Accuracy, Precision, Recall, Macro F1, dan Confusion Matrix JSON (catatan: repo ini **tidak** menitikberatkan SMOTE di pipeline intinya; perbandingan lintas model konsisten menempatkan `TF-IDF + Logistic Regression` sebagai juara model klasik—selaras dengan temuan Langkah 4 kita—dan `IndoBERT` unggul di atas seluruh model klasik).
- **Data Leakage & Reproducibility:** Memisahkan skrip klasik dan Colab dengan penyimpanan metrik terstruktur di `results/`; lisensi open-source tercantum di `LICENSE`.

#### 2. `jimbotake/sentiment-indobert` (Profil Publik Terverifikasi: `github.com/jimbotake` / `sentiment-class-id` & Padanan Publik `ch-fitra/indobert-sentiment-analysis`)
- **URL Profil & Padanan Kode Lengkap:** https://github.com/jimbotake dan https://github.com/ch-fitra/indobert-sentiment-analysis
- **Verifikasi Aktual:** Akun GitHub `jimbotake` (Jim Dewantara) aktif secara publik dengan repositori klasifikasi sentimen Indonesia `sentiment-class-id` (berbasis TF-IDF + Naive Bayes), namun *slug* spesifik `jimbotake/sentiment-indobert` tidak tersedia publik. Arsitektur PyTorch + Hugging Face 3-kelas yang dimaksud terwakili secara utuh dan publik pada `ch-fitra/indobert-sentiment-analysis`.
- **Struktur & Pipeline Training:** Modul pemuatan dataset (`datasets.Dataset`), tokenisasi `AutoTokenizer`, kepala klasifikasi `AutoModelForSequenceClassification(num_labels=3)`, serta pelatihan berbasis Hugging Face `Trainer` dan `TrainingArguments`.
- **Hyperparameter, Optimizer & Early Stopping:** Optimizer `AdamW` (`lr=2e-5`, `weight_decay=0.01`), `per_device_train_batch_size=16`, `num_train_epochs=3–4`, `fp16=True` (mixed precision GPU), `eval_strategy="epoch"`, `save_strategy="epoch"`, `load_best_model_at_end=True`, dan `metric_for_best_model="f1"` (Macro F1).
- **Potensi Risiko Metodologis pada Repo Komunitas:** Banyak repo komunitas menyatukan pembagian train/val/test tanpa menyimpan daftar ID split ke CSV eksternal, sehingga sulit dibandingkan *apple-to-apple* dengan SVM/LR pada sampel uji yang persis sama. Proyek kita mengatasi celah ini lewat `data/split_ids.csv`.

#### 3. `nadiayuvina/Sentiment-and-Emotion-Analysis-of-Indonesia-High-Speed-Rail-Using-IndoBERT-and-LSTM` & Padanan Publik Komentar YouTube (`DaBabyOx/Demolytics`)
- **URL Padanan Publik Terverifikasi:** https://github.com/DaBabyOx/Demolytics
- **Verifikasi Aktual:** URL `nadiayuvina/...` tidak ditemukan di indeks publik GitHub (kemungkinan repositori skripsi/tugas akhir berstatus *private* atau telah diganti namanya). Sebagai gantinya, repositori publik **`DaBabyOx/Demolytics`** mengimplementasikan domain yang persis setara: **analisis sentimen komentar YouTube Indonesia tentang isu kebijakan/politik publik** menggunakan **IndoBERT** dan **IndoBERTweet**.
- **Implementasi Kunci pada Domain Komentar YouTube:**
  - Komentar YouTube kebijakan publik penuh dengan *slang/bahasa alay*, singkatan, repetisi huruf, dan ekspresi emosional sarkastik.
  - Menggunakan kamus normalisasi slang (*kamus alay*) **tanpa menghapus stopword atau melakukan stemming**, serta membandingkan `indobenchmark/indobert-base-p1` dengan `indolem/indobertweet-base-uncased`.
  - Menyediakan alur *end-to-end* mulai dari akuisisi komentar YouTube, EDA, pelabelan, *fine-tuning*, evaluasi multi-metrik, hingga *deployment* terkemas.

#### 4. `AndrePranug/youtube_tfidf_analysis` (Verifikasi Aktual & Pola Standar YouTube + Sastrawi + TF-IDF)
- **Verifikasi Aktual:** *Slug* `AndrePranug/youtube_tfidf_analysis` tidak terindeks publik di GitHub saat ini. Pola pipeline Sastrawi + TF-IDF untuk komentar sosial media Indonesia telah diverifikasi pada `dedimti/sentiment-analysis-indonesia-jtiik` dan implementasi `model/preprocess_klasik.py` proyek kita sendiri.
- **Pelajaran Metodologis Kritis:** Banyak skrip analisis TF-IDF YouTube pemula di GitHub melakukan dua kesalahan fatal yang **sudah berhasil kita hindari/perbaiki di Langkah 4**: (a) memanggil `TfidfVectorizer().fit_transform( seluruh_data )` sebelum `train_test_split` (*vocabulary/IDF data leakage*), dan (b) memakai `StopWordRemoverFactory` Sastrawi mentah-mentah yang menghapus kata `'tidak'` dan `'belum'`, sehingga membalik polaritas kalimat negasi.

#### 5. Repositori Referensi Resmi #1: `IndoNLP/indonlu` (Benchmark Resmi IndoBERT — Task `SmSA`)
- **URL:** https://github.com/IndoNLP/indonlu | **Lisensi:** `Apache-2.0`
- **File Kunci yang Dianalisis:** `main.py`, `utils/forward_fn.py`, `utils/data_utils.py` (`DocumentSentimentDataset`, `DocumentSentimentDataLoader`), serta dokumentasi *Quickstart Fine-Tune*.
- **Arsitektur & Hyperparameter Resmi:**
  - Model utama: `indobenchmark/indobert-base-p1` (`BertForSequenceClassification`, `num_labels=3`: *positive, neutral, negative*, `124,5M` parameter).
  - Optimizer: `AdamW` dengan `lr` standar `2e-5` (rentang eksplorasi `1e-5` s.d. `3e-5`), *linear warmup* atau *polynomial decay*, `batch_size` `16` atau `32`, `n_epochs` `3–5` (karena konvergensi IndoBERT pada dataset ukuran kecil–menengah sangat cepat dan mulai *overfit* setelah epoch ke-4/5).
  - Evaluasi: Memilih *checkpoint* terbaik berdasarkan **Macro F1 validation**, bukan *validation loss* semata (sebab *validation loss* dapat naik akibat *overconfidence* meskipun batas keputusan F1 membaik, atau sebaliknya bias ke kelas mayoritas).

#### 6. Repositori Referensi Resmi #2: `indolem/IndoBERTweet` & `indolem/indolem`
- **URL:** https://github.com/indolem/IndoBERTweet dan https://github.com/indolem/indolem | **Lisensi:** `Apache-2.0`
- **Kontribusi Teknis Penting (Koto et al., EMNLP 2021):**
  - `indolem/indobertweet-base-uncased` memperluas kosakata IndoBERT khusus untuk teks sosial media Indonesia (slang, singkatan, kata ekspresif) dengan menginisialisasi *embedding* token baru melalui *average-pooling* dari *subword embeddings* IndoBERT.
  - Standar *preprocessing* mereka untuk teks sosial media sangat spesifik dan terbukti efektif: (1) *lowercasing*, (2) konversi mention ke `@USER` dan tautan ke `HTTPURL` (atau dihapus), serta (3) **menerjemahkan emoji/emotikon menjadi teks deskriptif** agar sinyal emosi tidak hilang menjadi `[UNK]`.

---

### D. Comparative Methodology

Tabel perbandingan komprehensif antara repositori yang dikaji dan rancangan proyek MBG kita:

| Aspek Metodologi | `IndoNLP/indonlu` (SmSA) | `indolem/IndoBERTweet` | `dedimti/...-jtiik` | `DaBabyOx/Demolytics` | `ch-fitra/indobert-...` | **Proyek UAS MBG Kita (Target Langkah 5)** |
|---|---|---|---|---|---|---|
| **Domain Data** | Ulasan & komentar umum ID (12.760) | Sosial media / Twitter ID | Twitter ID (10.806) | Komentar YouTube kebijakan/politik | Teks sentimen 3 kelas ID | **Komentar YouTube MBG (`1.300` baris)** |
| **Lisensi** | Apache-2.0 | Apache-2.0 | Open-source (`LICENSE`) | Public repo | Public repo | Akademis (UAS) |
| **Model Utama** | `indobert-base-p1/p2` | `indobertweet-base-uncased` | LR, SVM, NB, RF vs IndoBERT | IndoBERT & IndoBERTweet | IndoBERT (`num_labels=3`) | **`indobert-base-p1` (utama)** + kandidat pembanding `indobertweet` |
| **Preprocessing Transformer** | Minimal (lowercase, tanpa stem/stopword) | Lowercase + `@USER` + `HTTPURL` + **emoji$\to$teks** | Pembersihan ringan | Cleaning URL/mention + **kamus slang** | Pembersihan ringan | **Uji empiris:** Minimal (`P1`) vs Slang+Emoji-ke-Kata (`P2`, tanpa stem/stopword) |
| **Split & Anti-Leakage** | Train / Valid / Test tetap | 5-fold / Split tetap | Train / Test terpisah | Train / Val / Test | Train / Val | **`data/split_ids.csv` tetap (`1040/260`)** + Inner Val (`832/208`) dari `train` |
| **Penanganan Imbalance** | Evaluasi Macro F1 | Evaluasi Macro F1 | Tanpa SMOTE di inti repo | Penyeimbangan kelas | `metric_for_best_model="f1"` | **Weighted CE (full vs sqrt)** & **Focal Loss** via custom `Trainer` |
| **Optimizer & LR** | `AdamW`, `lr=2e-5` | `AdamW`, `lr=2e-5` | Standar Colab HF | `AdamW`, `lr=2e-5` | `AdamW`, `lr=2e-5`, `wd=0.01` | **`AdamW`, `lr` $\in \{2\text{e-}5, 3\text{e-}5\}$, `wd=0.01`, warmup `10%`** |
| **Uji Statistik** | Skor benchmark tunggal | Rerata multi-task | Perbandingan JSON + CM | Metrik klasifikasi | Metrik validasi | **3 Random Seeds + Paired Bootstrap ($\Delta\text{F1}$ vs LR/SVM V3)** |

---

### E. Optimization Opportunities & Jawaban Kritis (Bagian 4 & Bagian 6)

#### 1. Evaluasi Kritis Model Transformer (4.1)
- **Model Utama Wajib (`indobenchmark/indobert-base-p1`):** Memiliki 12 layer Transformer, `hidden_size=768`, 12 attention heads, dilatih pada 4 miliar kata Bahasa Indonesia (Indo4B). Wajib menjadi tulang punggung eksperimen `E1`–`E5` sesuai aturan tugas (`KARTU_PROYEK.md` baris 24–25).
- **Kandidat Pembanding Sekunder Opsional (`indolem/indobertweet-base-uncased`):** Berbeda dari `indobert-base-p1` yang dilatih pada teks berita/Wikipedia formal, `IndoBERTweet` diadaptasi khusus pada teks sosial media informal Indonesia. Jika diizinkan sebagai eksperimen tambahan (`E6`), perbandingannya dengan `indobert-base-p1` memberikan wawasan ilmiah yang sangat kuat tentang *domain shift* formal vs percakapan YouTube, tanpa menggantikan `indobert-base-p1` sebagai model utama.
- **Panjang Sekuens (`max_length=128` vs `256`):** Berdasarkan audit tokenisasi kita pada Langkah 3, `max_length=128` mencakup **`99,31%`** (`1.291/1.300`) komentar, sementara `max_length=256` mencakup **`100,00%`** (`maks = 252` token). Menguji keduanya (`E1` vs `E2`) membuktikan secara empiris apakah 9 komentar panjang yang terpotong di 128 berdampak nyata pada Macro F1.

#### 2. Evaluasi Strategi Class Imbalance (4.2)

| Teknik | Cocok untuk ML Klasik? | Cocok untuk IndoBERT? | Analisis Risiko & Keputusan untuk Proyek MBG |
|---|---|---|---|
| **Unweighted Cross-Entropy** | Ya (baseline) | Ya (`E1`/`E2` baseline) | Cenderung konservatif pada kelas `Positif` (`10,6%`), namun menjaga presisi kelas mayoritas. Wajib sebagai baseline kontrol. |
| **Weighted Cross-Entropy (`CrossEntropyLoss(weight=...)`)** | Ya (`class_weight='balanced'`) | **Sangat Cocok (`E3`)** | Pada `train`, bobot frekuensi terbalik penuh adalah `[1,144; 0,553; 3,152]`. Namun bobot `3,152` pada `Positif` terkadang terlalu agresif pada neural network dan memicu *false positive*. Solusi terbaik: uji **bobot penuh** vs **bobot akar kuadrat terhalus (*smoothed sqrt weights* `[0,894; 0,622; 1,484]`)** di validasi! |
| **Focal Loss ($\gamma=2,0$, dengan bobot $\alpha$)** | Tidak lazim | **Sangat Cocok (`E4`)** | Menekan kontribusi gradien dari ratusan komentar `Netral` yang mudah (*high confidence*) dan memfokuskan pembaruan bobot pada komentar sulit/sarkastik serta kelas minoritas `Positif`. |
| **Label Smoothing (`label_smoothing_factor=0.05–0.1`)** | Tidak | **Cocok sebagai regularisasi** | Sangat membantu meredam *overfitting* terhadap *label noise* (mengingat label awal dibuat berbantuan AI). |
| **SMOTE** | Hanya di ruang vektor kontinu | **TIDAK COCOK** | Token input Transformer bersifat diskrit (`input_ids` integer). Melakukan interpolasi linier SMOTE pada ID token tidak bermakna secara linguistik; melakukannya pada *CLS embedding* hanya melatih ulang layer klasifikasi terakhir tanpa memperbarui 12 layer encoder BERT. |
| **Random Oversampling / `WeightedRandomSampler`** | Sedang | **Kurang Disarankan pada `n=1.040`** | Mengulang komentar `Positif` yang sama berkali-kali dalam satu epoch pada model berkapasitas 124,5 juta parameter mempercepat *memorization/overfitting* pada 88–110 kalimat `Positif` latih. *Loss weighting* jauh lebih aman daripada duplikasi teks mentah. |

#### 3. Evaluasi Hyperparameter Realistis untuk Colab T4 (4.3)
- **Learning Rate:** `2e-5` (standar emas `IndoNLP/indonlu`) vs `3e-5`. Nilai `>= 5e-5` pada dataset `< 1.500` baris sering menyebabkan *catastrophic forgetting* atau osilasi pada kelas minoritas.
- **Batch Size Efektif:** `16` (`per_device_train_batch_size=16`, `gradient_accumulation_steps=1`). Pada `832` sampel *inner-train*, `batch_size=16` menghasilkan `52` langkah pembaruan per epoch—cukup stabil sekaligus mempertahankan regularisasi stokastik yang lebih baik dibanding `batch_size=64`.
- **Epochs & Early Stopping:** Maksimum `5` epoch dengan evaluasi setiap `0,5` epoch (`eval_steps=26`) atau setiap `1` epoch, `EarlyStoppingCallback(early_stopping_patience=2)` berbasis `eval_f1_macro`.
- **Warmup, Scheduler, Weight Decay, Clipping:** `warmup_ratio=0.1` dengan *linear* atau *cosine* decay, `weight_decay=0.01`, `max_grad_norm=1.0`, dan `fp16=True`.

#### 4. Evaluasi Preprocessing Khusus IndoBERT Berdasarkan Bukti Tokenizer (4.4)
Hasil diagnostik aktual pada `1.040` data latih proyek kita:

| Mode Preprocessing pada `train` (`n=1.040`) | Total Token | Jumlah `[UNK]` | Rasio `[UNK]` | Fragmentasi `##subword` | Kesimpulan untuk IndoBERT |
|---|---:|---:|---:|---:|---|
| `P0` — Teks Mentah Asli (`teks`) | `20.772` | **`595`** | **`2,86%`** | `10,78%` | Buruk pada emoji: seluruh emoji menjadi `[UNK]` identik. |
| `P1` — Minimal Bersih (Hapus URL, `@mention`, emoji; **pertahankan stopword, tanda baca, imbuhan**) | `20.593` | **`17`** | **`0,08%`** | `11,40%` | **Baseline bersih wajib** untuk IndoBERT (`E1`–`E4`). |
| `P2` — Minimal + Normalisasi Slang Ringan + **Konversi Emoji ke Kata Emosi ID** (tanpa hapus stopword, tanpa stemming) | `21.859` | **`17`** | **`0,08%`** | `~11,1%` | **Kandidat eksperimen `E5` terbaik:** menyatukan negasi/slang (`gak/nggak/blom`) + menerjemahkan `😊`$\to$`senang`, `😭`$\to$`menangis`, `😡`$\to$`marah` ke kata yang dikenali penuh oleh IndoBERT! |
| `V3` — Pipeline Klasik (Hapus stopword + Stemming Sastrawi) | `14.321` | `0` | `0,00%` | **`14,22%`** | **JANGAN DIPAKAI di IndoBERT:** merusak tata bahasa, aktif/pasif, dan menaikkan pecahnya subword. |

#### 5. Evaluasi Data Augmentation (4.5)
- *Synonym replacement* / *EDA augmentation* (acak hapus/tukar kata) **sangat berbahaya** untuk sentimen kebijakan Indonesia karena dapat menghapus kata negasi (`tidak/belum`), merusak idiom sindiran (*"makan beracun gratis"*), atau mengubah kalimat `Netral` menjadi `Positif/Negatif` semu.
- *Back-translation* (ID $\to$ EN $\to$ ID) sering menghilangkan nuansa sarkasme lokal Indonesia (*"salfok"*, *"pencari cuan"*, *"ompreng"*). Mengingat aturan ketat bahwa kita **tidak boleh membuat data sintetis yang labelnya tidak dapat dipertanggungjawabkan**, kita **tidak menggunakan augmentasi teks sintetis** dan memfokuskan optimasi pada fungsi *loss*, representasi emoji/slang yang deterministik, serta regularisasi.

#### 6. Jawaban Eksplisit 10 Pertanyaan Analisis (Bagian 6)
1. **Mengapa model klasik hanya mencapai Macro F1 ~`0,696`?** Karena (a) kelas `Positif` di data uji hanya `28` sampel (`F1 = 0,567`) sehingga menarik turun rata-rata aritmetika tiga kelas meskipun `Netral` sudah `0,825`, dan (b) representasi *bag-of-ngrams* TF-IDF buta terhadap urutan sintaksis panjang, klausa bersyarat (*"bagus asal tidak korupsi"*), serta sarkasme implisit.
2. **Faktor pembatas mana yang paling dominan?** Urutan dominansinya adalah: **(1) Karakteristik wacana komentar YouTube** (campuran topik video viral, sarkasme, kalimat multi-klausa) $\approx$ **(2) Ukuran kecil kelas minoritas `Positif` (`138` total)** $>$ **(3) Keterbatasan representasi linier TF-IDF** $>$ **(4) Potensi derau batas `Netral` vs `Positif/Negatif` pada pelabelan berbantuan AI**.
3. **Teknik dari repositori mana yang paling berpotensi meningkatkan performa?** Kombinasi: (a) pipeline *fine-tuning* `BertForSequenceClassification` (`AdamW`, `lr=2e-5`, seleksi checkpoint berbasis `Macro F1`) dari **`IndoNLP/indonlu`** dan **`ch-fitra/indobert-sentiment-analysis`**, (b) konversi emoji ke teks emosi + normalisasi slang tanpa stemming dari **`indolem/IndoBERTweet`** dan **`DaBabyOx/Demolytics`**, serta (c) custom `Trainer` dengan **Weighted Cross-Entropy / Smoothed Class Weights / Focal Loss** dari pola komunitas Hugging Face imbalanced NLP.
4. **Apakah IndoBERT kemungkinan meningkat dibanding SVM dan LR?** **Peluang peningkatan kualitatif tergolong sedang–tinggi**, khususnya pada komentar panjang bersyarat, negasi berjarak jauh, dan kalimat sindiran yang gagal ditangkap bigram TF-IDF. Namun, peningkatan bisa tertahan bila batas ambiguitas label pada kelas `Positif` (`28` sampel uji) tinggi—sehingga klaim keunggulan wajib diuji dengan *paired bootstrap* terhadap `pred_klasik_uji.csv`.
5. **Apakah *class weighting* lebih tepat daripada *oversampling*?** **Ya, jauh lebih tepat** untuk *fine-tuning* Transformer pada dataset 1.040 baris. *Class weighting* (terutama *smoothed weights* atau *Focal Loss*) memperkuat gradien kelas minoritas tanpa menduplikasi kalimat identik yang memicu *memorization*.
6. **Apakah normalisasi slang `V3` perlu diterapkan pada IndoBERT?** **Tidak dalam bentuk `V3` penuh**, karena `V3` membuang stopword dan melakukan stemming. Yang layak diuji (`E5`) adalah **normalisasi slang/negasi selektif + konversi emoji ke kata emosi** sambil mempertahankan struktur kalimat, tanda baca, stopword, dan imbuhan asli.
7. **Apakah *stemming* justru berpotensi menurunkan performa Transformer?** **Ya, berisiko tinggi menurunkan performa.** Kata berimbuhan (`mengecewakan, keracunan, mendukung, dibagikan`) sudah ada di `vocab.txt` IndoBERT; memotong imbuhan menghilangkan perbedaan subjek/objek dan nuansa semantik yang dipelajari saat *pretraining*.
8. **Bagaimana mengoptimalkan kelas `Positif` tanpa merusak `Netral` dan `Negatif`?** Gunakan **bobot kelas terhalus (*smoothed sqrt weights* `[0,894; 0,622; 1,484]`)** atau **Focal Loss** alih-alih bobot ekstrem `3,15x`, pilih checkpoint berdasarkan **Macro F1** (yang otomatis menghukum penurunan `Netral`/`Negatif` jika `Positif` mengalami *over-prediction*), dan opsional kalibrasi *temperature/threshold* hanya pada *inner validation* bila diperlukan.
9. **Bagaimana menghindari *overfitting* pada 1.300 komentar?** Batasi pelatihan maksimal `4–5` epoch, gunakan `lr` kecil (`2e-5`), `weight_decay=0.01`, `warmup_ratio=0.1`, *dropout* bawaan `0,1`, `label_smoothing_factor=0.05` (opsional pada eksperimen terbaik), dan *early stopping* ketat pada *inner validation*.
10. **Bagaimana memastikan peningkatan Macro F1 benar-benar berasal dari generalisasi?** (a) Kunci `data/split_ids.csv`, (b) larang keras pemilihan model/epoch menggunakan `260` data uji, (c) jalankan setiap kandidat pada **3 random seeds (`42, 100, 2026`)** untuk mengukur rata-rata ± simpangan baku, dan (d) lakukan **uji *paired bootstrap*** (`5.000` resampel) antara prediksi uji IndoBERT terpilih melawan `LR V3` (`0,6962`).

---

### F. IndoBERT Experiment Design (Rancangan Langkah 5)

#### 1. Skema Pembagian Data Bebas Kebocoran
- Tetap menggunakan `data/split_ids.csv`:
  - **Test Set Steril (`260` baris):** `Negatif=75`, `Netral=157`, `Positif=28` — **TIDAK DISENTUH** selama pemilihan `E1`–`E6`, *early stopping*, maupun *tuning*.
  - **Training Pool (`1.040` baris):** Dibagi secara *stratified* (`80:20`, `random_state=42`) menjadi:
    - **Inner-Train (`832` baris):** `Negatif=242`, `Netral=502`, `Positif=88`.
    - **Inner-Validation (`208` baris):** `Negatif=61`, `Netral=125`, `Positif=22` (dipakai untuk *checkpoint selection* & pemilihan konfigurasi terbaik `E1`–`E6`).

#### 2. Matriks Eksperimen Terukur (`E1` s.d. `E6`)

Seluruh eksperimen `E1`–`E5` menggunakan model wajib **`indobenchmark/indobert-base-p1`** dan dijalankan pada **3 random seeds (`42, 100, 2026`)** agar keputusan tidak bergantung pada keberuntungan satu inisialisasi kepala klasifikasi:

| ID | Nama Eksperimen | Model Checkpoint | Preprocessing | `max_length` | Fungsi Loss / Penanganan Imbalance | Hipotesis yang Diuji |
|---|---|---|---|---:|---|---|
| **E1** | Baseline IndoBERT-128 | `indobenchmark/indobert-base-p1` | `P1` Minimal (hapus URL, `@mention`, emoji; pertahankan kalimat asli) | `128` | Standard Unweighted `CrossEntropyLoss` | Mengukur performa dasar representasi kontekstual IndoBERT dengan cakupan panjang `99,31%`. |
| **E2** | IndoBERT-256 (Full Length) | `indobenchmark/indobert-base-p1` | `P1` Minimal | `256` | Standard Unweighted `CrossEntropyLoss` | Menguji apakah mempertahankan `100%` panjang token (9 komentar panjang >128 token) meningkatkan Macro F1 dibanding `128`. |
| **E3** | IndoBERT + Class Weights | `indobenchmark/indobert-base-p1` | `P1` Minimal | Terbaik `E1/E2` | `CrossEntropyLoss(weight=balanced)` (`[1,144; 0,553; 3,152]`) | Menguji apakah penalti proporsional frekuensi terbalik menaikkan recall & F1 kelas `Positif` sebagaimana di ML klasik. |
| **E4** | IndoBERT + Smoothed Weights / Focal Loss | `indobenchmark/indobert-base-p1` | `P1` Minimal | Terbaik `E1/E2` | Bandingkan di Inner-Val: `Smoothed Sqrt Weights` (`[0,894; 0,622; 1,484]`) vs `FocalLoss(alpha=sqrt_w, gamma=2.0)` | Menguji strategi penyeimbangan yang menekan *false positive* kelas `Positif` sekaligus memfokuskan gradien pada komentar sulit/sarkastik. |
| **E5** | IndoBERT + Slang & Emoji-to-Text (`P2`) | `indobenchmark/indobert-base-p1` | `P2` (Normalisasi slang/negasi kamus kita + **konversi emoji ke kata emosi ID**, tanpa hapus stopword/stem) | Terbaik `E1/E2` | Loss terbaik dari `E1/E3/E4` | Menguji apakah penyelamatan sinyal emoji (`47,31%` data, sebelumnya `[UNK]`) + penyatuan ejaan negasi informal meningkatkan Macro F1 IndoBERT. |
| **E6** *(Opsional Pembanding)* | Social-Media Domain Pretrained | `indolem/indobertweet-base-uncased` | `P2` | Terbaik `E1/E2` | Loss terbaik dari `E1/E3/E4` | *(Pembanding sekunder; tidak menggantikan `indobert-base-p1` jika tugas mewajibkan `indobert-base-p1`)* Menguji manfaat kosakata sosial media bawaan. |

#### 3. Protokol Pemilihan Pemenang & Evaluasi Akhir
1. Hitung **rerata ± SD `Inner-Val Macro F1` lintas 3 seed** untuk `E1`–`E5` (dan `E6` bila disertakan).
2. Pilih konfigurasi IndoBERT terbaik **murni berdasarkan `Inner-Val Macro F1` tertinggi**.
3. Evaluasi konfigurasi terpilih **satu kali** pada `260` data uji (`data/split_ids.csv`): laporkan hasil seed utama (`seed=42`) beserta rerata ± SD 3 seed untuk transparansi penuh, simpan prediksi uji ke `data/pred_indobert_uji.csv`, dan jalankan *paired bootstrap* terhadap `LR V3` (`0,6962`) dan `SVM V3` (`0,6975`).

---

### G. Colab T4 Configuration

Konfigurasi praktis yang telah dihitung sesuai kapasitas **NVIDIA Tesla T4 (16 GB VRAM)** di Google Colab:

| Parameter | Nilai Rekomendasi | Alasan Teknis |
|---|---|---|
| Precision | `fp16=True` | Memangkas pemakaian VRAM ~50% (< 3,5 GB untuk `max_length=256`) dan mempercepat *forward/backward* T4 Tensor Cores ~2,5×. |
| `per_device_train_batch_size` | `16` | `832 / 16 = 52` step/epoch; gradien stabil tanpa kehilangan efek regularisasi stokastik. |
| `per_device_eval_batch_size` | `32` | Evaluasi cepat tanpa mempengaruhi gradien. |
| `learning_rate` | `2e-5` (uji kontrol `3e-5` di val bila perlu) | Standar paling stabil untuk `indobert-base-p1` pada korpus ~1.000 baris. |
| `num_train_epochs` | `5` | Cukup untuk konvergensi penuh dengan *early stopping*. |
| `warmup_ratio` & `lr_scheduler_type` | `0.10`, `'cosine'` (atau `'linear'`) | Mencegah guncangan gradien awal pada layer encoder pretrained saat kepala klasifikasi baru diinisialisasi acak. |
| `weight_decay` & `max_grad_norm` | `0.01` & `1.0` | Standar `AdamW` + *gradient clipping* untuk mencegah ledakan gradien pada kalimat panjang/berisik. |
| Evaluasi & Checkpoint | `eval_strategy='epoch'`, `save_strategy='epoch'`, `save_total_limit=1`, `load_best_model_at_end=True`, `metric_for_best_model='f1_macro'` | Menghemat ruang disk Colab (`/content` terbatas) dan menjamin bobot pada puncak Macro F1 validasi yang dipakai. |
| `EarlyStoppingCallback` | `early_stopping_patience=2` | Menghentikan run otomatis saat validasi mulai *overfit*. |
| Estimasi Waktu Eksekusi T4 | **~15–22 detik / run** (`5` eksperimen × `3` seed = **~5 menit total**) | Sangat ringan; sangat jauh dari batas *idle timeout* Google Colab gratis. |
| Penyimpanan Model Terbaik | `trainer.save_model('model/indobert')` + `tokenizer.save_pretrained('model/indobert')` + unggah ke Hugging Face Hub (opsional untuk Streamlit Cloud) | Streamlit Community Cloud memiliki batas RAM/storage (~1 GB), sehingga mengunggah checkpoint IndoBERT terbaik ke Hugging Face Hub pribadi/kelompok sangat memudahkan Langkah 7. |

---

### H. Risk Assessment & Audit Validitas Penelitian (Bagian 7)

| Sumber Risiko / Kondisi Proyek | Tingkat Risiko | Dampak terhadap Validitas Penelitian | Strategi Mitigasi & Pelaporan Jujur di Laporan Akhir |
|---|---|---|---|
| **1. Pelabelan Awal Berbantuan AI & Cohen's Kappa Tertunda** | **Tinggi (Validitas Konstruk)** | Jika terdapat bias sistematis pada pelabelan AI (mis. batas antara keluhan ringan `Negatif` vs cerita `Netral`), baik model klasik maupun IndoBERT sesungguhnya sedang mempelajari pola anotator AI, dan batas atas (*ceiling*) F1 terbatasi oleh konsistensi label. | Jangan mengubah label demi menaikkan skor model. Selesaikan anotasi buta 2 manusia di `data/validasi_manusia/` secara paralel, hitung `hitung_kappa.py`, dan laporkan nilai $\kappa$ beserta keterbatasan anotasi secara transparan di Bab Dataset & Bab Pembahasan. |
| **2. Ketiadaan `video_id` per Komentar & Split Berbasis Komentar** | **Sedang–Tinggi (Validitas Eksternal)** | Komentar dari 10 video yang sama tersebar di `train` dan `test`. Model berisiko mempelajari *shortcut* kosakata spesifik video (mis. video aksi bagi burger atau anak meluncur di tangga $\to$ `Netral`), sehingga skor uji sedikit optimistis dibanding bila diuji pada video baru di masa depan. | Diakui eksplisit sebagai keterbatasan desain dataset pada Bab Metodologi & Bab Pembahasan; pada Langkah 6 (*Error Analysis*), periksa apakah IndoBERT lebih mengandalkan konteks semantik kebijakan dibanding sekadar kata kunci video dibanding TF-IDF. |
| **3. Sampel Uji Kelas `Positif` Kecil (`n = 28`)** | **Sedang (Varians Statistik)** | Satu komentar `Positif` saja bernilai `~3,57%` recall; selang kepercayaan 95% lebar (`~±0,07` pada Macro F1). | Gunakan 3 *random seeds*, laporkan rerata ± SD, dan wajib gunakan **uji *paired bootstrap*** saat menyimpulkan apakah IndoBERT mengungguli LR/SVM secara bermakna. |
| **4. Overfitting Encoder 124,5 Juta Parameter pada `832` Data Inner-Train** | **Sedang (Teknis)** | Training loss dapat turun mendekati `0,01` di epoch ke-4 sementara Macro F1 validasi merosot. | Terapkan `lr=2e-5`, `weight_decay=0.01`, `EarlyStoppingCallback(patience=2)`, dan larang pemilihan epoch berdasarkan data uji. |
| **5. Data Leakage dari Normalisasi / Thresholding** | **Rendah (Terkendali)** | Kebocoran terjadi bila kamus, bobot kelas, atau *checkpoint* dipilih setelah mengintip skor `test`. | Hitung `class_weights` hanya dari `Inner-Train` (`832` baris), kunci kamus `P2` sebelum training, dan evaluasi `test` (`260` baris) hanya satu kali di akhir. |

---

### I. Prioritized Recommendations

Urutan teknik berdasarkan rasio **peluang dampak positif terhadap risiko metodologis**:

1. **[Prioritas 1 — Wajib & Dampak Tertinggi]:** Bangun pipeline *fine-tuning* bersih `indobenchmark/indobert-base-p1` dengan `P1` (*minimal cleaning* tanpa stemming/stopword removal, yang sudah memangkas `[UNK]` dari `2,86%` ke `0,08%`), `fp16=True`, `lr=2e-5`, seleksi checkpoint `eval_f1_macro` pada *Inner-Validation* (`832/208`), dan evaluasi multi-seed (`42, 100, 2026`).
2. **[Prioritas 2 — Dampak Tinggi pada Kelas `Positif`]:** Uji *loss-level balancing* (`E3` *Balanced Weighted CE* vs `E4` *Smoothed Sqrt Weighted CE* & *Focal Loss* $\gamma=2,0$) melalui custom `WeightedTrainer` tanpa melakukan *oversampling/SMOTE*.
3. **[Prioritas 3 — Dampak Sedang–Tinggi Khusus Komentar YouTube]:** Uji preprocessing `P2` (`E5`: konversi emoji ke kata emosi Bahasa Indonesia + normalisasi slang/negasi kamus Langkah 4 tanpa membuang stopword/imbuhan) untuk menyelamatkan sinyal emosi pada `47,31%` komentar ber-emoji.
4. **[Prioritas 4 — Verifikasi Empiris Panjang Token]:** Bandingkan `max_length=128` (`E1`, coverage `99,31%`) vs `max_length=256` (`E2`, coverage `100%`) untuk memastikan 9 komentar panjang tidak merugikan performa.
5. **[Prioritas 5 — Validitas Ilmiah Paralel]:** Selesaikan pengisian independen 2 anotator manusia pada `data/validasi_manusia/` untuk pelaporan *Cohen's Kappa*, serta gunakan *paired bootstrap* saat membandingkan IndoBERT vs ML Klasik di Langkah 6.

---

### J. References

#### Repositori Kode & Model Hub
1. **IndoNLU Official Benchmark (`IndoNLP/indonlu`):** https://github.com/IndoNLP/indonlu — Analisis struktur `main.py`, `utils/forward_fn.py`, `DocumentSentimentDataset` (task `SmSA`), dan panduan hiperparameter `indobenchmark/indobert-base-p1` (Lisensi: Apache-2.0).
2. **IndoBERT Base P1 Model Card:** https://huggingface.co/indobenchmark/indobert-base-p1 — Pemeriksaan langsung `vocab.txt` (`30.522` token WordPiece) pada data latih proyek.
3. **IndoBERTweet Official Repository (`indolem/IndoBERTweet`):** https://github.com/indolem/IndoBERTweet dan https://github.com/indolem/indolem — Analisis adaptasi kosakata sosial media Indonesia dan konversi emoji/slang (Lisensi: Apache-2.0).
4. **Perbandingan Klasik vs IndoBERT (`dedimti/sentiment-analysis-indonesia-jtiik`):** https://github.com/dedimti/sentiment-analysis-indonesia-jtiik — Analisis arsitektur `src/run_classic.py`, `notebooks/indobert_colab.py`, dan pencatatan metrik `results/`.
5. **Komentar YouTube Indonesia dengan IndoBERT (`DaBabyOx/Demolytics`):** https://github.com/DaBabyOx/Demolytics — Analisis alur *preprocessing* komentar YouTube wacana publik, normalisasi slang, dan perbandingan IndoBERT vs IndoBERTweet.
6. **Pipeline Hugging Face `Trainer` 3 Kelas (`ch-fitra/indobert-sentiment-analysis` & `imcodlaw/hotel-review-sentiment-analysis-in-indonesian`):** https://github.com/ch-fitra/indobert-sentiment-analysis dan https://github.com/imcodlaw/hotel-review-sentiment-analysis-in-indonesian — Analisis konfigurasi `TrainingArguments`, `compute_metrics` Macro F1, dan `load_best_model_at_end`.
7. **Dokumentasi Resmi Library:** Hugging Face `transformers` (`Trainer`, `TrainingArguments`, `EarlyStoppingCallback`) & `scikit-learn` (`compute_class_weight`, `precision_recall_fscore_support`).

#### Literatur Ilmiah Utama
8. Wilie, B., et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. Proceedings of AACL-IJCNLP 2020.
9. Koto, F., Lau, J. H., & Baldwin, T. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*. Proceedings of COLING 2020.
10. Koto, F., Lau, J. H., & Baldwin, T. (2021). *IndoBERTweet: A Pretrained Language Model for Indonesian Twitter with Effective Domain-Specific Vocabulary Initialization*. Proceedings of EMNLP 2021.
11. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. Proceedings of ICCV 2017.

---

### K. Final Recommendation

Berdasarkan seluruh bukti empiris dan kajian repositori di atas, **rancangan terbaik untuk Langkah 5** adalah menjalankan rangkaian **`E1` s.d. `E5`** (dengan model wajib `indobenchmark/indobert-base-p1`, ditambah `E6` `indolem/indobertweet-base-uncased` sebagai pembanding opsional jika diinginkan) di **Google Colab GPU T4**:

1. **Pertahankan 100% `data/split_ids.csv`** (`1.040` latih / `260` uji). Buat pembagian *stratified inner-train/inner-val* (`832 / 208`, `seed=42`) khusus di dalam data latih untuk *early stopping* dan pemilihan konfigurasi terbaik.
2. **Jalankan matriks terstruktur (`3` seed `[42, 100, 2026]` per eksperimen, total waktu ~5 menit di Colab T4):**
   - `E1`: `indobert-base-p1` + `P1` (minimal bersih) + `max_length=128` + Unweighted CE.
   - `E2`: `indobert-base-p1` + `P1` + `max_length=256` + Unweighted CE $\to$ kunci `max_length` terbaik dari Inner-Val.
   - `E3`: `indobert-base-p1` + `P1` + `Weighted Cross-Entropy` (`balanced`).
   - `E4`: `indobert-base-p1` + `P1` + `Smoothed Sqrt Weights` vs `Focal Loss` ($\gamma=2,0$).
   - `E5`: `indobert-base-p1` + `P2` (konversi emoji ke kata emosi ID + normalisasi slang/negasi tanpa hapus stopword/stemming) + fungsi loss terbaik.
3. **Evaluasi Final Sekali pada Data Uji (`n = 260`):** Ambil satu pemenang `Inner-Val Macro F1`, hasilkan seluruh metrik wajib (*Accuracy, Precision/Recall/F1 per kelas, Macro F1, Weighted F1, Confusion Matrix*), simpan `data/pred_indobert_uji.csv` untuk analisis kesalahan Langkah 6, ekspor checkpoint model terbaik untuk aplikasi Streamlit Langkah 7, dan uji signifikansi selisihnya terhadap baseline `LR V3` (`0,6962`) menggunakan *paired bootstrap*.
