# AUDIT INDEPENDEN — LANGKAH 4: PREPROCESSING, TF-IDF & MACHINE LEARNING KLASIK

**Tanggal Audit:** 2026-11-27  
**Topik Penelitian:** Analisis Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG) Menggunakan Pendekatan Text Mining  
**Objek Audit:** Implementasi, eksperimen, keluaran evaluasi, dan artefak model Langkah 4 pada `notebook/UAS_TextMining.ipynb` (Bagian 4, Cell 17–28), `data/{split_ids,data_clean,hasil_klasik,pred_klasik_uji,salah_klasik_terbaik}.csv`, `model/{preprocess_klasik.py,stem_cache.json,info_klasik.json,tfidf.pkl,svm.pkl,klasik_terbaik.pkl}`, `notebook/fig/klasik_*.png`, dan `KARTU_PROYEK.md`.  
**Prinsip Pelaksanaan:** Audit dilakukan sepenuhnya secara *read-only* di memori tanpa mengubah `data_label.csv`, `split_ids.csv`, `UAS_TextMining.ipynb`, hasil eksperimen, maupun file `.pkl`.

---

### A. Executive Summary

Implementasi Langkah 4 oleh Claude memiliki **kualitas rekayasa eksperimen yang tinggi, bebas dari *data leakage*, dan 100% dapat direproduksi secara numerik**. Seluruh angka yang dilaporkan Claude (`Majority baseline = 0,2510`, `NB V0 = 0,6697`, `LR V0 = 0,6751`, `SVM V0 = 0,6802`, `V3 + LR Balanced = 0,6947`, serta `63/260` salah klasifikasi) terbukti **identik hingga 4 angka desimal** dengan perhitungan ulang independen pada 260 data uji. Pembagian `data/split_ids.csv` (`1.040` latih / `260` uji, *stratified*, `random_state=42`, `0` tumpang-tindih ID) bersih dan siap dipakai ulang secara eksak oleh IndoBERT pada Langkah 5.

Audit mendalam mengidentifikasi **0 temuan Critical**, **2 catatan metodologis Major**, dan **6 temuan teknis/pelaporan Minor**:
1. **Pencampuran Variabel pada Ablasi `V1` (Major — Metodologi Ablasi):** Varian `V1_norm_negasi` mengaktifkan tiga perubahan sekaligus melalui satu parameter `negasi=True` (`RE_ULANG`, kamus `SLANG` 33 kata, dan pelestarian negasi `STOP_NEG`). Akibatnya, perbandingan langsung `V1` vs `V0` tidak mengisolasi efek negasi murni dari normalisasi. Audit ini menjalankan ablasi terdekomposisi satu faktor di memori dan membuktikan bahwa **negasi saja** menaikkan CV Macro F1 LR dari `0,6183` → `0,6264` (`+0,0081`), **normalisasi saja tanpa proteksi negasi** justru sedikit turun ke `0,6161` (`-0,0022` karena `gak/nggak → tidak` langsung terhapus oleh `STOP_V0`), sedangkan **sinergi normalisasi + negasi (`V1`)** mencapai `0,6351` (`+0,0169`).
2. **Validasi Label Manusia Masih Tertunda (Major — Validitas Data):** Ketiga berkas di `data/validasi_manusia/` masih kosong (`0/100` baris terisi), sehingga *Cohen's Kappa* belum dihitung (dan memang dicatat jujur sebagai `TODO` di `KARTU_PROYEK.md`).
3. **Temuan Minor:** Inferensi signifikansi di Cell 27 mengandalkan tumpang-tindih CI *bootstrap* marginal (bukan *paired bootstrap* selisih $\Delta\text{F1}$, meskipun uji *paired bootstrap* independen mengonfirmasi $p \ge 0,406$ / belum signifikan); perbedaan pasangan artefak `tfidf.pkl`+`svm.pkl` (`V0`) vs `klasik_terbaik.pkl` (`V3`, bertipe `dict`) yang rawan tertukar saat membangun Streamlit di Langkah 7; perbedaan versi `scikit-learn` (`1.7.2` pada Python 3.10 saat training vs `1.9.0` pada Python 3.12 lokal); variasi ejaan negasi informal (`blom, nggk, kagak`) yang belum masuk `SLANG`; serta perbedaan urutan kelas/palet warna antara grafik Bagian 3 dan Bagian 4.

**Keputusan Akhir:** **PASS WITH MINOR ISSUES** (Aman untuk melanjutkan ke Langkah 5 IndoBERT menggunakan `data/split_ids.csv` yang ada).

---

### B. Audit Preprocessing

Pemeriksaan terhadap `model/preprocess_klasik.py`, Cell 21 notebook, dan `data/data_clean.csv` (`1.300` baris × `9` kolom):

1. **Verifikasi Tahapan & Reproduksibilitas `data_clean.csv`:**
   - Urutan operasi di `bersihkan(teks, negasi, emoji, stem)`: (1) *case folding* (`str.lower()`), (2) hapus URL, `@mention`, `#hashtag`, karakter *zero-width* (`RE_JUNK`), (3) hapus emoji (atau pisahkan sebagai token pada `V2`), (4) hapus digit angka (`\d+`), (5) reduksi huruf berulang $\ge 3$ (`RE_ULANG`, hanya jika `negasi=True`), (6) hapus tanda baca, (7) tokenisasi `.split()`, (8) normalisasi kamus `SLANG` (hanya jika `negasi=True`), (9) *stopword removal* (`STOP_V0` atau `STOP_NEG` + panjang token $>1$), (10) *stemming* Sastrawi (hanya jika `stem=True`).
   - Perhitungan ulang seluruh 1.300 baris pada ke-4 varian menghasilkan **`0` perbedaan** terhadap `data/data_clean.csv`.
2. **Audit Khusus Kata Negasi (`tidak, gak, nggak, bukan, belum, jangan`):**

| Kata Uji (`"mbg <kata> bagus"`) | Masuk `STOP_V0`? | Masuk `STOP_NEG`? | Hasil `V0_spesifikasi` | Hasil `V1_norm_negasi` | Hasil `V3_norm_negasi_stem` |
|---|---|---|---|---|---|
| `tidak` | Ya (terhapus) | Tidak | `'mbg bagus'` ❌ | `'mbg tidak bagus'` ✅ | `'mbg tidak bagus'` ✅ |
| `gak` | Ya (terhapus) | Tidak | `'mbg bagus'` ❌ | `'mbg tidak bagus'` ✅ | `'mbg tidak bagus'` ✅ |
| `nggak` | Ya (terhapus) | Tidak | `'mbg bagus'` ❌ | `'mbg tidak bagus'` ✅ | `'mbg tidak bagus'` ✅ |
| `bukan` | **Tidak** | Tidak | `'mbg bukan bagus'` ✅ | `'mbg bukan bagus'` ✅ | `'mbg bukan bagus'` ✅ |
| `belum` | Ya (terhapus) | Tidak | `'mbg bagus'` ❌ | `'mbg belum bagus'` ✅ | `'mbg belum bagus'` ✅ |
| `jangan` | **Tidak** | Tidak | `'mbg jangan bagus'` ✅ | `'mbg jangan bagus'` ✅ | `'mbg jangan bagus'` ✅ |

   - **Verifikasi Kasus Nyata ID 862 (`"Mbg kita gak beracun"`, label `Positif`):**
     - `V0_spesifikasi`: `'mbg beracun'` (makna terbalik total; bahkan bigram `'mbg beracun'` masuk peringkat ke-4 fitur positif terkuat pada Logistic Regression `V0`).
     - `V1_norm_negasi` & `V2_norm_negasi_emoji`: `'mbg tidak beracun'` (makna negasi terjaga).
     - `V3_norm_negasi_stem`: `'mbg tidak racun'` (`beracun` di-*stem* menjadi `racun`, kata `tidak` tetap utuh).
3. **Catatan Cakupan Negasi Informal Lain (Minor):**
   - Ejaan seperti `blm` berhasil dinormalisasi menjadi `belum`, tetapi variasi typo yang juga muncul di korpus seperti `blom`, `nggk`, dan `kagak` belum ada di `SLANG`. Untungnya, kata-kata tersebut tidak ada di `STOP_NEG`, sehingga tidak terhapus (`'mbg blom bagus'`), hanya belum menyatu ke token `'belum'` / `'tidak'`.
   - `RE_ULANG` (`([a-z])\1{2,}` → `\1`) mengubah `nggaaak` menjadi `ngak` (1 huruf `g`), sehingga tidak cocok dengan entri `SLANG['nggak']`.
   - Komentar sangat pendek/hanya emoji menghasilkan string kosong setelah pembersihan (`6` baris di `V0`, `3` baris di `V1`/`V3`, `1` baris di `V2`), namun ditangani tanpa error oleh `TfidfVectorizer` (vektor nol).

---

### C. Audit Train-Test Split

Pemeriksaan terhadap Cell 19 dan `data/split_ids.csv`:
- **Rasio & Ukuran:** Tepat `80 : 20` — `1.040` baris `train` (`80,00%`) dan `260` baris `test` (`20,00%`), total `1.300` baris.
- **Disjointness:** Irisan ID antara `train` dan `test` = **`0` ID** (`overlap: 0`).
- **Stratifikasi Label:**
  - `train` (`1.040`): `Negatif = 303` (`29,13%`), `Netral = 627` (`60,29%`), `Positif = 110` (`10,58%`).
  - `test` (`260`): `Negatif = 75` (`28,85%`), `Netral = 157` (`60,38%`), `Positif = 28` (`10,77%`).
- **Reproduksibilitas & Kompatibilitas IndoBERT:** Pemanggilan ulang `train_test_split(df.index, test_size=0.2, stratify=df['label'], random_state=42)` menghasilkan pemetaan yang **100% identik** dengan `data/split_ids.csv`. Seluruh 24 eksperimen model klasik memakai mask `is_tr` / `is_te` yang sama, dan `data/split_ids.csv` siap digabungkan berdasarkan `id` pada Langkah 5 (IndoBERT).

---

### D. Audit Data Leakage

Pemeriksaan menyeluruh terhadap potensi kebocoran data (*data leakage*):

| Pemeriksaan Anti-Leakage | Bukti Kode & Pengujian Independen | Status |
|---|---|---|
| 1. `TfidfVectorizer` di-*fit* hanya pada `train` | Dibungkus dalam `Pipeline([('tfidf', tfidf()), ('clf', clf)])` dan di-*fit* pada `gs.fit(X[is_tr], y_tr)` (Cell 23 baris 301–303). | **AMAN (Lulus)** |
| 2. Kosakata (*vocabulary*) bebas dari `test` | Uji independen: `set(tfidf.pkl.vocabulary_) == set(TfidfVectorizer(...).fit(train_V0).vocabulary_)` bernilai **`True`** (`10.835` fitur); pada `klasik_terbaik.pkl` juga **`True`** (`10.061` fitur). Nol kata eksklusif `test` bocor ke model. | **AMAN (Lulus)** |
| 3. Hyperparameter tuning hanya di `train` | `GridSearchCV` hanya menerima `X[is_tr], y_tr`. | **AMAN (Lulus)** |
| 4. Cross-validation tidak menyentuh `test` | `RepeatedStratifiedKFold(5, 2, random_state=42)` membagi `1.040` data `train` (`832` fold-train / `208` fold-val); `TfidfVectorizer` di-*fit* ulang di tiap lipatan. | **AMAN (Lulus)** |
| 5. Pemilihan bobot & model terbaik tidak mengintip `test` | `dipilih` (Cell 23 baris 321) dan `terbaik` (Cell 25 baris 374) dipilih murni dari `cv_f1` tertinggi. Bukti kuat: pada data uji, `V1 + SVM balanced` sebenarnya memiliki Test F1 lebih tinggi (`0,7291`) daripada `V3 + LR balanced` (`0,6947`), namun skrip tetap konsisten memilih `V3 + LR balanced` berdasarkan CV (`0,6581`). | **AMAN (Lulus)** |
| 6. Preprocessing & `stem_cache.json` bebas informasi label/statistik `test` | `bersihkan()` bekerja per dokumen secara deterministik tanpa statistik korpus; `stem_cache.json` hanya memetakan kata $\to$ kata dasar Sastrawi. | **AMAN (Lulus)** |
| 7. Catatan Metodologis Struktur Video (Bukan Leakage Kode) | Sebagaimana juga diakui jujur oleh Claude di Cell 28 poin 7, `data_raw.csv` tidak menyimpan `video_id` per komentar sehingga komentar dari video viral yang sama tersebar di `train` dan `test` (memungkinkan *shortcut learning* kata konteks seperti `burger, tangga, salfok`). Ini adalah keterbatasan desain pengumpulan data awal, bukan *bug leakage* pada pipeline Langkah 4. | **Terdokumentasi** |

---

### E. Audit Model dan Hyperparameter

- **Model yang Diuji:**
  1. `MultinomialNB`: `alpha` $\in \{0,1; 0,3; 0,5; 1,0\}$; skema tanpa bobot (`fit_prior=True`) vs prior seragam (`fit_prior=False`, padanan teoretis yang tepat karena `MultinomialNB` tidak memiliki argumen `class_weight` tanpa mengubah bobot sampel dokumen).
  2. `LogisticRegression(max_iter=3000, random_state=42)`: `C` $\in \{0,3; 1; 3; 10; 30\}$; `class_weight=None` vs `class_weight='balanced'`.
  3. `LinearSVC(max_iter=20000, random_state=42)`: `C` $\in \{0,1; 0,3; 1; 3; 10\}$; `class_weight=None` vs `class_weight='balanced'`.
- **Grid TF-IDF:** `sublinear_tf=True`, `lowercase=False`, `token_pattern=r'\S+'`, `ngram_range` $\in \{(1,1), (1,2)\}$, `min_df` $\in \{1, 2\}$.
- **Total Kombinasi:** `4` varian × `3` algoritma × `2` skema bobot = `24` eksperimen `GridSearchCV` (masing-masing dievaluasi pada `10` lipatan CV = `4.320` pelatihan lipatan). Seluruh konfigurasi di `data/hasil_klasik.csv` sesuai dengan kode Cell 23.

---

### F. Audit Evaluasi

Perhitungan ulang independen pada `data/pred_klasik_uji.csv` (`n = 260`: `Negatif = 75`, `Netral = 157`, `Positif = 28`):

#### 1. Perbandingan Angka Laporan Claude vs Hitung Independen

| Model | Klaim Claude (Macro F1) | Hitung Independen (Macro F1) | Accuracy | Macro Precision | Macro Recall | Jumlah Salah (`/260`) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Majority baseline (selalu `Netral`) | `0,251` (`0,2510`) | **`0,2510`** | `0,6038` | `0,2013` | `0,3333` | `103` | **Sesuai 100%** |
| Naive Bayes `V0` (`prior seragam`) | `0,670` (`0,6697`) | **`0,6697`** | `0,7385` | `0,6565` | `0,6895` | `68` | **Sesuai 100%** |
| Logistic Regression `V0` (`balanced`) | `0,675` (`0,6751`) | **`0,6751`** | `0,7500` | `0,6787` | `0,6722` | `65` | **Sesuai 100%** |
| SVM (`LinearSVC`) `V0` (`balanced`) | `0,680` (`0,6802`) | **`0,6802`** | `0,7538` | `0,6901` | `0,6720` | `64` | **Sesuai 100%** |
| Terbaik CV: `V3` + LR `balanced` | `0,695` (`0,6947`) | **`0,6947`** | `0,7577` | `0,6845` | `0,7076` | `63` | **Sesuai 100%** |

#### 2. Rincian Per Kelas & Distribusi Prediksi (Fokus Kelas Minoritas `Positif`, `n = 28`)

| Model | F1 `Negatif` (`n=75`) | F1 `Netral` (`n=157`) | P / R / F1 `Positif` (`n=28`) | Distribusi Prediksi (`Neg / Net / Pos`) | Confusion Matrix `[[Neg],[Net],[Pos]]` |
|---|---:|---:|---:|---|---|
| Naive Bayes `V0` | `0,7013` | `0,8079` | `0,4444 / 0,5714 / 0,5000` | `79 / 145 / 36` | `[[54,15,6], [21,122,14], [4,8,16]]` |
| Logistic Regression `V0` | `0,6621` | `0,8276` | `0,5357 / 0,5357 / 0,5357` | `70 / 162 / 28` | `[[48,24,3], [15,132,10], [7,6,15]]` |
| SVM (`LinearSVC`) `V0` | `0,6528` | `0,8323` | `0,5769 / 0,5357 / 0,5556` | `69 / 165 / 26` | `[[47,25,3], [15,134,8], [7,6,15]]` |
| **Terbaik CV (`V3` + LR `bal`)** | **`0,7020`** | **`0,8247`** | **`0,5152 / 0,6071 / 0,5574`** | `76 / 151 / 33` | `[[53,19,3], [17,127,13], [6,5,17]]` |

- Seluruh angka pada matriks kebingungan (`notebook/fig/klasik_confusion_matrix.png`) dan `data/salah_klasik_terbaik.csv` (`63` baris) terverifikasi 100% akurat.
- Kelas `Positif` memang menjadi titik terlemah semua model klasik (`F1` berkisar `0,50–0,56`), karena dukungan sampel uji hanya `28` komentar (`1` prediksi meleset menggeser recall `~3,6` poin persentase) dan banyak komentar apresiasi pendek bercampur dengan `Netral`.

---

### G. Audit Cross-Validation dan Bootstrap

1. **Cross-Validation:** Menggunakan `RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)` hanya pada data latih (`1.040` baris), dengan transformasi TF-IDF diulang di dalam setiap fold melalui `Pipeline`.
2. **Temuan Metodologis pada Bootstrap (Minor):**
   - Pada Cell 27 (`boot_ci`), indeks `rng.integers(0, N, N)` memakai `seed=42` yang sama sehingga setiap model dievaluasi pada 2.000 sampel ulang yang sama, **namun** kode hanya menghitung selang kepercayaan marginal per model lalu menyimpulkan: *"Selang yang saling tumpang-tindih = selisih belum tentu nyata"*.
   - Secara statistik, pada prediksi berpasangan (*paired test set*), dua model yang berkorelasi kuat dapat berbeda signifikan meskipun CI95 marginal masing-masing saling tumpang-tindih; uji yang tepat adalah **paired bootstrap pada selisih $\Delta\text{F1} = \text{F1}_A - \text{F1}_B$**.
3. **Hasil Uji *Paired Bootstrap* Independen (`B = 10.000`, `seed = 42`):**
   - `LR V3 (Terbaik) − SVM V0`: rerata $\Delta = +0,0151$, CI95 `[-0,0319; +0,0653]`, *two-sided* $p = 0,5418$.
   - `LR V3 (Terbaik) − LR V0`: rerata $\Delta = +0,0200$, CI95 `[-0,0259; +0,0689]`, *two-sided* $p = 0,4060$.
   - `LR V3 (Terbaik) − NB V0`: rerata $\Delta = +0,0253$, CI95 `[-0,0389; +0,0899]`, *two-sided* $p = 0,4478$.
   - `SVM V0 − LR V0`: rerata $\Delta = +0,0049$, CI95 `[-0,0265; +0,0366]`, *two-sided* $p = 0,7492$.
   - `SVM V0 − NB V0`: rerata $\Delta = +0,0102$, CI95 `[-0,0495; +0,0705]`, *two-sided* $p = 0,7448$.
   - **Kesimpulan:** Kesimpulan substantif Claude bahwa belum ada perbedaan signifikan antar-model klasik pada 260 data uji **terbukti benar**, namun di laporan akhir nanti argumennya harus merujuk pada selang kepercayaan selisih berpasangan ($\Delta\text{F1}$ mencakup `0`), bukan sekadar tumpang-tindih CI marginal.

---

### H. Audit Ablation Study

1. **Temuan Pencampuran Faktor pada `V1_norm_negasi` (Major):**
   - Dalam `preprocess_klasik.py`, perpindahan dari `V0_spesifikasi` (`negasi=False`) ke `V1_norm_negasi` (`negasi=True`) mengaktifkan **tiga mekanisme sekaligus**: (a) normalisasi huruf berulang (`RE_ULANG`), (b) normalisasi 33 kata gaul (`SLANG`), dan (c) perlindungan kata negasi (`STOP_NEG`).
   - Oleh sebab itu, kenaikan CV F1 dari `V0` ke `V1` (`LR: 0,6183 → 0,6351`) **tidak sah jika diklaim sebagai efek satu komponen tunggal** tanpa dekomposisi.
2. **Hasil Ablasi Satu Faktor Independen (Logistic Regression `balanced`, CV 5×2 pada `train`):**

| Konfigurasi Ablasi Terisolasi | Normalisasi (`SLANG`+`RE_ULANG`) | Proteksi Negasi (`STOP_NEG`) | Stemming Sastrawi | CV Macro F1 (`train`) | $\Delta$ terhadap `V0` |
|---|---|---|---|---:|---:|
| `A0` (`V0_spesifikasi`) | Tidak | Tidak | Tidak | `0,6183` ± `0,0287` | — |
| `A1` (Proteksi negasi saja) | Tidak | **Ya** | Tidak | `0,6264` ± `0,0323` | `+0,0081` |
| `A2` (Normalisasi saja) | **Ya** | Tidak | Tidak | `0,6161` ± `0,0274` | `-0,0022` |
| `A3` (`V1`: Normalisasi + Negasi) | **Ya** | **Ya** | Tidak | `0,6351` ± `0,0310` | `+0,0169` |
| `A4` (Stemming saja di atas `V0`) | Tidak | Tidak | **Ya** | `0,6458` ± `0,0466` | `+0,0275` |
| `A5` (`V3`: Norm + Negasi + Stem) | **Ya** | **Ya** | **Ya** | `0,6581` ± `0,0355` | `+0,0399` |

   - **Temuan Penting:** Normalisasi gaul saja (`A2`) **tidak membantu** bila kata negasi masih dihapus oleh `STOP_V0` (sebab `gak/nggak/gk/tdk` yang dinormalisasi menjadi `tidak` tetap ikut terbuang). Sebaliknya, ketika normalisasi digabungkan dengan `STOP_NEG` (`A3`/`V1`), seluruh ragam negasi informal menyatu ke token `'tidak'` dan `'belum'` serta terlindungi dari penghapusan, menghasilkan efek sinergis (`+0,0169`).
3. **Isolasi Komponen Lainnya (Valid):**
   - **Emoji sebagai token (`V2` vs `V1`):** Hanya mengubah `emoji=True` (`LR: 0,6351 → 0,6330`, `NB: 0,5996 → 0,5822`, `SVM: 0,6327 → 0,6243`) — klaim bahwa token emoji tidak menambah performa **valid**.
   - **Stemming (`V3` vs `V1`):** Hanya mengubah `stem=True` (`LR: 0,6351 → 0,6581`, `NB: 0,5996 → 0,6173`, `SVM: 0,6327 → 0,6548`) — klaim bahwa *stemming* memberi dorongan CV konsisten `~+0,02` **valid** (dan juga terkonfirmasi oleh `A4` vs `A0` sebesar `+0,0275`).
   - **`class_weight='balanced'` vs Tanpa Bobot:** Dibandingkan secara berpasangan per `(varian, model)`; kesimpulan Claude bahwa efeknya konsisten positif tipis di CV namun campuran/kecil di data uji **jujur dan akurat**.

---

### I. Audit Model Artifacts

Pemeriksaan pada folder `model/`:

1. **Kelengkapan & Reproduksibilitas Inferensi:**
   - `klasik_terbaik.pkl` (`481.888` bytes): Berupa `dict` dengan kunci `['pipeline', 'varian', 'opsi', 'labels', 'sklearn']`, berisi `Pipeline` (`TfidfVectorizer` `10.061` fitur + `LogisticRegression(C=10, class_weight='balanced')`) pada `V3_norm_negasi_stem`. Pengujian prediksi ulang pada `clean_V3` maupun teks mentah langsung (`P.bersihkan(teks, **opsi)` dengan *cache* kosong) menghasilkan kecocokan **`100,0%` (`260/260`)** terhadap `pred_klasik_uji.csv`.
   - `tfidf.pkl` (`268.063` bytes) & `svm.pkl` (`260.811` bytes): Masing-masing adalah objek `TfidfVectorizer` (`10.835` fitur) dan `LinearSVC(C=1, class_weight='balanced')` dari konfigurasi **`V0_spesifikasi`**, dengan kecocokan **`100,0%` (`260/260`)** terhadap `pred_SVM_LinearSVC`.
   - `preprocess_klasik.py`, `stem_cache.json`, dan `info_klasik.json` tersedia lengkap; hash `sha256_data_label` di `info_klasik.json` (`fa2bb736...83c4e`) cocok persis dengan `data/data_label.csv`.
2. **Potensi Ketidaksesuaian saat Integrasi Aplikasi Streamlit di Langkah 7 (Minor):**
   - `tfidf.pkl` + `svm.pkl` dilatih pada **`V0_spesifikasi`** (`negasi=False, stem=False`), sedangkan `klasik_terbaik.pkl` dilatih pada **`V3_norm_negasi_stem`** (`negasi=True, stem=True`) dan dibungkus dalam `dict` (bukan objek `Pipeline` telanjang). Apabila aplikasi Streamlit di Langkah 7 memuat `tfidf.pkl` + `svm.pkl` tetapi memanggil `bersihkan(..., negasi=True, stem=True)`, kecocokan prediksi anjlok ke `90,38%`. Disarankan pada Langkah 7 hanya memuat `klasik_terbaik.pkl` dan membaca `opsi` langsung dari `klasik_terbaik['opsi']`.
3. **Perbedaan Versi Lingkungan Python / `scikit-learn` (Minor):**
   - Artefak `.pkl` dibuat menggunakan Python `3.10` (`scikit-learn 1.7.2`), sedangkan lingkungan Python `3.12` lokal memakai `scikit-learn 1.9.0` dan `numpy 2.5.1`, sehingga pemuatan memunculkan `InconsistentVersionWarning` (meski hasil prediksi tetap 100% identik). Pada Langkah 7 nanti, versi `scikit-learn` di `app/requirements.txt` wajib diselaraskan dengan versi saat ekspor `.pkl`.

---

### J. Audit Validasi Label Manusia

Pemeriksaan langsung pada `data/validasi_manusia/`:
- `template_anotasi_100_sampel.csv`: `100` baris tersedia, terisi `0` (`label_anotator_1: 0`, `label_anotator_2: 0`, `catatan: 0`).
- `lembar_anotator_1.csv`: `100` baris tersedia, terisi `0`.
- `lembar_anotator_2.csv`: `100` baris tersedia, terisi `0`.
- `hitung_kappa.py` & `PROSEDUR_VALIDASI_KAPPA.md`: Tersedia utuh.
- **Status:** *Cohen's Kappa* **belum dapat dihitung** dan tetap berstatus pekerjaan paralel yang tertunda menunggu pengisian independen oleh 2 anggota kelompok.

---

### K. Audit Dokumentasi

- **`KARTU_PROYEK.md`:** Progres Langkah 1–4 ditandai `[x]`, Langkah 5–9 masih `[ ]`. Seluruh ringkasan angka pada baris 64–69 akurat, jujur mengenai keterbatasan *shortcut learning* konteks video, mewajibkan pemakaian ulang `data/split_ids.csv` pada IndoBERT, dan tetap mempertahankan `TODO (BELUM SELESAI)` untuk validasi manusia.
- **Konsistensi Visual Antar-Bagian Notebook (Minor):** Bagian 3 (EDA) memakai urutan kelas `['Positif', 'Netral', 'Negatif']`, sedangkan Bagian 4 memakai `['Negatif', 'Netral', 'Positif']` dengan kode hex warna berbeda untuk `Negatif` dan `Netral`. Tidak memengaruhi kebenaran angka, tetapi sebaiknya diseragamkan saat menyusun laporan akhir.

---

### L. Daftar Temuan

#### Critical
- *Tidak ditemukan temuan Critical (0 kebocoran data, 0 kesalahan perhitungan metrik, 0 korupsi dataset/split).*

#### Major
1. **Ablasi `V1` Mencampurkan Normalisasi dan Proteksi Negasi:** Parameter `negasi=True` pada `preprocess_klasik.py` mengaktifkan normalisasi (`RE_ULANG` + `SLANG`) sekaligus `STOP_NEG`, sehingga klaim kontribusi masing-masing komponen perlu merujuk pada hasil dekomposisi satu faktor (di mana normalisasi + proteksi negasi bekerja secara sinergis).
2. **Validasi Label Manusia (`Cohen's Kappa`) Belum Terisi:** Lembar anotasi 100 sampel masih kosong (`0/100`); apabila kelak konsensus manusia mengubah sebagian label di `data_label.csv`, Bagian 4 perlu dijalankan ulang sebelum finalisasi laporan.

#### Minor
1. **Inferensi Signifikansi Bootstrap di Cell 27:** Menggunakan argumen tumpang-tindih CI95 marginal, padahal yang tepat untuk data uji yang sama adalah *paired bootstrap* pada selisih $\Delta\text{F1}$ (uji berpasangan independen mengonfirmasi seluruh selisih antar-model klasik memang belum signifikan, $p \ge 0,406$).
2. **Dua Pasang Artefak Model Berbeda Varian (`V0` vs `V3`):** `tfidf.pkl` + `svm.pkl` berasal dari `V0`, sementara `klasik_terbaik.pkl` berasal dari `V3` (dalam bentuk `dict`). Perlu kehati-hatian agar tidak salah pasang pada app Streamlit Langkah 7.
3. **Peringatan Versi `scikit-learn` (`1.7.2` vs `1.9.0`):** Memicu `InconsistentVersionWarning` lintas lingkungan; perlu *version pinning* saat deployment.
4. **Cakupan Ejaan Negasi Informal:** Kata `blom`, `nggk`, `kagak` belum ada di `SLANG`, dan `RE_ULANG` memangkas `nggaaak` menjadi `ngak` (tidak terhapus, tetapi belum ternormalisasi ke `belum`/`tidak`).
5. **Teks Kosong Pasca-Cleaning:** Terdapat `6` baris kosong pada `V0` dan `3` baris pada `V3` akibat komentar yang seluruh tokennya tersaring.
6. **Urutan Kelas & Palet Warna:** Berbeda antara grafik Bagian 3 (`Positif, Netral, Negatif`) dan Bagian 4 (`Negatif, Netral, Positif`).

#### Passed
- **Bebas Data Leakage 100%:** Kosakata TF-IDF, bobot IDF, *hyperparameter tuning*, pemilihan skema bobot, dan pemilihan model terbaik murni berasal dari `train` (`1.040` baris).
- **Split Konsisten & Siap untuk IndoBERT:** `data/split_ids.csv` (`80:20` *stratified*, `seed=42`, `0` overlap) terverifikasi eksak.
- **Akurasi Perhitungan Evaluasi 100%:** Seluruh metrik (*Accuracy*, *Precision*, *Recall*, *F1 per kelas*, *Macro F1*, *Confusion Matrix*, dan `63` salah klasifikasi) cocok 100%.
- **Integritas `data_label.csv` Terjaga:** Hash SHA-256 tetap `fa2bb73619caa1a97bc48956d611cf1e47f6a8b99880130627a2c789a6183c4e`.

---

### M. Rekomendasi Perbaikan (Urutan Prioritas)

1. **[Prioritas 1 — Sebelum/Paralel Laporan Akhir]:** Selesaikan pengisian independen `lembar_anotator_1.csv` dan `lembar_anotator_2.csv` oleh 2 anggota kelompok, lalu jalankan `hitung_kappa.py --gabung`.
2. **[Prioritas 2 — Narasi Bab Hasil & Analisis (Langkah 6 & 8)]:** Gunakan tabel ablasi satu faktor dari audit ini ketika membahas kontribusi normalisasi vs pelestarian negasi (jelaskan efek sinergisnya, jangan mengklaim `V1` sebagai efek negasi tunggal), serta gunakan hasil *paired bootstrap* ($\Delta\text{F1}$ dan *p-value*) saat menyatakan perbedaan antar-model klasik tidak signifikan secara statistik.
3. **[Prioritas 3 — Integrasi Streamlit (Langkah 7)]:** Gunakan `model/klasik_terbaik.pkl` sebagai satu-satunya bundel model klasik di aplikasi (karena sudah menyertakan `pipeline`, `opsi` preprocessing `V3`, dan `predict_proba`), serta selaraskan versi `scikit-learn` di `app/requirements.txt`.
4. **[Prioritas 4 — Opsional Penyempurnaan Kecil]:** Bila Bagian 4 dijalankan ulang di kemudian hari, tambahkan `'blom': 'belum'`, `'nggk': 'tidak'`, `'ngak': 'tidak'`, `'kagak': 'tidak'` ke `SLANG` pada `preprocess_klasik.py`, dan samakan urutan kelas/warna dengan Bagian 3.

---

### N. Kesimpulan

**Keputusan Akhir: PASS WITH MINOR ISSUES**

Pekerjaan Langkah 4 oleh Claude **valid secara teknis dan metodologis, bebas dari kebocoran data, serta seluruh angka evaluasinya terverifikasi 100% akurat**. Berkas `data/split_ids.csv` dan baseline prediksi di `data/pred_klasik_uji.csv` sudah siap dan layak menjadi pijakan langsung untuk melanjutkan ke **Langkah 5 (Fine-Tuning IndoBERT)**, sementara catatan terkait dekomposisi narasi ablasi, *paired bootstrap*, penyelarasan artefak Streamlit, dan penyelesaian *Cohen's Kappa* dapat ditindaklanjuti sesuai prioritas di atas.

---

### O. Log Revisi & Finalisasi Langkah 4 Pasca-Audit (2026-11-27)

Seluruh laporan dan angka eksperimen awal pada Bagian A s.d. N di atas dipertahankan utuh, dan seluruh berkas pra-revisi telah di-*backup* ke folder `backup_langkah4_awal/` (`data/`, `model/`, `notebook/`). Berikut adalah hasil finalisasi Langkah 4 sebelum memasuki Langkah 5 (IndoBERT):

#### 1. Backup & Integritas Data/Split
- **Folder Backup:** `backup_langkah4_awal/` menyimpan salinan byte-for-byte dari `data_clean.csv`, `hasil_klasik.csv`, `pred_klasik_uji.csv`, `salah_klasik_terbaik.csv`, `preprocess_klasik.py`, `stem_cache.json`, `info_klasik.json`, `tfidf.pkl`, `svm.pkl`, `klasik_terbaik.pkl`, dan `UAS_TextMining.ipynb` versi awal.
- **Integritas Terjaga 100%:**
  - `data/data_label.csv` SHA-256 tetap: `fa2bb73619caa1a97bc48956d611cf1e47f6a8b99880130627a2c789a6183c4e`.
  - `data/split_ids.csv` SHA-256 tetap: `c97111675dc01ebeba17116036c9e079cadeb3fa809641243fd72d45b9f83ebb` (`1.040` latih / `260` uji).

#### 2. Evaluasi Konteks & Perbaikan Kamus Negasi Informal (`model/preprocess_klasik.py`)
Pemeriksaan konteks penggunaan aktual pada `1.300` komentar `data_label.csv` sebelum penambahan kamus:

| Kata Informal | Frekuensi Korpus | Konteks Aktual di Dataset | Pemetaan `SLANG` | Status di `STOP_NEG` (`negasi=True`) |
|---|---:|---|---|---|
| `belum` | 70 komentar | Negasi temporal standar (*"belum dapat mbg"*) | `'belum'` (baku) | Dipertahankan (`'belum'`) |
| `blm` | 10 komentar | Singkatan *"belum"* (ID 156, 274, 611, 620) | `'blm' -> 'belum'` | Dipertahankan (`'belum'`) |
| `belom` | 12 komentar | Ejaan lisan *"belum"* (ID 37, 599, 722, 1034) | `'belom' -> 'belum'` | Dipertahankan (`'belum'`) |
| `blom` | 4 komentar | Ejaan lisan *"belum"* (ID 49, 313, 606, 685: *"Blom pernah dapet"*) | `'blom' -> 'belum'` | Dipertahankan (`'belum'`) |
| `gak` | 54 komentar | Negasi informal *"tidak"* (ID 30, 32, 49, 862: *"Mbg kita gak beracun"*) | `'gak' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `ga` | 30 komentar | Negasi informal *"tidak"* (ID 5, 11, 15, 37) | `'ga' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `nggak` | 25 komentar | Negasi informal *"tidak"* (ID 47, 148, 165, 208) | `'nggak' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `gk` | 25 komentar | Singkatan *"gak/tidak"* (ID 56, 75, 134, 147) | `'gk' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `tdk` | 8 komentar | Singkatan *"tidak"* (ID 463, 489, 496, 550) | `'tdk' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `enggak` | 5 komentar | Negasi informal *"tidak"* (ID 66, 403, 643, 922) | `'enggak' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `ngga` | 4 komentar | Negasi informal *"tidak"* (ID 50, 170, 426, 778) | `'ngga' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `ngak` | 2 komentar | Variasi/hasil reduksi huruf berulang dari *"nggak"* (ID 587, 676) | `'ngak' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `nggk` | 1 komentar | Singkatan *"nggak"* (ID 137: *"nggk main2 jumlahnya"*) | `'nggk' -> 'tidak'` | Dipertahankan (`'tidak'`) |
| `kagak` | 0 komentar | Negasi dialek Jakarta untuk antisipasi input aplikasi Streamlit | `'kagak' -> 'tidak'` | Dipertahankan (`'tidak'`) |

- Seluruh variasi di atas juga dimasukkan ke `EXTRA_STOP` (agar baseline `V0_spesifikasi` konsisten memperlakukan seluruh variasi negasi sebagai *stopword*) sekaligus dimasukkan ke `NEGASI` (agar `STOP_NEG = STOP_V0 - NEGASI` melindungi seluruhnya saat `negasi=True`).

#### 3. Hasil Eksperimen Ablasi Satu Faktor Terdekomposisi (`7` Varian × `3` Algoritma × `2` Skema Bobot = `42` Konfigurasi)
Fungsi `bersihkan(teks, norm=..., negasi=..., emoji=..., stem=...)` kini memisahkan parameter `norm` dan `negasi` secara independen. Hasil `RepeatedStratifiedKFold(5, 2, random_state=42)` pada `1.040` data latih (skema bobot dipilih lewat CV):

| Varian Preprocessing | `norm` | `negasi` | `emoji` | `stem` | CV F1 LR | CV F1 NB | CV F1 SVM | Rerata CV F1 | Test F1 LR | Test F1 NB | Test F1 SVM |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `V0_spesifikasi` (Baseline) | False | False | False | False | `0,6159` | `0,5713` | `0,6112` | `0,5995` | `0,6789` | `0,6641` | `0,6775` |
| `V1a_negasi_saja` (Proteksi Negasi) | False | **True** | False | False | `0,6264` | `0,5891` | `0,6190` | `0,6115` | `0,6736` | `0,6703` | `0,6927` |
| `V1b_norm_saja` (Normalisasi Saja) | **True** | False | False | False | `0,6168` | `0,5743` | `0,6136` | `0,6016` | `0,6635` | `0,6700` | `0,6861` |
| `V1_norm_negasi` (Norm + Negasi) | **True** | **True** | False | False | `0,6375` | `0,5984` | `0,6333` | `0,6231` | `0,7060` | `0,6850` | `0,7225` |
| `V2_norm_negasi_emoji` (`V1` + Emoji) | **True** | **True** | **True** | False | `0,6345` | `0,5822` | `0,6230` | `0,6132` | `0,7100` | `0,6310` | `0,7074` |
| `V3a_stem_saja` (`V0` + Stemming) | False | False | False | **True** | `0,6462` | `0,6019` | `0,6373` | `0,6284` | `0,6755` | `0,5926` | `0,6783` |
| **`V3_norm_negasi_stem` (`V1` + Stem)** | **True** | **True** | False | **True** | **`0,6573`** | **`0,6173`** | **`0,6545`** | **`0,6430`** | **`0,6962`** | **`0,6780`** | **`0,6975`** |

- **Kesimpulan Ilmiah Ablasi:**
  1. **Efek Murni Proteksi Negasi (`V1a` vs `V0`):** Menaikkan rerata CV Macro F1 sebesar `+0,0120` (`LR +0,0105`, `NB +0,0179`, `SVM +0,0079`).
  2. **Efek Murni Normalisasi Tanpa Proteksi Negasi (`V1b` vs `V0`):** Hampir nol (`+0,0021` rerata CV) karena kata negasi informal yang telah dinormalisasi menjadi `'tidak'`/`'belum'` langsung terhapus oleh `STOP_V0`.
  3. **Interaksi Sinergis Normalisasi + Proteksi Negasi (`V1` vs `V0`):** Menaikkan rerata CV Macro F1 sebesar `+0,0236` (`LR +0,0216`, `NB +0,0271`, `SVM +0,0222`) dan melampaui penjumlahan efek masing-masing komponen, karena penyatuan variasi ejaan (`gak, nggak, nggk, ngak, ga, gk, tdk, enggak -> tidak`; `blm, blom, belom -> belum`) baru bermanfaat penuh ketika kata hasil normalisasinya dilindungi oleh `STOP_NEG`.
  4. **Efek Murni Stemming (`V3a` vs `V0` dan `V3` vs `V1`):** Memberi kenaikan terbesar (`+0,0289` di atas `V0`; `+0,0199` di atas `V1`), menjadikan `V3_norm_negasi_stem` pemenang konsisten pada seluruh algoritma di CV data latih.

#### 4. Konsistensi Model Artifacts (`model/`)
- Seluruh artefak aktif di `model/` kini berasal dari varian **`V3_norm_negasi_stem`** yang sama (tidak ada lagi pencampuran `V0` dan `V3`) dan diekspor dengan `scikit-learn 1.9.0` (`0` `InconsistentVersionWarning`):
  - `model/klasik_terbaik.pkl`: `Pipeline` (`TfidfVectorizer` `10.052` fitur + `LogisticRegression(C=10, class_weight='balanced', random_state=42)`), CV F1 `0,6573`, Test F1 `0,6962` (`63/260` salah klasifikasi).
  - `model/tfidf.pkl` & `model/svm.pkl`: Pasangan `TfidfVectorizer` (`10.052` fitur) dan `LinearSVC(C=1, class_weight='balanced', random_state=42)` pada `V3_norm_negasi_stem`, CV F1 `0,6545`, Test F1 `0,6975`.
  - Setiap objek model (`tfidf.pkl.meta_`, `svm.pkl.meta_`, `klasik_terbaik.pkl['metadata']`, dan `model/info_klasik.json`) telah terverifikasi memuat 8 metadata wajib: `varian`, `opsi_preprocess`, `algoritma`, `hyperparameter`, `sklearn_version`, `tfidf_features`, `labels`, `random_state`, dan `split`.
- **Status Akhir Audit Langkah 4 Pasca-Revisi:** **PASS** (Siap melanjutkan ke Langkah 5 — Fine-Tuning IndoBERT).
