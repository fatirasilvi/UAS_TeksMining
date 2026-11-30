# AUDIT INDEPENDEN — LANGKAH 3 (EXPLORATORY DATA ANALYSIS)

**Tanggal Audit:** 2026-11-27  
**Topik Penelitian:** Analisis Sentimen Masyarakat terhadap Program Makan Bergizi Gratis (MBG) Menggunakan Pendekatan Text Mining  
**Objek Audit:** Pekerjaan Langkah 3 (EDA) pada `notebook/UAS_TextMining.ipynb`, `notebook/fig/`, `data/data_label.csv`, `data/PEDOMAN_LABEL.md`, dan `KARTU_PROYEK.md`.  
**Prinsip Audit:** Seluruh file asli (`data/data_label.csv`, `notebook/UAS_TextMining.ipynb`, `notebook/fig/*`, `KARTU_PROYEK.md`) tidak diubah selama proses audit. Seluruh perhitungan dan eksekusi ulang dilakukan secara independen di lingkungan terisolasi.

---

### A. Executive Summary

Secara keseluruhan, pekerjaan Langkah 3 (EDA) yang dilakukan Claude **valid secara numerik dan dapat direproduksi**. Seluruh 10 klaim utama yang dilaporkan Claude—mulai dari jumlah baris (`1.300`), nol missing value dan nol duplikasi, distribusi label (`Netral 60,31%`, `Negatif 29,08%`, `Positif 10,62%`), median panjang teks (`9` kata), proporsi emoji (`47,3%`) dan angka (`15,5%`), hingga 7 file visualisasi—terbukti **sesuai dengan data aktual** pada `data/data_label.csv`. Eksekusi ulang seluruh cell kode notebook (`7/7` cell kode) di lingkungan bersih dengan dependensi `Sastrawi` dan `wordcloud` berjalan tanpa error (`0` error) dan mereproduksi ke-7 grafik serta daftar Top 20 kata yang identik.

Meskipun demikian, audit menemukan **2 catatan metodologis penting (Major)** dan beberapa **temuan teknis/visual ringan (Minor)**:
1. **Validitas Label & Cohen's Kappa (Major):** Label masih berasal dari proses awal berbantuan AI yang baru diaudit pada sampel oleh AI; anotasi independen oleh manusia (minimal 100 sampel oleh 2 anotator) untuk menghitung *Cohen's Kappa* belum dilakukan.
2. **Justifikasi `max_length=128` IndoBERT (Major):** Notebook dan `KARTU_PROYEK.md` membenarkan `max_length=128` berdasarkan jumlah kata (`28` komentar >64 kata, `3` >128 kata), padahal IndoBERT menggunakan tokenisasi subword *WordPiece*. Pengujian independen dengan tokenizer `indobenchmark/indobert-base-p1` menunjukkan jumlah token subword lebih panjang (`median=14`, `mean=19,67`, `max=252`, `47` komentar >64 token, `9` komentar >128 token), meski `128` tetap mencakup `99,31%` data.
3. **Detail Teknis & Visual (Minor):** Folder `fig/` tidak dibuat otomatis jika belum ada (jatuh ke `.`), `WordCloud` memakai `collocations=True` dan pemotongan huruf `s` bahasa Inggris (`gratis` tampil menjadi `grati`), sumbu waktu bulanan tidak menampilkan bulan kosong, dan artefak `.clip()` pada histogram zoom/boxplot.

**Keputusan Akhir:** **PASS WITH MINOR ISSUES**

---

### B. Audit Struktur Project

Inventaris lengkap file aktual di `D:\Teks Mining\UAS\` pada saat audit:

| Path | Ukuran (bytes) | Status & Keterangan |
|---|---:|---|
| `.gitignore` | 37 | Tersedia, mengecualikan `.env` dan `scraper/.env`. |
| `KARTU_PROYEK.md` | 4.497 | Tersedia, progres Langkah 1–3 ditandai `[x]`. |
| `CHANGELOG_LABEL.md` | 2.459 | Tersedia, mencatat 5 koreksi label pasca-audit Langkah 2. |
| `data/data_raw.csv` | 188.189 | Tersedia (1.300 baris komentar mentah). |
| `data/data_label.csv` | 196.505 | Tersedia (1.300 baris, sumber kebenaran EDA). |
| `data/data_label_backup.csv` | 195.206 | Tersedia (backup pra-revisi label). |
| `data/PEDOMAN_LABEL.md` | 1.688 | Tersedia (definisi 3 kelas & aturan kasus ambigu). |
| `data/video_meta.csv` | 10.830 | Tersedia (53 video sumber beserta kolom `url`). |
| `notebook/UAS_TextMining.ipynb` | 1.273.273 | Tersedia (16 cell: 9 markdown, 7 code; khusus Bagian 3 EDA). |
| `notebook/fig/eda_label.png` | 21.177 | Tersedia. |
| `notebook/fig/eda_panjang.png` | 54.288 | Tersedia. |
| `notebook/fig/eda_top20.png` | 32.991 | Tersedia. |
| `notebook/fig/eda_top_per_label.png` | 53.444 | Tersedia. |
| `notebook/fig/eda_wc_all.png` | 261.219 | Tersedia. |
| `notebook/fig/eda_wc_label.png` | 488.762 | Tersedia. |
| `notebook/fig/eda_waktu.png` | 26.994 | Tersedia. |
| `scraper/ambil_youtube.py` | 8.075 | Tersedia. |
| `scraper/requirements.txt` | 34 | Tersedia. |
| `scraper/README_langkah1.md` | 1.376 | Tersedia. |
| `scraper/.env` | 56 | Tersedia (terlindungi `.gitignore`). |

**Catatan:**
- Seluruh file yang dilaporkan Claude tersedia, tidak ada file output yang hilang, dan tidak ada duplikasi visualisasi.
- Folder `model/`, `app/`, dan `laporan/` yang tercantum di struktur rencana `KARTU_PROYEK.md` belum ada karena tahapnya belum dimulai (Langkah 4–8).
- Tidak ada perubahan tak terdokumentasi pada `data/data_label.csv`.

---

### C. Audit Notebook

Pemeriksaan terhadap `notebook/UAS_TextMining.ipynb` (nbformat 4.5, 16 cell):

1. **Struktur & Urutan Logis:**
   - Urutan analisis sudah runtut: Setup & load data (Cell 1) → Cek kualitas data (Cell 3) → Distribusi label (Cell 5) → Distribusi panjang teks (Cell 8) → Top 20 kata (Cell 10) → Word cloud (Cell 12) → Sebaran waktu, ciri teks & sampel data (Cell 14) → Ringkasan temuan (Cell 15).
   - `execution_count` berurutan `1` s.d. `7` tanpa celah, tidak ada cell yang belum dieksekusi, tidak ada output kedaluwarsa, dan tidak ada variabel yang dipakai sebelum didefinisikan.
2. **Hasil Eksekusi Ulang Bersih:**
   - **Pengujian 1 (Lingkungan Python 3.12 lokal tanpa install `Sastrawi` & `wordcloud`):** Gagal di Cell 1 dengan `ModuleNotFoundError: No module named 'wordcloud'` (karena kedua paket belum terpasang di Python lokal; di notebook ada `!pip -q install Sastrawi wordcloud` untuk Colab/Jupyter).
   - **Pengujian 2 (Lingkungan terisolasi dengan `Sastrawi` & `wordcloud` terpasang, cwd di `notebook/` dengan `../data/data_label.csv`):** Seluruh `7/7` cell kode berjalan sukses (`0` error), menghasilkan ke-7 file PNG di `fig/`, dan mereproduksi hasil identik.
3. **Temuan Teknis pada Kode:**
   - **Cell 1 (`PATH`):** Daftar pencarian `['../data/data_label.csv', 'data/data_label.csv', '/content/data_label.csv']` tidak menyertakan `'data_label.csv'` di direktori kerja aktif, sehingga menimbulkan `StopIteration` jika dijalankan langsung di folder yang berisi `data_label.csv`.
   - **Cell 1 (`FIG`):** `FIG = 'fig' if os.path.isdir('fig') else '.'` tidak membuat folder `fig/` secara otomatis jika belum ada.
   - **Cell 3 (Duplikasi):** Hanya memeriksa `df.teks.duplicated().sum()`, belum memeriksa `df.id.duplicated().sum()` maupun duplikasi teks *case-insensitive* (`df.teks.str.lower().duplicated().sum()`).
   - **Cell 10 (Stopwords):** Daftar stopword Sastrawi + slang belum menyaring beberapa kata umum non-informatif seperti `sama` (173), `jadi` (82), `buat` (68), `banyak` (63), dan `mau` (54), sehingga masuk ke Top 20.
   - **Cell 12 (`WordCloud`):** Menggunakan parameter default `collocations=True` dan normalisasi internal `WordCloud`, yang memunculkan bigram serta pemotongan huruf akhir `'s'` (`gratis` → `grati`).

---

### D. Audit Statistik

Seluruh metrik dihitung ulang secara independen dari `data/data_label.csv` menggunakan Python 3.12 dan Pandas 3.0.5:

| Metrik | Klaim Claude | Hasil Hitung Independen | Status |
|---|---|---|---|
| Jumlah baris & kolom | `1.300` baris, `6` kolom | `(1300, 6)` — `id, tanggal, platform, topik, teks, label` | **Sesuai** |
| Missing values | `0` di semua kolom | `0` di seluruh 6 kolom | **Sesuai** |
| Duplikasi ID | Tidak disebut eksplisit (`0`) | `0` | **Sesuai** |
| Duplikasi teks (eksak & lowercase) | `0` (cek eksak) | `0` eksak, `0` lowercase | **Sesuai** |
| Distribusi platform & topik | YouTube, topik MBG | `YouTube: 1300`, `Program Makan Bergizi Gratis: 1300` | **Sesuai** |
| Rentang tanggal | `2024-03-11` s.d. `2026-11-27` | `2024-03-11` s.d. `2026-11-27` | **Sesuai** |
| Label **Netral** | `784` (`60,31%`) | `784` (`60,3077%` → `60,31%`) | **Sesuai** |
| Label **Negatif** | `378` (`29,08%`) | `378` (`29,0769%` → `29,08%`) | **Sesuai** |
| Label **Positif** | `138` (`10,62%`) | `138` (`10,6154%` → `10,62%`) | **Sesuai** |
| Total persentase | — | Eksak `100,00%` (jumlah pembulatan 2 desimal: `100,01%`) | **Catatan kecil** |
| Rasio kelas terbesar : terkecil | `5,68 : 1` | `784 / 138 = 5,6812 : 1` | **Sesuai** |
| Panjang kata (`str.split()`) | Min `3`, Maks `194`, Mean `13,8`, Median `9`, Std `16,3` | Min `3`, Maks `194`, Mean `13,77`, Median `9,0`, Std `16,29` | **Sesuai** |
| Panjang karakter (`str.len()`) | Min `12`, Maks `1269`, Mean `84,2`, Median `54`, Std `108,0` | Min `12`, Maks `1269`, Mean `84,22`, Median `54,0`, Std `108,00` | **Sesuai** |
| Komentar >64 & >128 kata | `28` (>64), `3` (>128) | `28` (>64 kata), `3` (>128 kata), `65` (==3 kata) | **Sesuai** |
| Mengandung emoji (Unicode) | `47,3%` | `615 / 1300 = 47,31%` (regex notebook & regex Unicode lebih luas sama-sama `615`) | **Sesuai** |
| Mengandung angka (`\d`) | `15,5%` | `202 / 1300 = 15,54%` | **Sesuai** |
| Mengandung URL / `@` / `#` | `0,0%` / `0,2%` / `0,1%` | URL `0` (`0,00%`), `@` `2` (`0,15%`), `#` `1` (`0,08%`) | **Sesuai** |
| Top 5 kata dominan | `mbg, makan, anak, sekolah, gratis` | `mbg (548), makan (234), anak (216), sekolah (186), sama (173), gratis (132)` | **Sebagian** (`sama` #5 terlewat di ringkasan teks) |

---

### E. Audit Visualisasi

Seluruh 7 file gambar di `notebook/fig/` diperiksa langsung:

1. **`eda_label.png` (Bar Chart Distribusi Label Sentimen)**
   - **Tujuan & Sumber:** Membandingkan jumlah dan persentase 3 kelas dari `data_label.csv`.
   - **Penilaian:** Judul, label sumbu (`Jumlah komentar`), warna konsisten, serta anotasi angka (`138 (10.6%)`, `784 (60.3%)`, `378 (29.1%)`) **akurat** dan sangat mudah dibaca.
2. **`eda_panjang.png` (3-Panel Distribusi Panjang Teks)**
   - **Tujuan & Sumber:** Menampilkan histogram penuh, histogram zoom (dipotong 60), dan boxplot per label (dipotong 100).
   - **Penilaian:** Angka median (`9`) dan bentuk sebaran sesuai dataset. Namun, penggunaan `.clip(upper=60)` pada panel tengah memunculkan lonjakan batang buatan di angka `60` (akumulasi semua komentar >60 kata), dan `.clip(upper=100)` menumpuk *outlier* di garis `100`. Perlu keterangan agar tidak disalahartikan sebagai lonjakan alami di panjang 60/100 kata.
3. **`eda_top20.png` (Horizontal Bar Chart Top 20 Kata)**
   - **Tujuan & Sumber:** Menampilkan 20 kata terbanyak setelah pembersihan ringan.
   - **Penilaian:** Frekuensi sesuai (`mbg` 548, `makan` 234, `anak` 216, dst.), mudah dibaca. Kekurangan kecil: kata fungsi seperti `sama`, `jadi`, `buat`, `banyak`, `mau` masih muncul karena belum masuk daftar stopword.
4. **`eda_top_per_label.png` (3-Panel Top 15 Kata per Label)**
   - **Tujuan & Sumber:** Membandingkan kata khas tiap sentimen (`enak/bagus/alhamdulillah` di Positif, `salfok/burger/tangga` di Netral, `keracunan/rakyat` di Negatif).
   - **Penilaian:** Data akurat dan informatif untuk memahami noise topik dan fitur pembeda kelas. Catatan: skala sumbu X berbeda antar panel (`0–110`, `0–280`, `0–150`).
5. **`eda_wc_all.png` (Word Cloud Semua Komentar)**
   - **Tujuan & Sumber:** Gambaran visual kata dominan seluruh korpus.
   - **Penilaian:** Ukuran kata proporsional, terbaca baik, namun `collocations=True` dan normalisasi plural Inggris pada `WordCloud` memunculkan kata terpotong `grati` dan bigram `makan grati`.
6. **`eda_wc_label.png` (3-Panel Word Cloud per Label)**
   - **Tujuan & Sumber:** Membandingkan dominasi kata per kelas sentimen.
   - **Penilaian:** Konsisten dengan `eda_top_per_label.png` dan berguna secara kualitatif; memiliki artefak `grati` yang sama seperti `eda_wc_all.png`.
7. **`eda_waktu.png` (Stacked Bar Chart Komentar per Bulan & Label)**
   - **Tujuan & Sumber:** Melihat sebaran temporal (`2024-03` s.d. `2026-11`).
   - **Penilaian:** Jumlah per bulan akurat (puncak di `2025-09` dan `2026-09`), mudah dibaca. Catatan: `pd.crosstab` menghilangkan bulan tanpa komentar (mis. melompat dari `2024-06` ke `2024-12` dan `2025-02` ke `2025-09`), sehingga jarak sumbu X tidak seragam secara kronologis.

Ke-7 visualisasi memberikan informasi yang saling melengkapi (tidak redundan) dan relevan untuk analisis dataset serta perancangan preprocessing.

---

### F. Audit Metodologi

1. **Ketidakseimbangan Kelas (`Netral 60,31%`, `Negatif 29,08%`, `Positif 10,62%`):**
   - Rasio `5,68 : 1` berisiko membuat model bias memprediksi `Netral` dan membuat metrik *Accuracy* tampak tinggi semu.
   - Rekomendasi Claude (`stratify`, **Macro F1**, dan `class_weight='balanced'`) sudah tepat secara konseptual. Namun, pada tahap eksperimen nanti `class_weight='balanced'` perlu diuji sebagai perbandingan terhadap baseline tanpa bobot (bukan diasumsikan otomatis unggul di semua model).
2. **Kualitas Label & Cohen's Kappa:**
   - Label awal dibantu AI dan baru diaudit 100 sampel secara berbantuan AI (5 koreksi tercatat di `CHANGELOG_LABEL.md`). Masih ada potensi *label noise* di sisa ~1.200 baris yang belum diaudit satu per satu.
   - **Cohen's Kappa belum dapat dihitung** karena belum ada dua set anotasi manusia yang independen pada sampel yang sama.
   - **Prosedur yang diperlukan:** Ambil minimal 100 komentar secara acak terstratifikasi (kolom `id` dan `teks` tanpa kolom `label`), minta minimal 2 anggota kelompok melabeli secara terpisah berpanduan `data/PEDOMAN_LABEL.md`, lalu hitung `cohen_kappa_score` antar-anotator (dan antara hasil konsensus manusia dengan `data_label.csv`) sebelum finalisasi laporan.
3. **Karakteristik Bahasa:**
   - Identifikasi 47,3% emoji, bahasa informal/slang (`salfok`, `dapet`, `ga`), sarkasme (`makanan beracun gratis`), dan komentar di luar kebijakan (`burger`, `tangga`, `lagu`) sudah tepat. Hal ini mendukung keputusan memisahkan pipeline preprocessing: pembersihan agresif untuk ML klasik (TF-IDF) dan pembersihan minimal untuk IndoBERT.
4. **Persiapan IndoBERT (`max_length=128`):**
   - Klaim Claude bahwa `max_length=128` cukup karena hanya `3` komentar >128 kata **keliru secara metodologis** karena menyamakan jumlah kata spasi dengan jumlah token subword.
   - Pengukuran independen menggunakan vocab `indobenchmark/indobert-base-p1` menghasilkan:
     - Panjang token subword: `min = 5`, `median = 14`, `mean = 19,67`, `max = 252`, `P95 = 52,0`, `P99 = 113,01`.
     - Komentar >64 token: **47** (bukan 28).
     - Komentar >128 token: **9** (bukan 3), mencakup `99,31%` (`1.291/1.300`) data; >256 token: **0**.
   - Jadi `max_length=128` tetap kandidat yang masuk akal untuk eksperimen Langkah 5, tetapi justifikasinya harus berbasis distribusi token subword dan bukan ditetapkan final sebelum uji coba.

---

### G. Audit Google Colab

- **Path Absolut Windows:** Tidak ada path absolut Windows di dalam `UAS_TextMining.ipynb`.
- **Dependensi:** Cell 1 menyertakan `!pip -q install Sastrawi wordcloud`, sesuai untuk runtime Colab.
- **Pembacaan Dataset:** Mendukung `/content/data_label.csv` sesuai instruksi unggah Colab.
- **Output Visualisasi:** Di Colab, jika folder `/content/fig` belum dibuat manual, `FIG = 'fig' if os.path.isdir('fig') else '.'` akan menyimpan seluruh PNG di `/content/` alih-alih `/content/fig/`.
- **Status Pengujian:** Notebook telah terbukti berjalan `0` error pada pengujian lokal bersih yang meniru struktur folder project. Eksekusi langsung di server Google Colab belum dilakukan pada audit ini (kompatibilitas Colab disimpulkan dari inspeksi statis kode dan pengujian lokal bersih).

---

### H. Audit Dokumentasi (`KARTU_PROYEK.md`)

- **Langkah 1 (`[x]`):** Benar selesai (`data_raw.csv` 1.300 baris, `video_meta.csv` 53 video).
- **Langkah 2 (`[x]`):** Sesuai status aktual (`data_label.csv` 138/378/784, `PEDOMAN_LABEL.md`, `CHANGELOG_LABEL.md`). TODO verifikasi anggota kelompok + Cohen's kappa masih terbuka dan dicatat jujur.
- **Langkah 3 (`[x]`):** Selesai dengan bukti notebook dan 7 gambar. Ringkasan statistik akurat, kecuali alasan `max_length=128` yang masih merujuk jumlah kata (`28 komentar >64 kata`) dan ringkasan top kata yang melewati `sama`.

---

### I. Daftar Temuan

#### Critical
- *Tidak ditemukan temuan Critical.*

#### Major
1. **Validasi Manusia & Cohen's Kappa Belum Dilakukan:** Label awal dibuat AI dan belum diverifikasi oleh dua anotator manusia independen untuk perhitungan Cohen's Kappa (mengurangi kekuatan validitas manual pada laporan akademis).
2. **Justifikasi `max_length=128` Berbasis Jumlah Kata, Bukan Token Subword:** Di Cell 8, Cell 15, dan `KARTU_PROYEK.md`, jumlah komentar terpotong dihitung dari jumlah kata (`3` >128 kata), padahal tokenizer `indobenchmark/indobert-base-p1` menghasilkan `9` komentar >128 token (`47` >64 token, maks `252` token).

#### Minor
1. **Pembuatan Folder `fig/` Tidak Otomatis:** Cell 1 tidak menjalankan `os.makedirs('fig', exist_ok=True)`.
2. **Lookup Path Kurang 1 Kasus:** Cell 1 `PATH` tidak mengecek `'data_label.csv'` di direktori kerja aktif.
3. **Cek Duplikasi Belum Lengkap:** Cell 3 hanya memeriksa `df.teks.duplicated()`, belum mengecek `df.id.duplicated()` dan `df.teks.str.lower().duplicated()`.
4. **Artefak `WordCloud`:** `collocations=True` dan stemmer plural Inggris mengubah `gratis` menjadi `grati` pada `eda_wc_all.png` & `eda_wc_label.png`.
5. **Stopword EDA Masih Loloskan Kata Umum:** `sama` (173), `jadi` (82), `buat` (68), `banyak` (63), `mau` (54) masuk ke `eda_top20.png` dan tidak disebut di ringkasan teks Top kata.
6. **Artefak `.clip()` & Sumbu Waktu:** Lonjakan buatan di bin `60` pada histogram zoom `eda_panjang.png`, serta sumbu bulan non-kontinu pada `eda_waktu.png`.
7. **Dependensi Lokal:** `Sastrawi` dan `wordcloud` belum terpasang di Python lokal (hanya terpasang saat `!pip install` di notebook).

#### Passed
- Seluruh 10 klaim statistik/output utama Claude terverifikasi akurat terhadap `data/data_label.csv`.
- Seluruh `7/7` cell kode notebook berjalan tanpa error pada lingkungan bersih dengan dependensi terpasang.
- Ke-7 file visualisasi tersedia, sesuai data, dan informatif.
- Tidak ada path absolut Windows di notebook; siap diadaptasi ke Colab.
- `KARTU_PROYEK.md` konsisten dengan kondisi file aktual dan mencatat keterbatasan pelabelan secara jujur.

---

### J. Rekomendasi Perbaikan (Urutan Prioritas)

1. **[Prioritas 1 — Validitas Data]:** Lakukan pelabelan ulang independen oleh minimal 2 anggota kelompok pada sampel acak terstratifikasi `>=100` baris (tanpa melihat label awal), lalu hitung *Cohen's Kappa* dan catat di laporan.
2. **[Prioritas 2 — Metodologi IndoBERT]:** Perbarui narasi di Cell 8, Cell 15, dan `KARTU_PROYEK.md` agar mengacu pada panjang token subword `indobenchmark/indobert-base-p1` (`47` >64 token, `9` >128 token, maks `252`), serta jadikan `max_length` sebagai parameter yang diuji di Langkah 5.
3. **[Prioritas 3 — Reproduksibilitas Notebook]:** Pada Cell 1, gunakan `os.makedirs('fig', exist_ok=True)` agar folder `fig/` selalu terbuat otomatis (termasuk di Colab), dan tambahkan `'data_label.csv'` ke daftar kandidat `PATH`.
4. **[Prioritas 4 — Kualitas Visual & EDA]:** Set `collocations=False` (atau `normalize_plurals=False`) pada `WordCloud` agar `gratis` tidak terpotong menjadi `grati`; tambahkan `sama, jadi, buat, banyak, mau` ke stopword EDA; beri catatan/perbaikan pada histogram zoom tanpa `.clip()` agar tidak muncul spike buatan di angka `60`.

---

### K. Kesimpulan Akhir

**Keputusan: PASS WITH MINOR ISSUES**

Pekerjaan EDA Langkah 3 oleh Claude **layak dan valid sebagai dasar untuk melanjutkan ke Langkah 4 (Preprocessing & ML Klasik)**, karena seluruh angka statistik, integritas dataset (`1.300` baris, `0` kosong, `0` duplikat), dan ke-7 visualisasi sesuai dengan data aktual serta dapat direproduksi tanpa error. Sebelum laporan akhir dikumpulkan, 2 poin metodologis (*Cohen's Kappa* antar-anotator manusia dan perbaikan justifikasi subword token IndoBERT) serta perbaikan kecil pada notebook sebaiknya diselesaikan.

---

### L. Log Revisi Pasca-Audit (2026-11-27)

Seluruh laporan audit awal (Bagian A s.d. K di atas) dipertahankan apa adanya sebagai rekam jejak historis. Berikut adalah rincian revisi teknis, metodologis, dan persiapan validasi manusia yang telah diterapkan sebelum masuk ke Langkah 4:

#### 1. Perbaikan Temuan Minor pada Notebook & Visualisasi (`notebook/UAS_TextMining.ipynb` & `notebook/fig/`)
- **Pembuatan Folder `fig/` Otomatis:** Cell 1 diperbarui menggunakan `FIG = 'fig'; os.makedirs(FIG, exist_ok=True)` sehingga eksekusi lokal maupun Google Colab selalu membuat direktori output gambar secara otomatis.
- **Robustness Pembacaan Dataset:** Cell 1 memeriksa 5 kandidat lokasi (`../data/data_label.csv`, `data/data_label.csv`, `data_label.csv`, `/content/data_label.csv`, `/content/data/data_label.csv`) dengan pesan `FileNotFoundError` eksplisit jika file belum tersedia.
- **Pemeriksaan Duplikasi Menyeluruh:** Cell 3 kini memverifikasi duplikasi `id` (`0`), duplikasi `teks` eksak (`0`), dan duplikasi `teks` *case-insensitive* (`0`), beserta distribusi `platform` dan `topik`.
- **Penghapusan Artefak `.clip()` (`eda_panjang.png`):** Histogram zoom kini memfilter subset asli `n_kata <= 60` (`n = 1.267`; `97,5%` data) sehingga lonjakan semu di angka `60` hilang; boxplot menggunakan distribusi asli tanpa `.clip()` dengan batas pandang sumbu Y `0–105` (serta keterangan `11` data ekstrem `>100` kata).
- **Sumbu Waktu Bulanan Kontinu (`eda_waktu.png`):** Menggunakan `pd.period_range('2024-03', '2026-11', freq='M')` (`33` bulan kalender: `22` bulan berdata dan `11` bulan bernilai `0`) agar skala waktu kronologis seragam.
- **Perbaikan Stopword & WordCloud (`eda_top20.png`, `eda_top_per_label.png`, `eda_wc_all.png`, `eda_wc_label.png`):** Kata fungsi umum (`sama, jadi, buat, banyak, mau, kalau, apa, pas, terus, malah`, dll.) ditambahkan ke stopword EDA sehingga kata bermakna seperti `orang`, `nasi`, dan `bergizi` naik ke Top 20. `WordCloud` dibangun melalui `generate_from_frequencies` dengan `collocations=False` dan `normalize_plurals=False`, sehingga artefak pemotongan `gratis` → `grati` dan bigram semu hilang sepenuhnya.
- **Konsistensi Label Grafik:** Seluruh 7 visualisasi telah memiliki judul, label sumbu X/Y, dan keterangan skala yang konsisten.

#### 2. Perbaikan Metodologi Tokenisasi IndoBERT
- Cell 8, Cell 9, Cell 16 pada notebook serta `KARTU_PROYEK.md` telah diperbarui menggunakan hasil tokenisasi *WordPiece* aktual `indobenchmark/indobert-base-p1`:
  - **Median:** `14` subword tokens | **Mean:** `19,67` subword tokens | **Maksimum:** `252` subword tokens.
  - **Melebihi ambang:** `47` komentar `> 64` token; `9` komentar `> 128` token (`0` komentar `> 256` token).
  - **Coverage `max_length=128`:** `99,31%` (`1.291 / 1.300` komentar).
- Klaim sepihak bahwa `128` pasti optimal telah dihapus dan diganti dengan **rencana eksperimen perbandingan `max_length=128` vs `max_length=256`** pada Langkah 5.

#### 3. Persiapan Paket Validasi Label Manusia (Blind Annotation)
- Dibuat paket validasi di `data/validasi_manusia/` untuk `100` sampel acak terstratifikasi (`60` Netral, `29` Negatif, `11` Positif; urutan diacak dan tanpa label AI):
  - `data/validasi_manusia/template_anotasi_100_sampel.csv` (`id, teks, label_anotator_1, label_anotator_2, catatan` — seluruh kolom anotator kosong).
  - `data/validasi_manusia/lembar_anotator_1.csv` & `lembar_anotator_2.csv` (lembar buta terpisah untuk Anotator 1 dan Anotator 2).
  - `data/validasi_manusia/hitung_kappa.py` (skrip perhitungan *Cohen's Kappa* dengan proteksi menolak eksekusi sebelum kedua anotator selesai mengisi 100 baris).
  - `data/validasi_manusia/PROSEDUR_VALIDASI_KAPPA.md` (panduan pelaksanaan *blind annotation* dan interpretasi Kappa).
- **Status Validasi Manusia:** **BELUM SELESAI** (menunggu pengisian independen oleh 2 anggota kelompok; *Cohen's Kappa* belum dihitung).

#### 4. Verifikasi Eksekusi Ulang & Integritas Dataset
- Eksekusi ulang penuh `notebook/UAS_TextMining.ipynb` dari kernel bersih (`nbclient`, `execution_count` `1` s.d. `7`) berhasil dengan **`0` error** dan memperbarui seluruh 7 file gambar di `notebook/fig/`.
- Hash SHA-256 `data/data_label.csv` tetap identik (`fa2bb73619caa1a97bc48956d611cf1e47f6a8b99880130627a2c789a6183c4e`), membuktikan tidak ada perubahan pada dataset maupun label final.
