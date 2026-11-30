# AUDIT INDEPENDEN LANGKAH 5 — Fine-Tuning IndoBERT (Audit Awal Pra-Eksekusi GPU)

Tanggal: 2026-11-27
Cakupan: audit implementasi dan validasi lokal. **Hasil eksperimen GPU belum ada**; bagian hasil sengaja dikosongkan dan harus diisi dari output notebook setelah dijalankan di Colab T4.

## 1. Status
| Item | Status |
|---|---|
| Implementasi notebook | Selesai |
| Validasi lokal | Selesai (CPU, model mini acak) |
| Eksperimen GPU E1–E5 | **Belum dijalankan** |
| Evaluasi test, paired bootstrap | **Belum dijalankan** |
| Cohen's Kappa | **Pending** (dua lembar anotasi independen belum diisi/dihitung) |

## 2. Integritas data (sebelum eksperimen)

Di dalam `notebook/Langkah_5_Fine_Tuning_IndoBERT.ipynb` (Cell 8), dictionary `SHA_TERKUNCI` mendefinisikan tepat **9 file** yang diperiksa oleh `cek_integritas('sebelum')` dan `cek_integritas('sesudah')`:

| No | File dalam `SHA_TERKUNCI` (Cell 8) | SHA-256 Terkunci | Status |
|---:|---|---|---|
| 1 | `data/data_label.csv` | `fa2bb73619caa1a97bc48956d611cf1e47f6a8b99880130627a2c789a6183c4e` | cocok `info_klasik.json`, tidak diubah |
| 2 | `data/split_ids.csv` | `c97111675dc01ebeba17116036c9e079cadeb3fa809641243fd72d45b9f83ebb` | cocok `info_klasik.json`, tidak diubah |
| 3 | `data/hasil_klasik.csv` | `86533c2a6954a187274ed4e24d1e42727fcfd8346a47dab7a75cd195ca246f63` | tidak diubah |
| 4 | `data/pred_klasik_uji.csv` | `f9f8f8e37de9ed8f0bc38f4bc47e0d5803938f97010319396be5707b739d045b` | tidak diubah |
| 5 | `data/salah_klasik_terbaik.csv` | `d64404649136b6cc192cc30573f8f263ae8eafd6eba161565525f46c1e7fe53a` | tidak diubah |
| 6 | `model/klasik_terbaik.pkl` | `194af20a6b080a589f2fbbee04689b7e2f033b5762c36e32ed8df84b7a631d62` | tidak diubah |
| 7 | `model/tfidf.pkl` | `0e46aaaec327bc60ff66bc4be41ec1d8ffc20e47c344f736e5c9fe3056e4cca4` | tidak diubah |
| 8 | `model/svm.pkl` | `6edfecdf459b2a96ea1e3132bc48196f433b501232f9216d30c1abf11e53667d` | tidak diubah |
| 9 | `model/info_klasik.json` | `ff5d2288d5653ffc1ea665329f6efe05b21408235f2e70e45619260556d21b34` | tidak diubah |

**File tambahan di luar `SHA_TERKUNCI` yang ikut diverifikasi oleh notebook (Cell 12):**
- `model/preprocess_klasik.py` (SHA-256: `142d62f105b9441426006c3eadcc12e7c23653cda9a0a4641107ca88864f20a1`): tidak termasuk dalam 9 entri `SHA_TERKUNCI` di Cell 8, melainkan diverifikasi keberadaannya (`FileNotFoundError` bila hilang) dan kesamaan kamus `SLANG`-nya terhadap `SLANG_P2` melalui parsing AST di Cell 12.
- `model/indobert/kamus_p2.json` (SHA-256 kanonik isi kamus: `896c56d1cbbcfa3b5f5f3c43348fa799e02e5120b5f5d4a0b43b104288eb3576`): dikunci dan diverifikasi melalui `assert PREP.kamus_sha256() == KAMUS_P2_SHA256` di Cell 12.

Verifikasi **sesudah implementasi** (pada komputer pengguna, 2026-11-27): seluruh **9 hash `SHA_TERKUNCI`** (serta hash `model/preprocess_klasik.py` dan `kamus_p2.json`) identik dengan nilai sebelum implementasi. Verifikasi **sesudah training** akan dilakukan otomatis oleh notebook (`integritas_sesudah.json`) dan harus dilaporkan setelah eksekusi Colab.

Distribusi dihitung ulang dari file asli: Pool 1.040 (303/627/110), Inner-Train 832 (242/502/88), Inner-Validation 208 (61/125/22), Test 260 (75/157/28) — sama persis dengan ekspektasi. Notebook menghentikan proses bila berbeda.

## 3. Temuan audit
| # | Temuan | Dampak | Penanganan |
|---|---|---|---|
| 1 | `pred_klasik_uji.csv` berisi prediksi **V0** untuk NB/LR/SVM; hanya kolom `TERBAIK` = LR V3. Prediksi SVM V3 tidak tersimpan. | Bootstrap vs SVM V3 tidak bisa dilakukan tanpa prediksi ini. | Dibangun ulang dari data latih (hiperparameter `info_klasik.json`); F1 uji identik 0,69746, 10.052 fitur. File baru, artefak Langkah 4 tidak disentuh. |
| 2 | Riset menyebut estimasi 15–22 dtk/run. | Belum terverifikasi. | Tidak dipakai; pilot run 1 epoch (len 128 & 256) mengukur waktu/memori aktual. |
| 3 | Instruksi menyebut dua path `pred_indobert_uji.csv`. | Ambigu. | Ditulis ke keduanya. |
| 4 | Alpha Focal Loss ambigu ("berbasis distribusi kelas"). | Dapat tumpang tindih dengan E4a. | Memakai bobot sqrt sesuai riset F.2, run terpisah dari E4a; dapat diubah lewat `CFG['focal_alpha']`. |
| 5 | Versi Transformers berubah besar (lokal 5.24.1: `eval_strategy`, `processing_class`, `warmup_steps` bisa berupa rasio). | Kode lama bisa gagal. | Argumen `TrainingArguments`/`Trainer` dipilih lewat introspeksi signature; `compute_loss(..., **kwargs)`. Diuji di 5.24.1; versi Colab dicatat saat eksekusi. |
| 6 | Positif Inner-Val 22, Test 28. | Macro F1 sangat berderau. | Multi-seed, SD, paired bootstrap; kesimpulan hanya dari CI. |

## 4. Pemeriksaan potensi kebocoran
- Inner-Train, Inner-Val, Test saling lepas dan gabungannya 1.300 (assert di notebook).
- Bobot kelas hanya dari `inner_tr['y']` (832); test tidak dipakai pada seleksi `max_length`, loss, epoch, maupun konfigurasi akhir.
- `konfigurasi_terpilih.json` dibekukan sebelum sel test; sel test menolak berjalan tanpa file itu dan sel seleksi menolak pemenang yang berbeda setelah pembekuan.
- Kamus P2 dikunci dengan SHA-256 (`896c56d1cbbcfa3b5f5f3c43348fa799e02e5120b5f5d4a0b43b104288eb3576`); kamus emoji disusun dari arti Unicode.
- Diagnostik tokenizer memakai Training Pool saja.
- Batasan yang diakui: split berbasis komentar tanpa `video_id` (risiko shortcut kosakata video); label awal oleh AI.

## 5. Validasi lokal (apa yang benar-benar diuji)
Sintaks sel & skema notebook; split & distribusi pada data asli; uji unit P1/P2 dan identitas `SLANG` dengan Langkah 4; label mapping; bobot balanced/sqrt; Focal Loss (γ=0 = CE, cocok hitung manual, stabil, backward); `compute_loss` pada Transformers 5.24.1; eksekusi penuh mode SMOKE tiga kali (bersih / resume / bobot hilang); seleksi dan tie-break sintetis; `macro_f1_np` = scikit-learn; reproduksi model tersimpan identik. Semua pada model BERT mini acak; skor smoke (≈ chance) **tidak** merepresentasikan IndoBERT.

## 6. Risiko yang tersisa sebelum GPU
1. Pengunduhan `indobert-base-p1` dan kompatibilitas tokenizer/bobot `.bin` dengan Transformers/PyTorch Colab belum diuji (tidak ada akses Hugging Face dari lingkungan pengembangan).
2. Jalur fp16/CUDA dan `pad_to_multiple_of=8` belum dijalankan.
3. Memori T4 untuk `max_length=256` batch 16 diperkirakan aman tetapi belum diukur (pilot akan mengukur).
4. Nondeterminisme GPU: angka dapat berbeda sedikit antar sesi.
5. Hash file harus cocok: unggah ke Drive apa adanya (jangan konversi akhir baris).

## 7. Bagian yang diisi setelah eksekusi Colab (JANGAN diisi manual dari ingatan)
- Versi library aktual: `data/hasil_indobert/versi_library.json`
- Hasil per-run dan per-eksperimen: `hasil_validasi.csv`, `hasil_eksperimen.csv`
- Keputusan `max_length`/loss: `keputusan_tahap.json`; konfigurasi beku: `konfigurasi_terpilih.json`
- Hasil test: `hasil_test.csv`; bootstrap: `bootstrap_comparison.json`; kesimpulan otomatis: `kesimpulan_otomatis.json`
- Durasi/GPU aktual: `pilot_waktu.json`, `ringkasan_eksekusi.json`
- Integritas sesudah training: `integritas_sesudah.json`
- Perbandingan dengan baseline klasik (LR V3 0,6962; SVM V3 0,6975) dilaporkan apa adanya, termasuk bila IndoBERT lebih rendah.


---

## 8. Revisi Perbaikan Audit Teknis Pra-Pilot Colab T4 (2026-11-27)

Bagian ini mendokumentasikan hasil *corrective maintenance* terarah sebelum eksekusi pilot E1 di Google Colab GPU T4. Rancangan eksperimen `E1–E5`, model utama `indobenchmark/indobert-base-p1`, pembagian data (`1.040 / 832 / 208 / 260`), tiga seed (`[42, 100, 2026]`), serta seluruh file Langkah 4 **tidak diubah sama sekali**.

### 8.1 Temuan Audit Teknis yang Diperbaiki

| Kode | Temuan Audit | Perbaikan yang Diterapkan | Lokasi Perubahan | Status |
|---|---|---|---|---|
| **2A** | **Pengaman GPU masih sebatas peringatan** (eksekusi resmi berpotensi lanjut di CPU); belum ada pemeriksaan penempatan device eksplisit. | Cell 2 kini menampilkan nama GPU, versi CUDA/cuDNN, dan status *mixed precision*, serta melempar `RuntimeError` tegas apabila `not GPU_OK and not SMOKE` (mengarahkan ke `Runtime > Change runtime type > T4 GPU`). Mode `UAS_SMOKE=1` tetap diizinkan di CPU. Ditambahkan fungsi `pastikan_device_sesuai(model, batch_tensors)` pada Cell 18 & Cell 20 untuk memverifikasi model dan tensor benar-benar berada di `cuda`/`cpu` yang sesuai. | `Langkah_5_Fine_Tuning_IndoBERT.ipynb` (Cell 2, Cell 18, Cell 20) | **SELESAI & TERUJI** |
| **2B** | **`cek_integritas()` mengizinkan file hilang** dicatat sebagai `tidak_tersedia_di_runtime` tanpa menghentikan proses; pemeriksaan `preprocess_klasik.py` di Cell 12 masih opsional. | `cek_integritas()` kini memisahkan pelacakan `HILANG` dan `HASH_BERBEDA`; kehilangan satu pun dari 9 file pada `SHA_TERKUNCI` atau ketidakcocokan SHA-256 langsung melempar `RuntimeError` pada tahap `sebelum` maupun `sesudah` tanpa membuat ulang file otomatis. `cari_proyek()` (Cell 4) memastikan keberadaan `data_label.csv` + `split_ids.csv` di Drive/lokal, dan Cell 12 mewajibkan `model/preprocess_klasik.py` tersedia. | `Langkah_5_Fine_Tuning_IndoBERT.ipynb` (Cell 4, Cell 7, Cell 8, Cell 12) | **SELESAI & TERUJI** |
| **2C** | **Fallback `warmup_steps` memakai float `warmup_ratio`** (`kw['warmup_steps'] = CFG['warmup_ratio']`), berisiko konflik tipe/konfigurasi lintas versi Transformers. | Ditambahkan `hitung_warmup_steps(total_training_steps, warmup_ratio) = int(total_training_steps * warmup_ratio)` yang dihitung dari `ceil(n_train / (batch_train * n_gpu)) * epochs`. Jika `'warmup_ratio' in _TA_PARAMS` dipakai `warmup_ratio` (float); jika harus fallback ke `'warmup_steps'` (seperti pada `transformers 5.24.1`), dipakai integer langkah hasil rumus tersebut, dan dijamin hanya salah satu parameter yang dikirim. | `Langkah_5_Fine_Tuning_IndoBERT.ipynb` (Cell 18, Cell 20) | **SELESAI & TERUJI** |
| **2D** | **Dokumentasi & penamaan *Paired Bootstrap* perlu dipertegas** (formula/keterbatasan *p-value*, larangan menyebut rerata 3 seed sebagai ensemble). | Dipertahankan `5.000` resampel berpasangan pada `260` ID test yang sama dengan hitung ulang matriks kebingungan 3×3 per resampel (`macro_f1_np`). Tabel dan `bootstrap_comparison.json` melaporkan `f1_A`, `f1_B`, `selisih_F1_A_minus_B`, `CI95_bawah`, `CI95_atas` (persentil 2,5% & 97,5%), formula eksplisit `min(1, 2*min(P(Δ*<=0), P(Δ*>=0)))` beserta keterbatasannya (aproksimasi ekor persentil, resolusi `2/B = 0,0004`, hanya variasi sampel test), aturan ketat tidak mengklaim signifikan bila CI95 memuat `0`, serta penegasan bahwa `IndoBERT_mean3seed` adalah rata-rata aritmetika skor 3 seed terpisah (**bukan** ensemble). | `Langkah_5_Fine_Tuning_IndoBERT.ipynb` (Cell 33, Cell 34, Cell 40) | **SELESAI & TERUJI** |
| **2E** | **Audit `notebook/rebuild_baseline_svm_v3.py`** belum terdokumentasi rinci. | Diaudit baris demi baris dan diverifikasi terhadap `model/tfidf.pkl` + `model/svm.pkl` Langkah 4 (lihat Subbagian 8.2 di bawah); parameter `token_pattern=r'\S+'`, `lowercase=False`, `max_iter=20000`, pemuatan *read-only* `stem_cache.json`, dan dukungan `--out` path absolut diselaraskan pada skrip tanpa menyentuh artefak Langkah 4. | `notebook/rebuild_baseline_svm_v3.py` | **SELESAI & TERUJI** |

### 8.2 Hasil Audit Mendalam `notebook/rebuild_baseline_svm_v3.py`

1. **Bebas Kebocoran Data (*Train-Only Fitting*):** `vec.fit_transform(X_tr)` dan `clf.fit(A, tr['label'])` dieksekusi murni pada `1.040` baris `split == 'train'`. Data uji (`260` baris) hanya melewati `vec.transform(X_te)` dan `clf.predict(...)`.
2. **Kesesuaian Preprocessing & Hiperparameter:** Membaca langsung `opsi_preprocess` (`{'norm': True, 'negasi': True, 'emoji': False, 'stem': True}`) dan `hyperparameter` (`C=1, min_df=1, ngram_range=[1, 2]`) dari `model/info_klasik.json`. Catatan audit minor pada versi sebelumnya: argumen eksplisit `token_pattern=r'\S+'`, `lowercase=False`, dan `max_iter=20000` belum ditulis (mengandalkan default scikit-learn) serta `--out` belum mendukung path absolut Windows; keduanya telah diselaraskan pada `rebuild_baseline_svm_v3.py` tanpa mengubah artefak Langkah 4.
3. **Bukti Identitas Kosakata, ID, Urutan Kelas & Prediksi (Bukan Sekadar Skor F1):**
   - Kesamaan himpunan & indeks `vec.vocabulary_` terhadap `model/tfidf.pkl.vocabulary_`: **`True` (`10.052` fitur identik)**.
   - Kesamaan urutan `id` dan `label` terhadap subset `test` pada `data/split_ids.csv`: **`True` (`260` ID identik)**.
   - Urutan kelas `LinearSVC`: `['Negatif', 'Netral', 'Positif']` (konsisten dengan `LABELS` Langkah 4 & Langkah 5).
   - Kecocokan prediksi baris-demi-baris antara `data/hasil_indobert/baseline_pred_svm_v3_uji.csv` dan inferensi langsung `model/svm.pkl.predict(model/tfidf.pkl.transform(X_te))`: **`260 / 260` baris identik (`100,0%`)**, dengan Macro F1 **`0,6974602585513701`**.

### 8.3 Hasil Pengujian Pasca-Perbaikan (Lingkungan Lokal CPU: Python 3.12, PyTorch `2.15.0+cpu`, Transformers `5.24.1`)

- **A. Static Validation:** Seluruh `21` sel kode (`42` total sel) lolos `ast.parse`, `compile()`, dan `nbformat.validate()`. Seluruh `25` kunci `CFG[...]` terdefinisi lengkap (`0` variabel `CFG` tak terdefinisi).
- **B. Preprocessing:** Unit test `P1` dan `P2` lulus; negasi tetap utuh (`"Mbg kita gak beracun"` $\to$ `"mbg kita tidak beracun"`), konversi emoji berjalan, dan hash `kamus_p2.json` tetap terkunci (`896c56d1cbbcfa3b5f5f3c43348fa799e02e5120b5f5d4a0b43b104288eb3576`).
- **C. Loss & Warmup:** Keempat fungsi loss (`ce`, `wce_balanced`, `wce_sqrt`, `focal`) menghasilkan nilai *finite* dan gradien valid; fallback `warmup_steps` teruji langsung pada `transformers 5.24.1` (menghasilkan integer `26` step untuk `832` sampel, batch `16`, `5` epoch, rasio `0,1`).
- **D. Data Integrity & Negative Guards:**
  - Pengaman GPU diuji pada CPU dengan `UAS_SMOKE=0` $\to$ terbukti menghentikan proses dengan `RuntimeError`.
  - `cek_integritas()` diuji dengan simulasi file hilang dan simulasi modifikasi 1 file (`info_klasik.json`) $\to$ keduanya terbukti menghentikan proses dengan `RuntimeError` yang menyebutkan nama file bermasalah.
  - Seluruh **9 file** dalam `SHA_TERKUNCI` (Cell 8) terverifikasi **100% cocok SHA-256** sebelum dan sesudah pengujian. Selain itu, 1 file referensi kamus Langkah 4 di luar `SHA_TERKUNCI` (`model/preprocess_klasik.py`, diverifikasi lewat AST di Cell 12) juga terverifikasi tidak berubah (`142d62f105b94414...`).
- **E. Paired Bootstrap:** Diuji pada data dummy (`macro_f1_np` cocok dengan `sklearn.metrics.f1_score` hingga `< 1e-12`, selisih model identik menghasilkan CI `[0, 0]`, dan model lebih unggul menghasilkan CI positif).
- **F. End-to-End Smoke Test (2× Run dengan Model BERT Mini Dummy di Folder Sementara):**
  - *Run 1 (Clean)*: Seluruh 42 sel dieksekusi dari awal sampai akhir dengan **`0` error**; file checkpoint, prediksi, grafik, `bootstrap_comparison.json`, `integritas_sebelum.json`, dan `integritas_sesudah.json` terbentuk lengkap di direktori sementara tanpa mengotori folder proyek.
  - *Run 2 (Resume)*: Seluruh run `E1–E5` yang sudah tercatat dilewati otomatis (`[lewati] E1_s42 ...`) dan evaluasi akhir berjalan konsisten.
  - *(Catatan tegas: hasil numerik smoke test berasal dari model BERT 2-layer acak pada CPU dan **bukan** hasil training IndoBERT asli.)*

### 8.4 Panduan & Verifikasi Protokol Pilot E1 di Google Colab T4

1. **Pemeriksaan GPU & Mixed Precision (Cell 2 & Cell 18/20):**
   - Pastikan runtime Google Colab disetel ke **Runtime > Change runtime type > Hardware accelerator: T4 GPU** (`UAS_SMOKE` tidak diaktifkan / bernilai `'0'`).
   - Cell 2 memverifikasi `torch.cuda.is_available() == True`, mencetak nama GPU (`Tesla T4`), versi CUDA & cuDNN, serta mengaktifkan `USE_FP16 = True` (`CUDA AMP float16`). Bila GPU tidak aktif, Cell 2 menghentikan eksekusi dengan `RuntimeError`.
   - Fungsi `pastikan_device_sesuai()` memverifikasi model dan batch tensor benar-benar berada pada `cuda`.
2. **Pemeriksaan Integritas File & Mount Google Drive (Cell 4, Cell 8, Cell 12, Cell 38):**
   - Folder proyek `UAS` diunggah utuh ke Google Drive (`MyDrive/Teks Mining/UAS` atau `MyDrive/UAS`) tanpa mengubah isi maupun akhir baris CSV.
   - Cell 8 menjalankan `cek_integritas('sebelum')` untuk memverifikasi keberadaan dan hash SHA-256 ke-**9 file** dalam `SHA_TERKUNCI` (dan Cell 38 menjalankan `cek_integritas('sesudah')` setelah seluruh proses selesai). Cell 12 memverifikasi `model/preprocess_klasik.py` (AST `SLANG`) dan hash `model/indobert/kamus_p2.json`.
3. **Dependensi (Cell 2):**
   - Memeriksa dan memasang otomatis paket yang belum tersedia (`transformers`, `accelerate`, `datasets`, `scikit-learn`, `pandas`, `matplotlib`), lalu mencatat versi aktual ke `data/hasil_indobert/versi_library.json`.
4. **Penyimpanan Checkpoint & Lokasi Output (Cell 4, Cell 20, Cell 38):**
   - **Checkpoint sementara per-run:** Disimpan di disk lokal VM Colab (`/content/ckpt_indobert/<key>`) agar penulisan bobot cepat dan tidak memenuhi kuota Google Drive; direktori sementara `_trainer_tmp` dihapus otomatis di blok `finally` disertai `gc.collect()` dan `torch.cuda.empty_cache()`.
   - **Progres & Output Permanen di Google Drive (`ROOT`):**
     - `data/hasil_indobert/pilot/pilot_PILOT_L128_s42.json` & `pilot_PILOT_L256_s42.json` serta `data/hasil_indobert/pilot_waktu.json` (pengukuran durasi per-epoch & puncak VRAM GPU aktual dari pilot 1 epoch; `simpan_bobot=False` dan tidak dipakai untuk seleksi model).
     - `data/hasil_indobert/runs/<EID>_s<seed>.json` & `val_pred/<EID>_s<seed>.csv` (hasil per-run untuk mekanisme *resume* otomatis bila sesi Colab terputus).
     - `data/hasil_indobert/{integritas_sebelum.json, integritas_sesudah.json, keputusan_tahap.json, konfigurasi_terpilih.json, hasil_validasi.csv, hasil_eksperimen.csv, hasil_test.csv, bootstrap_comparison.json, ringkasan_eksekusi.json, kesimpulan_otomatis.json}`.
     - `data/pred_indobert_uji.csv` dan salinannya `data/hasil_indobert/pred_indobert_uji.csv` (prediksi uji seed utama 42).
     - `model/indobert/` (menyimpan bobot model konfigurasi terpilih seed utama 42, tokenizer, `preprocess_indobert.py`, `kamus_p2.json`, dan `konfigurasi_indobert.json`).
     - `notebook/fig/indobert/*.png` (6 visualisasi validasi, test, dan *paired bootstrap*).
5. **Jaminan Tidak Mengubah Rancangan Eksperimen:**
   - Pilot (`jalankan_pilot()` di Cell 20) maupun eksekusi `E1` mempertahankan 100% rancangan `E1–E5`, model `indobenchmark/indobert-base-p1`, pembagian data (`1.040` Pool / `832` Inner-Train / `208` Inner-Val / `260` Test), 3 seed (`[42, 100, 2026]`), serta seluruh berkas Langkah 1–4.

### 8.5 Temuan yang Belum Terselesaikan & Kesiapan Pilot Colab T4

- **Belum Terselesaikan (Menunggu Eksekusi Aktual):**
  1. Validasi pengunduhan bobot penuh `indobenchmark/indobert-base-p1`, eksekusi nyata CUDA/AMP `fp16=True`, serta pengukuran aktual VRAM & durasi pada GPU NVIDIA Tesla T4 di Google Colab **belum dijalankan**.
  2. Validasi independen dua anotator manusia (`data/validasi_manusia/`) dan perhitungan *Cohen's Kappa* masih berstatus **pending**.
- **Status Kesiapan Pilot E1 di Google Colab T4:** **PASS (SIAP UNTUK PILOT COLAB T4 — TRAINING GPU BELUM DIJALANKAN)**.
