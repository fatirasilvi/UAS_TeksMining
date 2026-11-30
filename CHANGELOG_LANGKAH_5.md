# CHANGELOG LANGKAH 5 — Fine-Tuning IndoBERT

Tanggal implementasi: 2026-11-27

## Status (dibedakan tegas)

| Tingkat | Status |
|---|---|
| Implementasi notebook | **SELESAI** |
| Validasi lokal (CPU, model BERT mini acak, tanpa GPU/Hugging Face) | **SELESAI** — hanya membuktikan kode berjalan, **bukan** kualitas model |
| Eksperimen GPU Colab T4 (E1–E5 × 3 seed, evaluasi test, bootstrap) | **BELUM DIJALANKAN** |
| Langkah 5 secara keseluruhan | **BELUM SELESAI** sampai notebook dijalankan di Colab T4 |

Tidak ada metrik IndoBERT, durasi training, atau hasil bootstrap yang dilaporkan di dokumen ini karena belum ada eksekusi GPU.

## File dibuat

| File | Keterangan |
|---|---|
| `notebook/Langkah_5_Fine_Tuning_IndoBERT.ipynb` | Notebook 20 bagian (42 sel, tanpa output tersimpan). SHA-256 `44921d95d7d776208776116924138e049a9f847f92d6f965e9d52eb637b85ac3` |
| `notebook/rebuild_baseline_svm_v3.py` | Membangun ulang prediksi uji LinearSVC V3 (hanya membaca artefak Langkah 4) |
| `data/hasil_indobert/baseline_pred_svm_v3_uji.csv` (+ `.meta.json`) | Prediksi uji SVM V3, F1 identik 0,69746 dengan `hasil_klasik.csv` |
| `model/indobert/preprocess_indobert.py` | Modul preprocessing P1/P2 mandiri (juga ditulis ulang oleh notebook dari sumber yang sama) |
| `model/indobert/kamus_p2.json` | Kamus P2 terkunci, SHA-256 isi `896c56d1cbbcfa3b5f5f3c43348fa799e02e5120b5f5d4a0b43b104288eb3576` |
| `CHANGELOG_LANGKAH_5.md`, `AUDIT_INDEPENDEN_LANGKAH_5.md` | Dokumen ini dan audit awal |
| Folder kosong: `data/hasil_indobert/`, `model/indobert/`, `notebook/fig/indobert/` | Terisi saat notebook dijalankan |

## File diubah
- `KARTU_PROYEK.md` — hanya baris progres Langkah 5 dan ringkasan hasil (status jujur: implementasi siap, GPU belum).

## File TIDAK diubah (hash diverifikasi sesudah implementasi)
- **9 file dalam `SHA_TERKUNCI` (Cell 8 notebook, diperiksa otomatis oleh `cek_integritas()`):**
  `data/data_label.csv`, `data/split_ids.csv`, `data/hasil_klasik.csv`, `data/pred_klasik_uji.csv`, `data/salah_klasik_terbaik.csv`, `model/klasik_terbaik.pkl`, `model/tfidf.pkl`, `model/svm.pkl`, `model/info_klasik.json`.
- **1 file modul Langkah 4 di luar `SHA_TERKUNCI` (diperiksa keberadaannya dan kesamaan kamus `SLANG`-nya melalui AST di Cell 12):**
  `model/preprocess_klasik.py` (SHA-256: `142d62f105b9441426006c3eadcc12e7c23653cda9a0a4641107ca88864f20a1`).

## Keputusan implementasi
1. **Baseline SVM V3 harus dibangun ulang.** `data/pred_klasik_uji.csv` hanya memuat prediksi V0 untuk NB/LR/SVM (F1 0,6641/0,6789/0,6775) plus kolom `pred_TERBAIK_Logistic_Regression` (LR V3, F1 0,6962). Prediksi LinearSVC V3 (0,6975) tidak tersimpan. `rebuild_baseline_svm_v3.py` melatih ulang dari 1.040 data latih dengan hiperparameter dari `info_klasik.json`; hasilnya identik (F1 0,69746; 10.052 fitur). Skrip menolak menulis bila tidak identik.
2. **Alpha Focal Loss (E4b)** = bobot akar-kuadrat Inner-Train, sesuai `RESEARCH_GITHUB_OPTIMIZATION.md` F.2. E4a dan E4b tetap run terpisah. Opsi lain (`balanced` / tanpa alpha) tersedia lewat `CFG['focal_alpha']`.
3. **Scheduler `linear`** dipilih (konsisten untuk semua run).
4. **Emoji P1**: dihapus bila tidak ada di vocab tokenizer (praktis semua emoji menurut diagnostik riset). **Emoji P2**: dipetakan ke kata emosi lewat kamus dari arti Unicode, bukan dari label/test; emoji non-emosi dihapus; emoji identik berurutan diringkas.
5. **Negasi P2**: bentuk informal dibakukan (`gak/nggak/ga → tidak`, `blm → belum`), bukan dihapus; kamus = salinan `SLANG` Langkah 4 (identik, diperiksa via AST).
6. **Bobot per-run** disimpan di disk lokal Colab (`/content/ckpt_indobert`), progres JSON di Drive. Bila sesi putus dan bobot hilang, run yang dibutuhkan untuk test dilatih ulang dengan konfigurasi beku dan dicatat.
7. `pred_indobert_uji.csv` ditulis ke **dua lokasi** karena instruksi menyebut dua path: `data/pred_indobert_uji.csv` dan `data/hasil_indobert/pred_indobert_uji.csv` (isi sama).
8. SD antar-seed memakai `ddof=1`. Tie-break seleksi: rerata F1 → SD kecil → urutan E1..E5.
9. E6 (IndoBERTweet) tidak dikerjakan.

## Validasi lokal yang dijalankan
- Sintaks seluruh sel kode (`ast.parse`) dan skema notebook (`nbformat.validate`).
- Split nyata: Pool 1.040 / Inner-Train 832 / Inner-Val 208 / Test 260, distribusi persis sesuai ekspektasi (242/502/88, 61/125/22, 75/157/28).
- Uji unit preprocessing P1/P2; `SLANG_P2` identik dengan Langkah 4.
- Label mapping (`Negatif=0, Netral=1, Positif=2`).
- Bobot balanced = `[1,1460; 0,5525; 3,1515]`; sqrt = `[0,8948; 0,6213; 1,4839]` (rerata 1); Focal γ=0 = CE; Focal cocok hitungan manual; backward finite.
- `compute_loss` pada Transformers 5.24.1 (model BERT mini).
- Eksekusi penuh notebook mode SMOKE (CPU, model mini acak, subset 72/24/30): tiga kali — bersih, resume (semua run dilewati), dan jalur latih-ulang bobot hilang. Angka hasil smoke tidak bermakna dan tidak disimpan di proyek (ditulis ke folder sementara).
- Logika seleksi/tie-break (data sintetis) dan `macro_f1_np` vs scikit-learn.

## Belum divalidasi (hanya mungkin di Colab)
Unduh `indobenchmark/indobert-base-p1` nyata, jalur fp16/CUDA, memori T4 pada `max_length=256`, durasi sebenarnya, perilaku versi Transformers Colab saat ini.


---

## Revisi Corrective Maintenance Pra-Pilot Colab T4 (2026-11-27)

### Ringkasan Perubahan
Perbaikan terarah berdasarkan audit independen tanpa mengubah rancangan eksperimen `E1–E5`, hiperparameter, pembagian data, maupun artefak Langkah 4:

1. **`notebook/Langkah_5_Fine_Tuning_IndoBERT.ipynb`** (SHA-256 terbaru: `5b7797740d441d5041fa74e1a1e72f98e10801cb9790910b898ca0e9557ace23`):
   - **Cell 2 (Pengaman GPU Keras):** Menambahkan pemeriksaan `if not GPU_OK and not SMOKE: raise RuntimeError(...)` dengan instruksi memilih *Runtime > Change runtime type > T4 GPU*, serta menampilkan detail GPU, CUDA/cuDNN, dan status *mixed precision* (`fp16`). Mode `UAS_SMOKE=1` tetap berjalan di CPU.
   - **Cell 4, 7, 8, 12 (Integritas Ketat):** Memperbarui `cek_integritas()` agar setiap file hilang atau ketidakcocokan hash pada ke-9 file `SHA_TERKUNCI` langsung melempar `RuntimeError` (baik pada tahap `sebelum` maupun `sesudah` training) tanpa membuat ulang file otomatis; memperketat `cari_proyek()` dan pemeriksaan keberadaan `model/preprocess_klasik.py`.
   - **Cell 18 & 20 (Perbaikan Fallback `warmup_steps` & Verifikasi Device):** Menambahkan `hitung_warmup_steps(total_training_steps, warmup_ratio) = int(total_training_steps * warmup_ratio)` ketika `warmup_ratio` tidak tersedia pada signature `TrainingArguments` (teruji pada `transformers 5.24.1`), menjamin hanya satu parameter warmup yang dikirim, serta menambahkan fungsi `pastikan_device_sesuai()` untuk memverifikasi penempatan model dan tensor pada device target.
   - **Cell 33, 34, 40 (Klarifikasi *Paired Bootstrap*):** Memperjelas pelaporan `f1_A`, `f1_B`, `selisih_F1_A_minus_B`, `CI95_bawah`, `CI95_atas` (persentil 2,5% & 97,5%), mendokumentasikan rumus dan keterbatasan *p-value* aproksimasi dua sisi, menegakkan penamaan `IndoBERT_seed42`, `IndoBERT_mean3seed`, `LR_V3`, `SVM_V3`, serta menegaskan bahwa `IndoBERT_mean3seed` adalah rata-rata skor tiga seed terpisah (bukan model ensemble).
2. **`notebook/rebuild_baseline_svm_v3.py`**:
   - Menyelaraskan argumen eksplisit `TfidfVectorizer(token_pattern=r'\S+', lowercase=False, ...)` dan `LinearSVC(..., max_iter=20000)` dengan kode Langkah 4, memuat `stem_cache.json` secara *read-only*, serta memperbaiki penanganan argumen `--out` untuk path absolut maupun relatif. Terverifikasi menghasilkan `260/260` prediksi dan `10.052` fitur yang identik 100% dengan `model/tfidf.pkl` + `model/svm.pkl` (`Macro F1 = 0,697460`).

### File yang TIDAK Diubah (Terverifikasi SHA-256)
- **9 file dalam `SHA_TERKUNCI` (Cell 8 notebook):** `data/data_label.csv`, `data/split_ids.csv`, `data/hasil_klasik.csv`, `data/pred_klasik_uji.csv`, `data/salah_klasik_terbaik.csv`, `model/klasik_terbaik.pkl`, `model/tfidf.pkl`, `model/svm.pkl`, dan `model/info_klasik.json` tetap utuh 100%.
- **File referensi di luar `SHA_TERKUNCI`:** `model/preprocess_klasik.py` (diverifikasi lewat AST di Cell 12; SHA-256 `142d62f105b9441426006c3eadcc12e7c23653cda9a0a4641107ca88864f20a1`), `model/indobert/preprocess_indobert.py`, dan `model/indobert/kamus_p2.json` (SHA-256 isi `896c56d1cbbcfa3b5f5f3c43348fa799e02e5120b5f5d4a0b43b104288eb3576`) tetap utuh 100%.
- `KARTU_PROYEK.md` tidak diubah karena status Langkah 5 sudah tepat (`[~]` implementasi siap, training GPU belum dijalankan).
