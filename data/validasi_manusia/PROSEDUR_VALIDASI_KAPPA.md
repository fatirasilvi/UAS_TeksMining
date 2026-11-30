# Prosedur Validasi Label Manusia & Perhitungan Cohen's Kappa

Dokumen ini mengatur tata cara validasi manual secara buta (*blind independent annotation*) untuk menguji reliabilitas pelabelan pada `data/data_label.csv`.

## 1. File yang Disediakan

Di dalam folder `data/validasi_manusia/`:
1. `template_anotasi_100_sampel.csv` — Template utama berisi `100` komentar yang dipilih secara acak terstratifikasi (`60` Netral, `29` Negatif, `11` Positif; urutan telah diacak dan **label asli disembunyikan**). Kolom:
   - `id`: ID komentar sesuai `data_label.csv`.
   - `teks`: Teks komentar asli tanpa perubahan.
   - `label_anotator_1`: Kosong (diisi Anotator 1).
   - `label_anotator_2`: Kosong (diisi Anotator 2).
   - `catatan`: Kosong (catatan/alasan untuk komentar ambigu atau sarkasme).
2. `lembar_anotator_1.csv` — Lembar kerja terpisah khusus **Anotator 1** (`id, teks, label_anotator_1, catatan_anotator_1`).
3. `lembar_anotator_2.csv` — Lembar kerja terpisah khusus **Anotator 2** (`id, teks, label_anotator_2, catatan_anotator_2`).
4. `hitung_kappa.py` — Skrip penggabungan hasil dan perhitungan *Cohen's Kappa*.

---

## 2. Aturan Pelaksanaan (Blind Annotation)

1. **Baca pedoman terlebih dahulu:** Kedua anotator wajib membaca `data/PEDOMAN_LABEL.md` sebelum mulai melabeli.
2. **Kerjakan secara terpisah:**
   - **Anggota 1** hanya membuka dan mengisi `lembar_anotator_1.csv`.
   - **Anggota 2** hanya membuka dan mengisi `lembar_anotator_2.csv`.
3. **Dilarang melihat label referensi:** Selama proses pengisian, kedua anotator **tidak boleh** membuka `data/data_label.csv` dan **tidak boleh** mendiskusikan isi baris sampel satu sama lain.
4. **Pilihan nilai label (wajib persis salah satu):**
   - `Positif` — Mendukung kebijakan MBG.
   - `Negatif` — Menolak atau mengkritik kebijakan MBG (termasuk sindiran/sarkasme).
   - `Netral` — Informatif, cerita tanpa sikap, permintaan menu, atau komentar di luar kebijakan.
5. **Kolom catatan:** Isi alasan singkat apabila menemukan kalimat sarkasme, multi-sikap, atau konteks tidak jelas.

---

## 3. Cara Menghitung Cohen's Kappa Setelah Selesai

Setelah kedua anotator mengisi seluruh 100 baris pada lembar masing-masing, jalankan perintah berikut dari root project (`D:\Teks Mining\UAS`):

```powershell
python data/validasi_manusia/hitung_kappa.py --gabung
```

*(Jika kedua anotator sudah menggabungkan hasilnya langsung ke `template_anotasi_100_sampel.csv`, cukup jalankan tanpa `--gabung`.)*

Skrip akan:
1. Memastikan tidak ada baris kosong atau salah ketik nama label.
2. Menghitung persentase kesepakatan dan nilai **Cohen's Kappa** antara Anotator 1 dan Anotator 2 (`A1 vs A2`).
3. Menampilkan matriks kesepakatan 3×3 serta perbandingan Kappa masing-masing anotator terhadap `data_label.csv`.
4. Menyimpan daftar baris yang berbeda pendapat ke `data/validasi_manusia/konflik_anotasi.csv` untuk didiskusikan bersama (konsensus).

---

## 4. Pedoman Interpretasi Cohen's Kappa (Landis & Koch, 1977)

| Rentang $\kappa$ | Tingkat Kesepakatan | Tindak Lanjut |
|---|---|---|
| `< 0,40` | Rendah – Cukup (*Poor – Fair*) | Perjelas `PEDOMAN_LABEL.md` dan lakukan audit ulang lebih luas. |
| `0,41 – 0,60` | Sedang (*Moderate*) | Diskusikan baris konflik di `konflik_anotasi.csv` dan perbaiki label yang keliru. |
| `0,61 – 0,80` | Kuat (*Substantial*) | Reliabilitas baik; layak dilaporkan sebagai validasi dataset di Bab Dataset. |
| `0,81 – 1,00` | Sangat Kuat (*Almost Perfect*) | Reliabilitas sangat tinggi; dokumentasikan langsung di laporan akhir. |
