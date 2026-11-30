# Changelog Pelabelan Dataset (`data/data_label.csv`)

- **Tanggal Finalisasi:** 2026-11-27
- **File Utama:** `data/data_label.csv`
- **File Backup Pra-Perubahan:** `data/data_label_backup.csv`
- **Total Baris:** 1.300 baris (tidak berubah)
- **Jumlah Perubahan Label:** 5 baris (kolom selain `label` dan isi `teks` tidak diubah)

---

## Ringkasan Distribusi Label

| Kategori | Sebelum Audit | Sesudah Finalisasi | Selisih | Persentase Akhir |
|---|---:|---:|---:|---:|
| Netral | 782 | 784 | +2 | 60,31% |
| Negatif | 377 | 378 | +1 | 29,08% |
| Positif | 141 | 138 | -3 | 10,62% |
| **Total** | **1.300** | **1.300** | **0** | **100,00%** |

---

## Daftar Perubahan Label

| ID | Tanggal | Label Awal | Label Akhir | Teks Komentar | Alasan Audit |
|---:|---|---|---|---|---|
| 191 | 2026-11-21 | `Positif` | `Netral` | `Mbg mas bahlil ganteng Buah apa yang paling manis buahlil` | Candaan/meme plesetan singkatan MBG tanpa sikap dukungan maupun penolakan terhadap kebijakan MBG (konsisten dengan ID 287 & 417). |
| 194 | 2026-08-19 | `Netral` | `Positif` | `Bang kenapa nasi nya warna ungu MBG itu dari siapa aku juga pernah makan MBG rasa nya enak 😊😊😊` | Mengandung testimoni positif secara eksplisit atas pengalaman mengonsumsi makanan MBG (`"rasa nya enak"`), konsisten dengan ID 392. |
| 205 | 2026-10-17 | `Positif` | `Negatif` | `Klo mbg 3 x sehari baru namanya mensejahterakan masyarakat😎` | Kalimat pengandaian bernada sindiran/kritik bahwa skema pelaksanaan MBG saat ini belum cukup mensejahterakan masyarakat (Aturan 1 `PEDOMAN_LABEL.md`). |
| 890 | 2026-01-15 | `Positif` | `Netral` | `Kakak-kakak terimakasih yaaa🥰🤭😍🎉` | Pemeriksaan video sumber (`HL1oxgSo568`, channel `BojaTube`, judul *“Menolak Makan MBG, Setelah Dengar Penjelasan Guru Semua Siswa Terdiam”*) dan thread komentar via YouTube Data API v3 menunjukkan komentar ditulis oleh penonton (`@RaisyhaKunevitasari`) dan dibalas `"Sama sama 😇😇"` oleh kreator konten (`@BojaTube10`), sementara isi cerita di video membahas bapak petugas masak MBG. Karena ucapan terima kasih ke "kakak-kakak" mengarah ke kreator/penonton dan tidak merujuk jelas pada pelaksana maupun kebijakan MBG, label ditetapkan menjadi `Netral`. |
| 1272 | 2026-03-17 | `Positif` | `Netral` | `mantepjiwa kang lagu mbgnya` | Pujian ditujukan pada kualitas lagu/konten kreator, bukan dukungan terhadap kebijakan MBG (sesuai Aturan 4 `PEDOMAN_LABEL.md`, konsisten dengan ID 816). |
