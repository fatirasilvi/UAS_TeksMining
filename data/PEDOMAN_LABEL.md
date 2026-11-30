# Pedoman Pelabelan Data (Langkah 2)

Dataset: komentar YouTube tentang Program Makan Bergizi Gratis (MBG).
Kolom: id, tanggal, platform, topik, teks, label

## Definisi label

| Label | Arti | Contoh |
|---|---|---|
| Positif | Mendukung kebijakan: memuji, setuju, berharap program berhasil, atau membela program | "Program yang bagus, asal diawasi" |
| Negatif | Menolak atau mengkritik kebijakan: korupsi, keracunan, makanan basi/belatung, sindiran, meminta dihentikan | "MBG makan beracun gratis" |
| Netral | Informatif tanpa dukungan/penolakan: cerita pengalaman tanpa sikap, pertanyaan, permintaan menu, komentar di luar topik (video, lagu, pemandangan, dll.) | "Aku belum dapat MBG di sekolahku" |

## Aturan tambahan
1. Sindiran dihitung sesuai maksud sebenarnya. Contoh: "Mbg = makan beracun gratis" -> Negatif.
2. Komentar yang hanya meminta menu (mis. "kak minta burger dong") -> Netral.
3. Cerita pengalaman yang menunjukkan kekecewaan atau keracunan -> Negatif. Cerita tanpa sikap -> Netral.
4. Komentar tentang lagu/parodi MBG tanpa sikap terhadap program -> Netral. Jika lagu dipakai untuk mengkritik -> Negatif.
5. Komentar yang mengkritik pihak lain yang mendukung program (mis. DPR) tetapi menolak program -> Negatif.
6. Emoji dan typo tidak diubah di data_raw; label mengikuti makna.
7. Jika ragu antara dua label, pilih yang paling dekat dengan sikap utama komentar.

## Catatan proses
- Label dibuat satu per satu dengan membaca 1300 komentar (lihat data_label.csv) dan telah melalui audit awal 100 sampel (lihat CHANGELOG_LABEL.md).
- Validasi independen antar-anotator manusia (100 sampel terstratifikasi tanpa label referensi) disiapkan di folder `data/validasi_manusia/` (`lembar_anotator_1.csv`, `lembar_anotator_2.csv`, `template_anotasi_100_sampel.csv`).
- Ikuti `data/validasi_manusia/PROSEDUR_VALIDASI_KAPPA.md` dan jalankan `python data/validasi_manusia/hitung_kappa.py --gabung` setelah kedua anotator selesai mengisi secara terpisah untuk memperoleh nilai Cohen's Kappa.
