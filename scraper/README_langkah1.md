# Langkah 1 - Ambil data YouTube

## A. Buat API key (sekali saja)
1. Buka https://console.cloud.google.com -> buat project baru.
2. APIs & Services -> Library -> cari **YouTube Data API v3** -> Enable.
3. APIs & Services -> Credentials -> Create credentials -> **API key**. Salin.
4. Buat file `scraper/.env` isi satu baris: `YOUTUBE_API_KEY=KUNCI_KAMU`
   (jangan di-upload ke GitHub / laporan).

## B. Jalankan
```
cd "D:\Teks Mining\UAS"
pip install -r scraper\requirements.txt
python scraper\ambil_youtube.py --cek      # lihat dulu video apa yang ketemu
python scraper\ambil_youtube.py            # ambil komentar -> data\data_raw.csv
```

## C. Kuota (gratis 10.000 unit/hari)
- Tiap kata kunci (search) = 100 unit. 6 kata kunci = 600.
- Tiap halaman komentar (100 komentar) = 1 unit. Murah.
- Total satu run kira-kira < 1.000 unit. Aman.

## D. Catatan penting
- Output kolom: id, tanggal, platform, topik, teks, label (label kosong, diisi di langkah 2).
- `data/video_meta.csv` = daftar video sumber. Pakai di bagian Dataset laporan.
- Script buang duplikat dan komentar < 3 kata. Target 1300 supaya sisa >= 800 setelah label.
- Cek `--cek` dulu: pastikan video campur sudut pandang (pro, kontra, berita). Kalau semua
  video isinya kritik, label Positif akan sedikit -> kelas tidak seimbang.
- Dosen minta data sendiri: ini sudah sesuai (API, bukan dataset publik).
