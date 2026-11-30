"""
Langkah 1 - Ambil komentar YouTube -> data/data_raw.csv
Pakai YouTube Data API v3 (requests saja, tanpa library Google).

Cara pakai:
    1. Isi API key:  set YOUTUBE_API_KEY=xxxx   (Windows CMD) 
                     atau buat file scraper/.env isi: YOUTUBE_API_KEY=xxxx
    2. pip install -r scraper/requirements.txt
    3. python scraper/ambil_youtube.py
    Opsi:
       --cek     hanya cari video + tampil daftar, tidak ambil komentar
       --target  jumlah komentar target (default 1300)
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# ====================== KONFIGURASI (ubah di sini) ======================
TOPIK = "Program Makan Bergizi Gratis"   # <- isi di kolom 'topik'
PLATFORM = "YouTube"

# Kata kunci pencarian video. Campur sudut pandang supaya label
# Positif / Negatif / Netral sama-sama muncul.
QUERIES = [
    "program makan bergizi gratis sekolah",
    "MBG makan bergizi gratis keracunan",
    "makan bergizi gratis dukung",
    "makan bergizi gratis kritik anggaran",
    "MBG sekolah siswa reaksi",
    "makan siang gratis sekolah prabowo",
]

REGION = "ID"
BAHASA = "id"
VIDEO_PER_QUERY = 15          # video per kata kunci (search.list = 100 kuota/panggilan)
MIN_KOMENTAR_VIDEO = 20       # lewati video dengan komentar < ini
MAX_KOMEN_PER_VIDEO = 150     # batasi biar tidak didominasi 1 video
INCLUDE_REPLIES = False       # True = ikut ambil balasan
MIN_KATA = 3                  # buang komentar < 3 kata (tidak bisa dilabel)
TARGET_DEFAULT = 1300         # >800, sisa buffer untuk komentar yang dibuang saat label
# ========================================================================

BASE = "https://www.googleapis.com/youtube/v3"
ROOT = Path(__file__).resolve().parent.parent
OUT_RAW = ROOT / "data" / "data_raw.csv"
OUT_VIDEO = ROOT / "data" / "video_meta.csv"
KOLOM = ["id", "tanggal", "platform", "topik", "teks", "label"]


def muat_key():
    env = Path(__file__).resolve().parent / ".env"
    if env.exists():
        load_dotenv(dotenv_path=env, override=False)
    key = os.environ.get("YOUTUBE_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        sys.exit("API key tidak ketemu. Set YOUTUBE_API_KEY atau buat scraper/.env")
    return key


def api(endpoint, **params):
    params["key"] = KEY
    for coba in range(4):
        r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (500, 502, 503, 504):
            time.sleep(2 ** coba)
            continue
        try:
            alasan = r.json()["error"]["errors"][0]["reason"]
        except Exception:
            alasan = r.text[:200]
        if alasan == "quotaExceeded":
            raise SystemExit("Kuota harian API habis. Coba lagi besok (reset 15:00 WIB).")
        raise RuntimeError(f"{endpoint} gagal {r.status_code}: {alasan}")
    raise RuntimeError(f"{endpoint} gagal setelah retry")


def cari_video():
    """Return dict video_id -> meta, sudah difilter jumlah komentar."""
    kandidat = {}
    for q in QUERIES:
        token = None
        diambil = 0
        while diambil < VIDEO_PER_QUERY:
            res = api(
                "search", part="snippet", type="video", q=q,
                regionCode=REGION, relevanceLanguage=BAHASA,
                maxResults=min(50, VIDEO_PER_QUERY - diambil),
                order="relevance", pageToken=token,
            )
            for it in res.get("items", []):
                vid = it["id"]["videoId"]
                kandidat.setdefault(vid, {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "judul": it["snippet"]["title"],
                    "channel": it["snippet"]["channelTitle"],
                    "query": q,
                })
                diambil += 1
            token = res.get("nextPageToken")
            if not token:
                break
        print(f"[cari] '{q}' -> total kandidat {len(kandidat)}")

    # ambil statistik (komentar) per 50 video; 1 kuota/panggilan
    ids = list(kandidat)
    for i in range(0, len(ids), 50):
        res = api("videos", part="statistics,snippet", id=",".join(ids[i:i + 50]))
        for it in res.get("items", []):
            m = kandidat[it["id"]]
            m["jumlah_komentar"] = int(it["statistics"].get("commentCount", 0))
            m["views"] = int(it["statistics"].get("viewCount", 0))
            m["tgl_upload"] = it["snippet"]["publishedAt"][:10]

    ok = {k: v for k, v in kandidat.items()
          if v.get("jumlah_komentar", 0) >= MIN_KOMENTAR_VIDEO}
    # video paling ramai dulu
    return dict(sorted(ok.items(), key=lambda kv: -kv[1]["jumlah_komentar"]))


def bersih_teks(t):
    t = re.sub(r"<[^>]+>", " ", t)          # sisa tag html
    t = t.replace("​", "")
    t = re.sub(r"\s+", " ", t).strip()      # newline/tab -> spasi
    return t


def ambil_komentar(video_id):
    hasil = []
    token = None
    while len(hasil) < MAX_KOMEN_PER_VIDEO:
        try:
            res = api(
                "commentThreads", part="snippet,replies" if INCLUDE_REPLIES else "snippet",
                videoId=video_id, maxResults=100, order="relevance",
                textFormat="plainText", pageToken=token,
            )
        except RuntimeError as e:
            print(f"   lewati video {video_id}: {e}")
            break
        for th in res.get("items", []):
            top = th["snippet"]["topLevelComment"]
            hasil.append((top["id"], top["snippet"]["publishedAt"], top["snippet"]["textDisplay"]))
            for rp in th.get("replies", {}).get("comments", []):
                hasil.append((rp["id"], rp["snippet"]["publishedAt"], rp["snippet"]["textDisplay"]))
        token = res.get("nextPageToken")
        if not token:
            break
    return hasil[:MAX_KOMEN_PER_VIDEO]


def main():
    global KEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--cek", action="store_true", help="hanya cari video")
    ap.add_argument("--target", type=int, default=TARGET_DEFAULT)
    args = ap.parse_args()
    KEY = muat_key()

    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

    videos = cari_video()
    print(f"\n{len(videos)} video lolos (komentar >= {MIN_KOMENTAR_VIDEO})")
    with open(OUT_VIDEO, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "url", "judul", "channel", "query",
                                          "jumlah_komentar", "views", "tgl_upload"])
        w.writeheader()
        w.writerows(videos.values())
    print(f"Daftar video disimpan: {OUT_VIDEO}")
    if args.cek:
        for v in list(videos.values())[:30]:
            print(f" - {v['jumlah_komentar']:>6} kmt | {v['judul'][:70]}")
        return

    rows, terlihat = [], set()
    for n, (vid, meta) in enumerate(videos.items(), 1):
        if len(rows) >= args.target:
            break
        print(f"[{n}/{len(videos)}] {meta['judul'][:60]}  (terkumpul {len(rows)})")
        for cid, tgl, teks in ambil_komentar(vid):
            teks = bersih_teks(teks)
            if len(teks.split()) < MIN_KATA:
                continue
            kunci = teks.lower()
            if kunci in terlihat:               # buang duplikat/spam
                continue
            terlihat.add(kunci)
            rows.append({
                "id": len(rows) + 1, "tanggal": tgl[:10], "platform": PLATFORM,
                "topik": TOPIK, "teks": teks, "label": "",
            })
            if len(rows) >= args.target:
                break

    with open(OUT_RAW, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM)
        w.writeheader()
        w.writerows(rows)

    print(f"\nSELESAI: {len(rows)} komentar -> {OUT_RAW}")
    if len(rows) < 800:
        print("PERINGATAN: < 800. Tambah QUERIES / VIDEO_PER_QUERY / MAX_KOMEN_PER_VIDEO lalu jalankan lagi.")


if __name__ == "__main__":
    main()
