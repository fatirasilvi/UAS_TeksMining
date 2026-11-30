# Preprocessing IndoBERT (Langkah 5): P1 (minimal cleaning) dan P2 (slang + negasi + emoji-ke-teks).
# Modul ini BERDIRI SENDIRI dan TIDAK mengubah/mengimpor preprocessing klasik V3 (model/preprocess_klasik.py).
# Dipakai oleh notebook Langkah 5 dan (nanti) app Streamlit Langkah 7 agar inferensi identik dengan training.
import hashlib
import json
import re

# Rentang emoji/simbol yang SAMA dengan Langkah 4 (konsisten dengan diagnostik tokenizer Langkah 3)
EMOJI_RANGE = '\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿←-⇿'
RE_URL = re.compile(r'https?://\S+|www\.\S+')
RE_MENTION = re.compile(r'@\w+')
RE_JUNK = re.compile('[️‍​]')          # variation selector, ZWJ, zero-width space
RE_EMOJI_RUN = re.compile('[' + EMOJI_RANGE + ']+')   # satu atau lebih emoji berurutan
RE_SPACE = re.compile(r'\s+')
RE_ULANG = re.compile(r'([a-z])\1{2,}')               # >=3 huruf sama berurutan -> 1 (sama dengan Langkah 4)
RE_KATA = re.compile(r'[a-z]+')

# Kamus slang & negasi: SALINAN LANGSUNG dari SLANG di model/preprocess_klasik.py (Langkah 4).
# Dikunci sebelum training; TIDAK boleh diubah berdasarkan hasil prediksi uji.
# Negasi (tidak/tak/bukan/belum/jangan/tanpa) dipertahankan: bentuk informal hanya dibakukan, tidak dihapus.
SLANG_P2 = {
    'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'nggk': 'tidak', 'ngak': 'tidak',
    'enggak': 'tidak', 'engga': 'tidak', 'tdk': 'tidak', 'gk': 'tidak', 'tak': 'tidak', 'kagak': 'tidak',
    'blm': 'belum', 'blom': 'belum', 'belom': 'belum',
    'udh': 'sudah', 'udah': 'sudah', 'sdh': 'sudah',
    'yg': 'yang', 'dgn': 'dengan', 'krn': 'karena', 'karna': 'karena', 'utk': 'untuk', 'jd': 'jadi', 'jg': 'juga',
    'tp': 'tapi', 'sm': 'sama', 'bgt': 'banget', 'klo': 'kalau', 'kalo': 'kalau', 'kl': 'kalau', 'dr': 'dari',
    'bs': 'bisa', 'sy': 'saya', 'gw': 'saya', 'gue': 'saya', 'gua': 'saya', 'aja': 'saja', 'emg': 'memang',
    'emang': 'memang', 'bgus': 'bagus', 'mantep': 'mantap', 'dpt': 'dapat', 'dapet': 'dapat', 'pake': 'pakai',
    'org': 'orang',
}

# Kamus emoji -> kata emosi Bahasa Indonesia (deterministik). Disusun dari ARTI EMOJI menurut nama Unicode,
# bukan dari korelasi dengan label maupun dari data uji. Emoji non-emosi (makanan, benda, bendera, pemodifikasi
# warna kulit, dll.) sengaja tidak dipetakan -> dihapus (kecuali ada di vocab tokenizer).
_EMO = {
    'cinta': '❤♥\U0001F495\U0001F496\U0001F497\U0001F493\U0001F49E\U0001F498\U0001F49D\U0001F49C\U0001F499\U0001F49A\U0001F49B',
    'sayang': '\U0001F970\U0001F618\U0001F617\U0001F619\U0001F61A',
    'suka': '\U0001F60D\U0001F929',
    'senang': '\U0001F60A\U0001F642☺\U0001F600\U0001F603\U0001F604\U0001F601\U0001F607\U0001F917\U0001F60C',
    'tertawa': '\U0001F602\U0001F923\U0001F639\U0001F606',
    'canggung': '\U0001F605\U0001F62C',
    'sedih': '\U0001F622\U0001F972\U0001F625\U0001F614\U0001F61E\U0001F61F\U0001F63F',
    'menangis': '\U0001F62D',
    'marah': '\U0001F621\U0001F620\U0001F92C\U0001F47F',
    'kesal': '\U0001F624\U0001F612\U0001F644',
    'terkejut': '\U0001F62E\U0001F62F\U0001F632\U0001F631\U0001F633\U0001F92F',
    'berpikir': '\U0001F914',
    'berdoa': '\U0001F64F\U0001F932',
    'setuju': '\U0001F44D\U0001F44C',
    'tidak setuju': '\U0001F44E',
    'tepuk tangan': '\U0001F44F',
    'gembira': '\U0001F389\U0001F973',
    'benar': '✅✔☑',
    'salah': '❌❎✖',
    'datar': '\U0001F5FF\U0001F610\U0001F611',
    'semangat': '\U0001F4AA✊',
    'hebat': '\U0001F525',
    'damai': '✌',
    'memohon': '\U0001F97A',
    'lezat': '\U0001F60B',
    'lapar': '\U0001F924',
    'malu': '\U0001F92D',
    'bercanda': '\U0001F61C\U0001F61D\U0001F61B\U0001F609',
    'sakit': '\U0001F927\U0001F637',
    'jijik': '\U0001F92E\U0001F922',
    'cemas': '\U0001F613\U0001F630\U0001F628\U0001F627',
    'lelah': '\U0001F629\U0001F62B\U0001F616',
    'ngantuk': '\U0001F634',
    'keren': '\U0001F60E',
    'kerja sama': '\U0001F91D',
    'peringatan': '⚠',
    'kecewa': '\U0001F494',
    'badut': '\U0001F921',
}
EMOJI_ID = {ch: kata for kata, chars in _EMO.items() for ch in chars}
assert len(EMOJI_ID) == sum(len(c) for c in _EMO.values()), 'ada emoji ganda di kamus emoji'


def kamus_p2():
    """Kamus P2 lengkap (slang + emoji) dalam bentuk dict yang dapat diserialisasi."""
    return {'slang': dict(sorted(SLANG_P2.items())), 'emoji': {k: EMOJI_ID[k] for k in sorted(EMOJI_ID)}}


def kamus_sha256():
    """SHA-256 kanonik kamus P2 -> dipakai untuk 'mengunci' kamus sebelum training."""
    return hashlib.sha256(json.dumps(kamus_p2(), sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _bersih_dasar(teks):
    t = RE_URL.sub(' ', str(teks))        # hapus URL
    t = RE_MENTION.sub(' ', t)            # hapus @mention
    return RE_JUNK.sub('', t)             # buang karakter tak terlihat (bukan konten)


def _emoji_tak_terwakili(run, vocab):
    """Emoji yang tidak ada di vocab tokenizer -> dihapus (vocab=None: semua emoji dianggap tak terwakili)."""
    return ''.join(ch for ch in run if vocab is not None and ch in vocab)


def bersihkan_p1(teks, vocab=None):
    """P1 - Minimal cleaning: hapus URL, mention, dan emoji yang tidak dapat direpresentasikan tokenizer.
    Stopword, tanda baca, imbuhan, angka, huruf kapital dipertahankan (tanpa stemming/stopword removal).
    vocab: set token vocab tokenizer; emoji yang ADA di vocab dipertahankan, lainnya dihapus."""
    t = _bersih_dasar(teks)
    t = RE_EMOJI_RUN.sub(lambda m: ' ' + _emoji_tak_terwakili(m.group(), vocab) + ' ', t)
    return RE_SPACE.sub(' ', t).strip()


def _emoji_ke_kata(run, vocab):
    kata = []
    for ch in run:
        if ch in EMOJI_ID:
            w = EMOJI_ID[ch]
        elif vocab is not None and ch in vocab:
            w = ch
        else:
            continue                        # emoji non-emosi / tak terwakili -> dihapus
        if not kata or kata[-1] != w:       # emoji identik berurutan diringkas (mis. dua emoji menangis -> satu kata)
            kata.append(w)
    return ' ' + ' '.join(kata) + ' '


def bersihkan_p2(teks, vocab=None):
    """P2 - P1 + normalisasi huruf berulang & slang/negasi (kamus Langkah 4) + emoji -> kata emosi Indonesia.
    Tanpa stopword removal, tanpa stemming, tanda baca & struktur klausa dipertahankan."""
    t = _bersih_dasar(teks).lower()
    t = RE_EMOJI_RUN.sub(lambda m: _emoji_ke_kata(m.group(), vocab), t)
    t = RE_ULANG.sub(r'\1', t)                                           # beneeer -> bener
    t = RE_KATA.sub(lambda m: SLANG_P2.get(m.group(), m.group()), t)     # gak -> tidak, blm -> belum, dst.
    return RE_SPACE.sub(' ', t).strip()


PREPROCESSORS = {'P0': lambda t, vocab=None: str(t), 'P1': bersihkan_p1, 'P2': bersihkan_p2}


def preprocess(teks, mode, vocab=None):
    return PREPROCESSORS[mode](teks, vocab)
