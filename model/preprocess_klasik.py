# Preprocessing ML klasik (Langkah 4 - Finalisasi Pasca-Audit). Dipakai oleh notebook dan app Streamlit.
import re, os, json
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

EMOJI = '\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B00-\u2BFF\u2190-\u21FF'
RE_URL = re.compile(r'https?://\S+|www\.\S+')
RE_MENTION = re.compile(r'@\w+')
RE_HASHTAG = re.compile(r'#\w+')
RE_JUNK = re.compile('[\ufe0f\u200d\u200b]')
RE_EMOJI = re.compile('[' + EMOJI + ']')
RE_ANGKA = re.compile(r'\d+')
RE_ULANG = re.compile(r'([a-z])\1{2,}')
RE_PUNCT = re.compile(r'[^a-z\s]')
RE_PUNCT_EMOJI = re.compile(r'[^a-z\s' + EMOJI + ']')

# Kata negasi formal & informal (dievaluasi dari konteks aktual data_label.csv)
NEGASI = {
    'tidak', 'tak', 'bukan', 'belum', 'jangan', 'tanpa',
    'ga', 'gak', 'nggak', 'ngga', 'nggk', 'ngak', 'tdk', 'gk', 'enggak', 'engga', 'kagak',
    'blm', 'blom', 'belom',
}
EXTRA_STOP = set((
    'yg ga gak nggak ngga nggk ngak tdk gk enggak engga kagak blm blom belom '
    'aja udah udh sih dong deh lah nih tuh kok kan klo kalo kl '
    'dr utk dgn krn jd jg tp pa sm bs bgt banget si ya yah aku saya gw gue gua lu kalian '
    'kita kami mereka nya pun kak bang pak bu mas mba mbak sy'
).split())
STOP_V0 = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOP   # V0: spesifikasi stopword removal biasa
STOP_NEG = STOP_V0 - NEGASI                                              # Proteksi seluruh kata negasi

SLANG = {
    # Negasi informal -> bentuk baku (tetap terlindungi oleh STOP_NEG)
    'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'nggk': 'tidak', 'ngak': 'tidak',
    'enggak': 'tidak', 'engga': 'tidak', 'tdk': 'tidak', 'gk': 'tidak', 'tak': 'tidak', 'kagak': 'tidak',
    'blm': 'belum', 'blom': 'belum', 'belom': 'belum',
    # Kata informal umum -> bentuk baku
    'udh': 'sudah', 'udah': 'sudah', 'sdh': 'sudah',
    'yg': 'yang', 'dgn': 'dengan', 'krn': 'karena', 'karna': 'karena', 'utk': 'untuk', 'jd': 'jadi', 'jg': 'juga',
    'tp': 'tapi', 'sm': 'sama', 'bgt': 'banget', 'klo': 'kalau', 'kalo': 'kalau', 'kl': 'kalau', 'dr': 'dari',
    'bs': 'bisa', 'sy': 'saya', 'gw': 'saya', 'gue': 'saya', 'gua': 'saya', 'aja': 'saja', 'emg': 'memang',
    'emang': 'memang', 'bgus': 'bagus', 'mantep': 'mantap', 'dpt': 'dapat', 'dapet': 'dapat', 'pake': 'pakai',
    'org': 'orang',
}

# Varian preprocessing terdekomposisi (satu faktor per langkah ablasi):
# V0_spesifikasi       : Baseline spesifikasi awal (tanpa normalisasi, tanpa proteksi negasi, tanpa stemming)
# V1a_negasi_saja      : V0 + proteksi kata negasi saja (norm=False, negasi=True)
# V1b_norm_saja        : V0 + normalisasi bahasa informal saja (norm=True, negasi=False)
# V1_norm_negasi       : V0 + normalisasi bahasa informal + proteksi kata negasi (norm=True, negasi=True)
# V2_norm_negasi_emoji : V1 + emoji dipertahankan sebagai token (norm=True, negasi=True, emoji=True)
# V3a_stem_saja        : V0 + stemming Sastrawi saja (norm=False, negasi=False, stem=True)
# V3_norm_negasi_stem  : V1 + stemming Sastrawi (norm=True, negasi=True, stem=True)
VARIAN = {
    'V0_spesifikasi':       dict(norm=False, negasi=False, emoji=False, stem=False),
    'V1a_negasi_saja':      dict(norm=False, negasi=True,  emoji=False, stem=False),
    'V1b_norm_saja':        dict(norm=True,  negasi=False, emoji=False, stem=False),
    'V1_norm_negasi':       dict(norm=True,  negasi=True,  emoji=False, stem=False),
    'V2_norm_negasi_emoji': dict(norm=True,  negasi=True,  emoji=True,  stem=False),
    'V3a_stem_saja':        dict(norm=False, negasi=False, emoji=False, stem=True),
    'V3_norm_negasi_stem':  dict(norm=True,  negasi=True,  emoji=False, stem=True),
}

_stemmer = None
_CACHE = {}

def muat_cache(path):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            _CACHE.update(json.load(f))

def simpan_cache(path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_CACHE, f, ensure_ascii=False)

def _stem(w):
    global _stemmer
    if w not in _CACHE:
        if _stemmer is None:
            _stemmer = StemmerFactory().create_stemmer()
        _CACHE[w] = _stemmer.stem(w)
    return _CACHE[w]

def bersihkan(teks, norm=None, negasi=False, emoji=False, stem=False):
    # Kompatibilitas mundur: bila norm tidak diberikan secara eksplisit, ikuti nilai negasi
    if norm is None:
        norm = bool(negasi)
    t = str(teks).lower()                                   # 1. case folding
    t = RE_URL.sub(' ', t)                                  # 2. hapus URL
    t = RE_MENTION.sub(' ', t)                              # 3. hapus mention
    t = RE_HASHTAG.sub(' ', t)                              # 4. hapus hashtag
    t = RE_JUNK.sub('', t)
    if emoji:
        t = RE_EMOJI.sub(lambda m: ' ' + m.group() + ' ', t)  # 5a. emoji sebagai token
    else:
        t = RE_EMOJI.sub(' ', t)                            # 5b. hapus emoji
    t = RE_ANGKA.sub(' ', t)                                # 6. hapus angka
    if norm:
        t = RE_ULANG.sub(r'\1', t)                         # 7. normalisasi huruf berulang (beneeer -> bener)
    t = (RE_PUNCT_EMOJI if emoji else RE_PUNCT).sub(' ', t) # 8. hapus tanda baca
    tok = t.split()                                         # 9. tokenisasi
    if norm:
        tok = [SLANG.get(w, w) for w in tok]                # 10. normalisasi kata informal/slang
    stop = STOP_NEG if negasi else STOP_V0
    tok = [w for w in tok if w not in stop and (len(w) > 1 or RE_EMOJI.fullmatch(w))]  # 11. stopword removal
    if stem:
        tok = [w if RE_EMOJI.fullmatch(w) else _stem(w) for w in tok]                  # 12. stemming Sastrawi
    return ' '.join(tok)
