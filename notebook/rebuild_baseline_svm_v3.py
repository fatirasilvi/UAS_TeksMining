"""Bangun ulang prediksi uji baseline klasik V3 (hanya BACA data/model Langkah 4, tidak menimpa apa pun).

Alasan: data/pred_klasik_uji.csv hanya memuat prediksi V0 (NB/LR/SVM) + LR V3 (kolom TERBAIK).
Prediksi LinearSVC V3 (F1 uji 0,6975, hasil_klasik.csv) tidak tersimpan, padahal dibutuhkan untuk
paired bootstrap Langkah 5. Skrip ini melatih ulang SVM V3 dari data latih saja dengan hiperparameter
yang tercatat di model/info_klasik.json, lalu memverifikasi F1 uji identik dengan 0,69746.

Pemakaian (dari root proyek):  python notebook/rebuild_baseline_svm_v3.py
Keluaran baru: data/hasil_indobert/baseline_pred_svm_v3_uji.csv  (+ .json provenance)
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--out', default='data/hasil_indobert')
a = ap.parse_args()
R = a.root
sys.path.insert(0, os.path.join(R, 'model'))
import preprocess_klasik as pk  # modul Langkah 4 (hanya diimpor, tidak diubah)

info = json.load(open(f'{R}/model/info_klasik.json', encoding='utf-8'))
svm = info['artifacts']['svm.pkl']
opsi = svm['opsi_preprocess']
hp = svm['hyperparameter']
df = pd.read_csv(f'{R}/data/data_label.csv', encoding='utf-8-sig')
sp = pd.read_csv(f'{R}/data/split_ids.csv')
df = df.merge(sp, on='id', how='left')
assert df['split'].notna().all()
tr, te = df[df.split == 'train'], df[df.split == 'test']
pk.muat_cache(f'{R}/model/stem_cache.json')
X_tr = [pk.bersihkan(t, **opsi) for t in tr['teks']]
X_te = [pk.bersihkan(t, **opsi) for t in te['teks']]
vec = TfidfVectorizer(token_pattern=r'\S+', lowercase=False, ngram_range=tuple(hp['ngram_range']), min_df=hp['min_df'], sublinear_tf=True)
A = vec.fit_transform(X_tr)
clf = LinearSVC(C=hp['C'], class_weight='balanced', random_state=info['seed'], max_iter=20000).fit(A, tr['label'])
pred = clf.predict(vec.transform(X_te))
f1 = f1_score(te['label'], pred, average='macro')
print('fitur TF-IDF:', len(vec.vocabulary_), '| F1 macro uji SVM V3 (bangun ulang):', round(f1, 6), '| tercatat:', svm['test_f1_macro'])
assert len(vec.vocabulary_) == svm['tfidf_features']['vocab_size'], 'jumlah fitur tidak cocok'
assert abs(f1 - svm['test_f1_macro']) < 5e-6, 'F1 uji tidak identik dengan hasil Langkah 4 -> investigasi, jangan dipakai'
out_dir = a.out if os.path.isabs(a.out) else os.path.join(R, a.out)
os.makedirs(out_dir, exist_ok=True)
out = pd.DataFrame({'id': te['id'].values, 'label': te['label'].values, 'pred_SVM_V3': pred})
p = os.path.join(out_dir, 'baseline_pred_svm_v3_uji.csv')
out.to_csv(p, index=False, encoding='utf-8')
meta = {'dibuat_oleh': 'notebook/rebuild_baseline_svm_v3.py', 'f1_macro_uji': float(f1), 'f1_tercatat_langkah4': svm['test_f1_macro'],
        'n_fitur': len(vec.vocabulary_), 'hyperparameter': hp, 'opsi_preprocess': opsi, 'sklearn': __import__('sklearn').__version__,
        'sha256_data_label': hashlib.sha256(open(f'{R}/data/data_label.csv', 'rb').read()).hexdigest(),
        'sha256_split_ids': hashlib.sha256(open(f'{R}/data/split_ids.csv', 'rb').read()).hexdigest(),
        'catatan': 'Dilatih ulang dari 1040 data latih; tidak memakai label uji. Artefak Langkah 4 tidak diubah.'}
json.dump(meta, open(os.path.join(out_dir, 'baseline_pred_svm_v3_uji.meta.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('ditulis:', p)
