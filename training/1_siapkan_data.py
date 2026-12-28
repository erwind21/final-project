"""Menyiapkan pembagian data akhir dan menyimpan gambar ukuran 256 x 256 ke satu file .npy.

Foto uji memakai daftar 744 foto dari Google Colab yang labelnya sudah diperiksa mata.
Foto lain yang sekelompok dengan foto uji (foto yang sama, hanya di-zoom/dipotong) tidak dipakai.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

GAMBAR, GRUP, UJI, USULAN = map(Path, sys.argv[1:5])
KELUAR = Path(__file__).resolve().parents[1] / "data"
acak = np.random.default_rng(42)

d = pd.read_csv(GRUP).sort_values("file").reset_index(drop=True)
uji = pd.read_csv(UJI, dtype=str)
usul = pd.read_csv(USULAN, dtype=str).set_index("file")

d["bagian"] = np.where(d.bagian == "label ganda", "label ganda", "latih")
milik_uji = d.file.isin(uji.file)
assert milik_uji.sum() == 744
d.loc[d.grup.isin(d.grup[milik_uji]), "bagian"] = "cadangan"
d.loc[milik_uji, "bagian"] = "uji"
for k in sorted(d.kelas.unique()):                       # 24 foto validasi per kelas, satu wakil per kelompok
    isi = d[(d.kelas == k) & (d.bagian == "latih")]
    for g in acak.permutation(np.sort(isi.grup.unique()))[:24]:
        idx = isi.index[isi.grup == g]
        d.loc[idx, "bagian"] = "cadangan"; d.loc[idx[0], "bagian"] = "validasi"

status = d.file.map(usul.usulan).fillna("")
d["cek_label"] = status.where(status.isin(["salah", "ragu"]), "")
d["catatan"] = d.file.map(usul.alasan).fillna("")
pakai = d[d.bagian.isin(["latih", "validasi", "uji"])]
assert pakai.groupby("grup").bagian.nunique().max() == 1
d.to_csv(KELUAR / "pembagian.csv", index=False)
print(d.bagian.value_counts().to_string()); print("dipakai:", len(pakai))
t = pd.crosstab(d.kelas, d.bagian); print("latih per kelas:", t.latih.min(), "-", t.latih.max()); print(d.cek_label.value_counts().to_dict())

X = np.stack([np.asarray(Image.open(GAMBAR / f).convert("RGB").resize((256, 256), Image.BICUBIC)) for f in d.file])
np.save(KELUAR / "gambar256.npy", X); print(X.shape)
