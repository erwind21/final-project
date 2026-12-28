"""Analisis kesalahan tiap model pada data uji: keyakinan saat benar dan salah, kelas yang sering salah, dan contoh fotonya."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, onnxruntime as ort, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from model import buat_model

AKAR = Path(__file__).resolve().parents[1]; HASIL = AKAR / "hasil"
d = pd.read_csv(AKAR / "data/pembagian.csv", keep_default_na=False)
kelas = json.load(open(AKAR / "docs/model/kelas.json")); suhu = json.load(open(HASIL / "metrik.json"))["suhu"]
idx = np.where(d.bagian == "uji")[0]; y = np.array([kelas.index(k) for k in d.kelas.values[idx]])
X = np.load(AKAR / "data/gambar256.npy", mmap_mode="r")[idx]
x = F.interpolate(torch.from_numpy(X.copy()).permute(0, 3, 1, 2).float() / 255, size=224, mode="bilinear", antialias=True).numpy()
JUDUL = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50", "gabungan": "Gabungan"}
WARNA = {"mobilenetv2": "#C8691C", "resnet50": "#2F6B4F", "gabungan": "#A62B1F"}


def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


p = {}
for n in ("mobilenetv2", "resnet50"):
    s = ort.InferenceSession(str(AKAR / f"docs/model/{n}.onnx"), providers=["CPUExecutionProvider"])
    p[n] = softmax(np.concatenate([s.run(["skor"], {"gambar": x[i:i + 32]})[0] for i in range(0, len(x), 32)]) / suhu[n])
p["gabungan"] = (p["mobilenetv2"] + p["resnet50"]) / 2

ringkas, tabel = {}, pd.DataFrame({"kelas": kelas})
for n, q in p.items():
    t, v = q.argmax(1), q.max(1); benar = t == y; salah = np.where(~benar)[0]
    pr, rc, f1, _ = precision_recall_fscore_support(y, t, average=None, labels=range(len(kelas)), zero_division=0)
    tabel[f"presisi_{n}"], tabel[f"recall_{n}"], tabel[f"f1_{n}"] = pr, rc, f1
    pasang = pd.Series([f"{kelas[y[i]]} → {kelas[t[i]]}" for i in salah]).value_counts()
    ringkas[n] = dict(salah=len(salah), yakin_benar=float(v[benar].mean()), yakin_salah=float(v[~benar].mean()),
                      tingkat={"rendah": int((v[~benar] < .6).sum()), "sedang": int(((v[~benar] >= .6) & (v[~benar] < .8)).sum()), "tinggi": int((v[~benar] >= .8).sum())},
                      pasangan={k: int(c) for k, c in pasang.items()})
    if n != "gabungan":
        ringkas[n]["parameter"] = sum(w.numel() for w in buat_model(n, len(kelas)).parameters())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); bins = np.linspace(0, 1, 21)
    ax[0].hist(v[benar], bins, color="#CFC6B4", label=f"Benar ({benar.sum()})"); ax[0].hist(v[~benar], bins, color=WARNA[n], label=f"Salah ({len(salah)})")
    ax[0].set(yscale="log", xlabel="Keyakinan model", ylabel="Jumlah foto (skala log)", title="Keyakinan saat benar dan salah"); ax[0].legend(frameon=False)
    c = pd.Series([kelas[y[i]] for i in salah]).value_counts().sort_values(); ax[1].barh(c.index, c.values, color=WARNA[n])
    ax[1].set(xlabel="Foto yang salah ditebak (dari 24)", title="Kesalahan per kelas"); ax[1].xaxis.get_major_locator().set_params(integer=True); ax[1].tick_params(axis="y", labelsize=8)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(JUDUL[n], fontweight="bold"); fig.tight_layout(); fig.savefig(HASIL / f"kesalahan_{n}.png", dpi=120); plt.close(fig)

    pilih = salah[np.argsort(-v[salah])][:10]; fig, ax = plt.subplots(2, 5, figsize=(12, 6.8))
    for a in ax.flat: a.axis("off")
    for a, i in zip(ax.flat, pilih): a.imshow(X[i]); a.set_title(f"asli: {kelas[y[i]]}\ntebakan: {kelas[t[i]]} ({v[i] * 100:.0f}%)", fontsize=9)
    fig.suptitle(f"{JUDUL[n]}: tebakan salah yang paling yakin", fontweight="bold"); fig.tight_layout(); fig.savefig(HASIL / f"contoh_salah_{n}.jpg", dpi=110, pil_kwargs={"quality": 85}); plt.close(fig)

tabel.to_csv(HASIL / "skor_lengkap_per_kelas.csv", index=False, float_format="%.4f")
json.dump(ringkas, open(HASIL / "analisis_kesalahan.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(ringkas, indent=1, ensure_ascii=False))
