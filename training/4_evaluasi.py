"""Menilai model pada data uji, satu kali di akhir. Yang dinilai adalah file ONNX yang dipakai web."""
import json, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, onnxruntime as ort, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

AKAR = Path(__file__).resolve().parents[1]; HASIL = AKAR / "hasil"
d = pd.read_csv(AKAR / "data/pembagian.csv", keep_default_na=False)
kelas = sorted(d.kelas.unique()); y_semua = np.array([kelas.index(k) for k in d.kelas])
X = np.load(AKAR / "data/gambar256.npy", mmap_mode="r")
NAMA = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50"}
WARNA = {"mobilenetv2": "#C8691C", "resnet50": "#2F6B4F"}


def siap(idx):
    x = torch.from_numpy(X[idx].copy()).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=224, mode="bilinear", antialias=True).numpy()


def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def jalankan(file, x):
    s = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(["skor"], {"gambar": x[i:i + 32]})[0] for i in range(0, len(x), 32)])


def ukur(y, p):
    t = p.argmax(1); pr, rc, f1, _ = precision_recall_fscore_support(y, t, average="macro", zero_division=0)
    tiga = (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean()
    return dict(akurasi=accuracy_score(y, t), presisi=pr, recall=rc, f1=f1, top3=float(tiga))


val, uji = (np.where(d.bagian == b)[0] for b in ("validasi", "uji"))
xv, xu, yv, yu = siap(val), siap(uji), y_semua[val], y_semua[uji]
bersih = (d.cek_label.values[uji] == "")
zv, zu, metrik = {}, {}, {}
for n in NAMA:
    f = AKAR / f"docs/model/{n}.onnx"
    zv[n], zu[n] = jalankan(f, xv), jalankan(f, xu)
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]); s.run(None, {"gambar": xu[:1]})
    penuh = jalankan(AKAR / f"model/{n}.onnx", xu)
    metrik[n] = dict(semua=ukur(yu, softmax(zu[n])), label_bersih=ukur(yu[bersih], softmax(zu[n])[bersih]), validasi=ukur(yv, softmax(zv[n])),
                     akurasi_sebelum_dikecilkan=float((penuh.argmax(1) == yu).mean()), ukuran_mb=f.stat().st_size / 1e6)
    t0 = time.perf_counter(); [s.run(None, {"gambar": xu[:1]}) for _ in range(20)]
    metrik[n]["ms_per_gambar_cpu"] = (time.perf_counter() - t0) / 20 * 1000

# Suhu: menyesuaikan persentase supaya tidak terlalu ragu atau terlalu yakin. Hanya memakai data validasi.
suhu = {n: float(min(np.arange(0.3, 2.01, 0.02), key=lambda T: -np.log(softmax(zv[n] / T)[np.arange(len(yv)), yv] + 1e-9).mean())) for n in NAMA}
pv, pu = {n: softmax(zv[n] / suhu[n]) for n in NAMA}, {n: softmax(zu[n] / suhu[n]) for n in NAMA}
gv, gu = sum(pv.values()) / 2, sum(pu.values()) / 2
metrik["gabungan"] = dict(semua=ukur(yu, gu), label_bersih=ukur(yu[bersih], gu[bersih]), validasi=ukur(yv, gv))

# Batas yakin dari validasi: di atas batas ini tebakan validasi minimal 98% benar
batas = next((float(b) for b in np.arange(0.3, 0.99, 0.01) if (gv.argmax(1) == yv)[gv.max(1) >= b].mean() >= 0.98), 0.9)
lolos = gu.max(1) >= batas
metrik["batas_yakin"] = dict(batas=batas, bagian_uji_lolos=float(lolos.mean()), akurasi_uji_lolos=float((gu.argmax(1) == yu)[lolos].mean()),
                             akurasi_uji_di_bawah=float((gu.argmax(1) == yu)[~lolos].mean()))
# Selisih dua model: apakah nyata atau kebetulan (bootstrap 5.000 kali)
b1, b2 = (zu[n].argmax(1) == yu for n in ("resnet50", "mobilenetv2")); r = np.random.default_rng(42)
beda = [(b1[i].mean() - b2[i].mean()) for i in r.integers(0, len(yu), (5000, len(yu)))]
metrik["selisih_resnet_minus_mobilenet"] = dict(akurasi=float(b1.mean() - b2.mean()), rentang95=[float(q) for q in np.percentile(beda, [2.5, 97.5])])

# Uji bingkai: bingkai hitam/putih ditambahkan ke foto rempah, berapa yang berubah jadi "bukan rempah"?
br = kelas.index("bukan rempah"); rempah = np.where(yu != br)[0]
metrik["uji_bingkai"] = {}
for n in NAMA:
    asal = zu[n][rempah].argmax(1); pakai = rempah[asal == yu[rempah]]
    for nb, w in (("hitam", 0.0), ("putih", 1.0)):
        x = np.full((len(pakai), 3, 224, 224), w, np.float32)
        x[:, :, 28:196, :] = F.interpolate(torch.from_numpy(xu[pakai]), size=(168, 224), mode="bilinear", antialias=True).numpy()
        t = jalankan(AKAR / f"docs/model/{n}.onnx", x).argmax(1)
        metrik["uji_bingkai"][f"{n}_{nb}"] = dict(foto=len(pakai), jadi_bukan_rempah=float((t == br).mean()), berubah=float((t != yu[pakai]).mean()))
for f in HASIL.glob("riwayat_*_acak.json"): metrik["kontrol_acak"] = json.load(open(f))["info"]
metrik["suhu"] = suhu
json.dump(metrik, open(HASIL / "metrik.json", "w"), indent=1)

per = pd.DataFrame({"kelas": kelas})
for n in NAMA:
    lap = classification_report(yu, zu[n].argmax(1), target_names=kelas, output_dict=True, zero_division=0)
    per[f"f1_{n}"] = [lap[k]["f1-score"] for k in kelas]; per[f"recall_{n}"] = [lap[k]["recall"] for k in kelas]
lap = classification_report(yu, gu.argmax(1), target_names=kelas, output_dict=True, zero_division=0); per["f1_gabungan"] = [lap[k]["f1-score"] for k in kelas]
per.to_csv(HASIL / "f1_per_kelas.csv", index=False, float_format="%.4f")
hasil = d.loc[uji, ["file", "kelas", "cek_label"]].copy()
for n in NAMA: hasil[n] = [kelas[i] for i in zu[n].argmax(1)]
hasil["gabungan"] = [kelas[i] for i in gu.argmax(1)]; hasil["yakin"] = gu.max(1).round(4); hasil.to_csv(HASIL / "tebakan_uji.csv", index=False)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
pilih = json.load(open(HASIL / "model_terpilih.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in NAMA:
    h = pd.DataFrame(json.load(open(HASIL / f"riwayat_{pilih[n]['file']}.json"))["riwayat"])
    ax[0].plot(h.epoch, h.akurasi_validasi, color=WARNA[n], label=f"{NAMA[n]} validasi"); ax[0].plot(h.epoch, h.akurasi_latih, "--", color=WARNA[n], alpha=.55, label=f"{NAMA[n]} latih")
    ax[1].plot(h.epoch, h.loss_validasi, color=WARNA[n], label=NAMA[n])
ax[0].set(title="Akurasi selama training", xlabel="Epoch"); ax[1].set(title="Loss validasi", xlabel="Epoch"); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
for a in ax: a.axvline(3.5, color="#999", lw=.8, ls=":")
fig.tight_layout(); fig.savefig(HASIL / "kurva_training.png", dpi=130); plt.close(fig)

for n in NAMA:
    c = confusion_matrix(yu, zu[n].argmax(1)); fig, a = plt.subplots(figsize=(12, 11)); a.imshow(c, cmap="Greens" if n == "resnet50" else "Oranges")
    a.set_xticks(range(31), kelas, rotation=90, fontsize=8); a.set_yticks(range(31), kelas, fontsize=8); a.set(xlabel="Tebakan model", ylabel="Label sebenarnya", title=f"Confusion matrix {NAMA[n]} (24 foto uji per kelas)")
    for i, j in zip(*np.nonzero(c)): a.text(j, i, c[i, j], ha="center", va="center", fontsize=7, color="white" if c[i, j] > 13 else "black")
    fig.tight_layout(); fig.savefig(HASIL / f"confusion_{n}.png", dpi=120); plt.close(fig)

u = per.sort_values("f1_resnet50"); pos = np.arange(31); fig, a = plt.subplots(figsize=(8, 10))
a.hlines(pos, u.f1_mobilenetv2, u.f1_resnet50, color="#ccc")
for n in NAMA: a.scatter(u[f"f1_{n}"], pos, color=WARNA[n], label=NAMA[n], zorder=3)
a.set_yticks(pos, u.kelas); a.set(xlabel="F1", title="F1 tiap kelas pada data uji"); a.legend(); fig.tight_layout(); fig.savefig(HASIL / "f1_per_kelas.png", dpi=130)
print(json.dumps(metrik, indent=1)); print(per.sort_values("f1_gabungan").head(8).to_string())
g = hasil[hasil.gabungan != hasil.kelas]; print((g.kelas + " -> " + g.gabungan).value_counts().head(15).to_string())
