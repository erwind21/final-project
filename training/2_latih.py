"""Melatih satu model klasifikasi rempah dengan transfer learning.

Contoh:  python 2_latih.py mobilenetv2 --lr 3e-4
         python 2_latih.py mobilenetv2 --lr 3e-4 --acak     (kontrol: data dibagi acak biasa)

Tahap 1: badan model dibekukan, hanya lapisan akhir yang dilatih.
Tahap 2: seluruh model dilatih pelan-pelan (fine-tuning).
Model terbaik dipilih dari F1 validasi. Data uji TIDAK dipakai di file ini.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import f1_score
from model import buat_model, normalkan

AKAR = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("nama", choices=["mobilenetv2", "resnet50"])
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--epoch", type=int, default=25)
p.add_argument("--acak", action="store_true")
a = p.parse_args()
torch.manual_seed(42); np.random.seed(42)
torch.backends.cudnn.benchmark = True
alat = "cuda" if torch.cuda.is_available() else "cpu"

d = pd.read_csv(AKAR / "data/pembagian.csv", keep_default_na=False)
kelas = sorted(d.kelas.unique())
y = torch.tensor([kelas.index(k) for k in d.kelas])
bagian = d.bagian.values.copy()
if a.acak:   # jumlahnya sama, tetapi foto kembar boleh terpecah ke latih dan validasi
    boleh = np.where(bagian != "label ganda")[0]
    n_latih, n_val = (bagian == "latih").sum(), (bagian == "validasi").sum()
    urut = np.random.default_rng(42).permutation(boleh)
    bagian[:] = "-"; bagian[urut[:n_latih]] = "latih"; bagian[urut[n_latih:n_latih + n_val]] = "validasi"
    bagian[urut[n_latih + n_val:n_latih + 2 * n_val]] = "uji"
X = torch.from_numpy(np.load(AKAR / "data/gambar256.npy")).permute(0, 3, 1, 2).to(alat)
y = y.to(alat)
latih, val = (torch.from_numpy(np.where(bagian == b)[0]).to(alat) for b in ("latih", "validasi"))

# Kelas yang gambarnya sedikit (asam jawa) diberi bobot lebih besar
jumlah = torch.bincount(y[latih], minlength=len(kelas)).float()
bobot = (jumlah.mean() / jumlah).sqrt()


def augmentasi(x):
    """Variasi acak supaya model tahan terhadap foto HP: zoom, putar, geser, cermin, cahaya, warna, dan bagian tertutup."""
    n = len(x); acak = lambda lo, hi: torch.empty(n, device=x.device).uniform_(lo, hi)
    sudut, skala, banding = acak(-0.6, 0.6), acak(0.45, 1.1), acak(-0.22, 0.22).exp()
    cermin = (torch.rand(n, device=x.device) < 0.5).float() * 2 - 1
    ruang = (1 - skala).clamp(min=0.05)
    gx, gy = acak(-1, 1) * ruang, acak(-1, 1) * ruang
    m = torch.stack([torch.stack([sudut.cos() * skala * banding * cermin, -sudut.sin() * skala, gx], 1),
                     torch.stack([sudut.sin() * skala * cermin, sudut.cos() * skala / banding, gy], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(m, (n, 3, 224, 224), align_corners=False), padding_mode="reflection", align_corners=False)
    b = lambda lo, hi: acak(lo, hi).view(n, 1, 1, 1)
    x = x * b(0.65, 1.35) * (1 + torch.empty(n, 3, 1, 1, device=x.device).uniform_(-0.1, 0.1))   # terang dan warna lampu
    x = (x - x.mean((1, 2, 3), keepdim=True)) * b(0.7, 1.3) + x.mean((1, 2, 3), keepdim=True)    # kontras
    abu = x.mean(1, keepdim=True); x = (x - abu) * b(0.6, 1.4) + abu                             # kejenuhan warna
    if torch.rand(1) < 0.2:                                                                      # sedikit buram
        x = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="area"), size=224, mode="bilinear")
    cy, cx, s = (torch.randint(0, 224, (n,), device=x.device) for _ in range(3))
    s = (s % 60).view(n, 1, 1); g = torch.arange(224, device=x.device)
    tutup = ((g.view(1, -1, 1) - cy.view(n, 1, 1)).abs() < s) & ((g.view(1, 1, -1) - cx.view(n, 1, 1)).abs() < s)
    return x.clamp(0, 1).masked_fill(tutup.unsqueeze(1), 0.5)


@torch.no_grad()
def tebak(idx):
    model.eval(); keluar = []
    for i in idx.split(128):
        x = F.interpolate(X[i].float() / 255, size=224, mode="bilinear", antialias=True)
        with torch.autocast(alat, enabled=alat == "cuda"):
            keluar.append(model(normalkan(x))[0].float())
    return torch.cat(keluar)


def nilai(idx):
    z = tebak(idx); t = z.argmax(1)
    return F.cross_entropy(z, y[idx]).item(), (t == y[idx]).float().mean().item(), f1_score(y[idx].cpu(), t.cpu(), average="macro")


model = buat_model(a.nama, len(kelas), pralatih=True).to(alat)
skala = torch.amp.GradScaler(alat, enabled=alat == "cuda")
nama = a.nama + ("_acak" if a.acak else f"_lr{a.lr:g}")
riwayat, terbaik, mulai = [], -1, time.time()
KEPALA = 3
for ep in range(a.epoch):
    if ep in (0, KEPALA):
        beku = ep == 0
        for w in model.badan.parameters(): w.requires_grad = not beku
        kelompok = [{"params": model.akhir.parameters(), "lr": 2e-3 if beku else a.lr * 3}]
        if not beku: kelompok.append({"params": model.badan.parameters(), "lr": a.lr})
        opt = torch.optim.AdamW(kelompok, weight_decay=0.05)
        langkah = (KEPALA if beku else a.epoch - KEPALA) * math.ceil(len(latih) / 64)
        jadwal = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in kelompok], total_steps=langkah, pct_start=0.15)
    model.train()
    model.badan.eval()                          # BatchNorm dibekukan di kedua tahap, memakai statistik ImageNet
    rugi = benar = 0
    for i in latih[torch.randperm(len(latih), device=alat)].split(64):
        with torch.no_grad(): x = normalkan(augmentasi(X[i].float() / 255))
        with torch.autocast(alat, enabled=alat == "cuda"):
            z = model(x)[0]; l = F.cross_entropy(z, y[i], weight=bobot, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True); skala.scale(l).backward()
        skala.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        skala.step(opt); skala.update(); jadwal.step()
        rugi += l.item() * len(i); benar += (z.argmax(1) == y[i]).sum().item()
    vl, va, vf = nilai(val)
    riwayat.append(dict(epoch=ep + 1, tahap=1 if ep < KEPALA else 2, loss_latih=rugi / len(latih), akurasi_latih=benar / len(latih),
                        loss_validasi=vl, akurasi_validasi=va, f1_validasi=vf))
    print(f"{nama} {ep + 1:2d}/{a.epoch} latih {rugi / len(latih):.3f}/{benar / len(latih):.3f} | val {vl:.3f} akurasi {va:.4f} F1 {vf:.4f} | {time.time() - mulai:.0f}s", flush=True)
    if vf > terbaik:
        terbaik = vf; torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, AKAR / f"model/{nama}.pt")
info = dict(nama=a.nama, lr=a.lr, epoch=a.epoch, acak=a.acak, f1_validasi_terbaik=terbaik, detik=round(time.time() - mulai), alat=torch.cuda.get_device_name() if alat == "cuda" else "cpu")
if a.acak:   # khusus kontrol: nilai uji dari pembagian acak, sebagai pembanding kebocoran
    model.load_state_dict(torch.load(AKAR / f"model/{nama}.pt")); model.float()
    uji = torch.from_numpy(np.where(bagian == "uji")[0]).to(alat)
    _, info["akurasi_uji_acak"], info["f1_uji_acak"] = nilai(uji)
json.dump(dict(info=info, riwayat=riwayat), open(AKAR / f"hasil/riwayat_{nama}.json", "w"), indent=1)
print("SELESAI", info)
