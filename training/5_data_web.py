"""Menyusun docs/data.json (angka, temuan, dan info rempah) dari hasil evaluasi."""
import json
from pathlib import Path
import pandas as pd

AKAR = Path(__file__).resolve().parents[1]
m = json.load(open(AKAR / "hasil/metrik.json")); info = json.load(open(AKAR / "training/info_rempah.json", encoding="utf-8"))
per = pd.read_csv(AKAR / "hasil/f1_per_kelas.csv"); t = pd.read_csv(AKAR / "hasil/tebakan_uji.csv", keep_default_na=False)
kelas = json.load(open(AKAR / "docs/model/kelas.json"))
p = lambda v: f"{v * 100:.1f}".replace(".", ",") + "%"
a, b, g, y, k = m["mobilenetv2"], m["resnet50"], m["gabungan"], m["batas_yakin"], m["kontrol_acak"]
lo, hi = m["selisih_resnet_minus_mobilenet"]["rentang95"]; nyata = lo > 0 or hi < 0
salah = t[t.gabungan != t.kelas]; pasang = (salah.kelas + " ditebak " + salah.gabungan).value_counts()
ulang = ", ".join(f"{i} ({v} foto)" for i, v in pasang.items() if v > 1)
lemah = per.sort_values("f1_gabungan").kelas.head(3).tolist()
temuan = [
    dict(judul="Foto kembar membuat nilai terlihat lebih tinggi", isi=f"Banyak foto di dataset ini sama, hanya diperbesar atau dicermin. Dengan pembagian acak biasa, MobileNetV2 mendapat <strong>{p(k['akurasi_uji_acak'])}</strong>. Setelah foto kembar dipisahkan, nilainya <strong>{p(a['semua']['akurasi'])}</strong>. Angka kedua lebih jujur."),
    dict(judul="Model kecil atau besar?", isi=f"Selisih akurasi ResNet50 dan MobileNetV2 adalah <strong>{p(b['semua']['akurasi'] - a['semua']['akurasi']).rstrip("%")} poin</strong>. " + ("Selisih ini cukup besar untuk tidak dianggap kebetulan. " if nyata else "Dengan 744 foto uji, selisih sekecil ini bisa saja kebetulan. ") + "MobileNetV2 lebih kecil dan cepat, jadi dipakai untuk kamera langsung."),
    dict(judul="Yang masih sering tertukar", isi=f"Kelas dengan F1 terendah adalah {lemah[0]}, {lemah[1]}, dan {lemah[2]}. Dari {len(t)} foto uji, gabungan kedua model salah {len(salah)} kali. Kesalahannya tersebar; yang berulang hanya {ulang}."),
    dict(judul="Boleh menjawab belum yakin", isi=f"Jika nilai gabungan di bawah {round(y['batas'] * 100)}%, halaman ini berkata belum yakin. Tebakan yang lolos batas benar <strong>{p(y['akurasi_uji_lolos'])}</strong>, dan itu mencakup {p(y['bagian_uji_lolos'])} foto uji."),
]
per_kelas = [dict(kelas=r.kelas, m=r.f1_mobilenetv2, r=r.f1_resnet50) for r in per.sort_values("f1_gabungan", ascending=False).itertuples()]
json.dump(dict(kelas=kelas, **info, metrik=m | {"jumlah_uji": int((t.kelas != "").sum())}, temuan=temuan, per_kelas=per_kelas), open(AKAR / "docs/data.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for x in temuan: print("-", x["judul"], "|", x["isi"])
print(pasang.head(12).to_string())
