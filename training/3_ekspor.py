"""Mengubah model terbaik (F1 validasi tertinggi) ke ONNX supaya bisa dijalankan di browser.

MobileNetV2 disimpan apa adanya. ResNet50 dikecilkan ke 8-bit supaya muat diunggah ke GitHub.
"""
import json
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, pandas as pd, torch
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from model import DenganPeta, buat_model

AKAR = Path(__file__).resolve().parents[1]
WEB = AKAR / "docs/model"; WEB.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(AKAR / "data/pembagian.csv", keep_default_na=False)
kelas = sorted(d.kelas.unique())
X = np.load(AKAR / "data/gambar256.npy", mmap_mode="r")


def siap(idx):
    x = torch.from_numpy(X[np.sort(idx)].copy()).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=224, mode="bilinear", antialias=True).numpy()


class Kalibrasi(CalibrationDataReader):      # contoh gambar latih untuk menentukan rentang angka 8-bit
    def __init__(self, idx): self.isi = iter([{"gambar": siap(np.array([i]))} for i in idx])
    def get_next(self): return next(self.isi, None)


terpilih = {}
for nama in ("mobilenetv2", "resnet50"):
    calon = [json.load(open(f))["info"] | {"file": f.stem.replace("riwayat_", "")} for f in (AKAR / "hasil").glob(f"riwayat_{nama}_lr*.json")]
    baik = max(calon, key=lambda c: c["f1_validasi_terbaik"]); terpilih[nama] = baik
    m = buat_model(nama, len(kelas)); m.load_state_dict(torch.load(AKAR / f"model/{baik['file']}.pt", map_location="cpu")); m.float().eval()
    penuh = AKAR / f"model/{nama}.onnx"
    torch.onnx.export(DenganPeta(m).eval(), torch.zeros(1, 3, 224, 224), str(penuh), input_names=["gambar"], output_names=["skor", "peta"],
                      dynamic_axes={"gambar": {0: "n"}, "skor": {0: "n"}, "peta": {0: "n"}}, opset_version=17, dynamo=False)
    if nama == "mobilenetv2":
        (WEB / f"{nama}.onnx").write_bytes(penuh.read_bytes())
    else:
        siapq = AKAR / f"model/{nama}_siap.onnx"; quant_pre_process(str(penuh), str(siapq))
        latih = np.where(d.bagian == "latih")[0]
        quantize_static(str(siapq), str(WEB / f"{nama}.onnx"), Kalibrasi(np.random.default_rng(1).choice(latih, 124, replace=False)),
                        quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
        siapq.unlink()
    print(nama, baik, "| ukuran web:", round((WEB / f"{nama}.onnx").stat().st_size / 1e6, 1), "MB", flush=True)
json.dump(terpilih, open(AKAR / "hasil/model_terpilih.json", "w"), indent=1)
json.dump(kelas, open(WEB / "kelas.json", "w"), ensure_ascii=False)
