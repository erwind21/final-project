# 🌿 Rupa Rempah
### Klasifikasi Rempah-Rempah Indonesia dengan MobileNetV2 dan ResNet50 Berbasis Web

[![Live Demo](https://img.shields.io/badge/Live_Demo-Buka_web-F4B71C)](https://erwind21.github.io/final-project/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
![Akurasi](https://img.shields.io/badge/Akurasi_uji-96,5%25-2F6B4F)
![Model](https://img.shields.io/badge/Model-2-A62B1F)
![Kelas](https://img.shields.io/badge/Kelas-31-6B4A2B)

![Tampilan web Rupa Rempah](hasil/web_laptop.jpg)

---

## 📋 Daftar Isi
- [Gambaran Umum](#-gambaran-umum)
- [Live Demo](#-live-demo)
- [Fitur Web](#-fitur-web)
- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Performa Tiap Kelas](#-performa-tiap-kelas)
- [Analisis Kesalahan](#-analisis-kesalahan)
- [Uji Tambahan](#-uji-tambahan)
- [Kelebihan dan Kekurangan Model](#-kelebihan-dan-kekurangan-model)
- [Instalasi](#-instalasi)
- [Cara Memakai](#-cara-memakai)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi](#-teknologi)
- [Keterbatasan dan Pengembangan](#-keterbatasan-dan-pengembangan)
- [Referensi](#-referensi)
- [Pembuat](#-pembuat)

---

## 🎯 Gambaran Umum

Banyak rempah bentuknya mirip, misalnya jahe, lengkuas, kencur, dan kunyit. Rupa Rempah membantu mengenalinya: arahkan kamera ke rempah, lalu namanya muncul langsung.

**Tujuan proyek**
- Mengenali 30 rempah Indonesia, ditambah satu kelas "bukan rempah".
- Membandingkan model ringan (MobileNetV2) dengan model yang lebih besar (ResNet50).
- Mengukur akurasi dengan jujur, karena dataset ini berisi banyak foto kembar.

**Konteks akademik**
- Mata kuliah: Pembelajaran Mesin (Praktikum), Semester 7
- Kampus: Universitas Muhammadiyah Malang
- Jenis: Final Praktikum, tema Nature, data gambar

---

## 🌐 Live Demo

### 👉 https://erwind21.github.io/final-project/

Bisa dibuka di HP dan laptop tanpa memasang apa pun. Saat pertama dibuka, browser mengunduh model (total sekitar 50 MB).

| Hasil di HP | Halaman hasil model |
|---|---|
| <img src="hasil/web_hp.jpg" width="260" alt="Hasil tebakan jahe di HP"> | <img src="hasil/web_hasil.jpg" width="520" alt="Bagian hasil model di web"> |

---

## ✨ Fitur Web

| Fitur | Penjelasan |
|---|---|
| 📷 Kamera langsung | Tebakan berganti mengikuti benda di depan kamera (MobileNetV2) |
| 🖼️ Ambil atau unggah foto | Kedua model memeriksa foto yang sama, lalu hasilnya dirata-rata |
| 🔥 Peta panas (Grad-CAM) | Menunjukkan bagian foto yang paling mendorong tebakan |
| 🔎 Pembanding rempah mirip | Foto dan ciri dua rempah ditampilkan berdampingan kalau bentuknya mirip |
| 🤔 Bisa menjawab "belum yakin" | Muncul kalau nilai gabungan di bawah 74% |
| 🔒 Privasi | Foto diproses di perangkat pengguna dan tidak dikirim ke server |

---

## 📊 Dataset

- **Sumber:** [Indonesian Spices Dataset, Kaggle](https://www.kaggle.com/datasets/albertnathaniel12/indonesian-spices-dataset)
- **Jumlah awal:** 6.510 gambar, 31 kelas, 210 gambar per kelas
- **Ukuran input model:** 224 x 224 piksel

### Pembersihan data

| Tahap | Gambar |
|---|---|
| Gambar awal | 6.510 |
| Setelah kembar persis dibuang | 6.361 |
| Foto sama dengan dua label berbeda (dikeluarkan) | 43 |
| Kembaran foto uji dan validasi (tidak dipakai) | 592 |
| **Dipakai** | **5.726** |

### Pembagian data

| Latih | Validasi | Uji |
|---|---|---|
| 4.238 | 744 (24 per kelas) | 744 (24 per kelas) |

- Bingkai hitam dipotong dengan aturan yang sama untuk semua kelas.
- Foto yang sama (di-zoom, diputar, dicermin) dicari dengan ORB + RANSAC, lalu dimasukkan ke bagian data yang sama.
- Augmentasi dibuat acak saat training: zoom, putar, cermin, cahaya, warna, buram, dan sebagian tertutup. Tidak ada gambar tambahan yang disimpan.
- Label 744 foto uji diperiksa dengan bantuan AI: 20 ditandai salah dan 11 ragu. Foto itu tetap dihitung di nilai utama.
- Data latih tidak seimbang (59 sampai 161 foto per kelas), jadi training memakai bobot kelas.

<details>
<summary><b>Jumlah foto tiap kelas</b></summary>

| Kelas | Latih | Validasi | Uji |
|---|---|---|---|
| bawang bombai | 161 | 24 | 24 |
| bukan rempah | 160 | 24 | 24 |
| pala | 156 | 24 | 24 |
| daun kemangi | 154 | 24 | 24 |
| jahe | 154 | 24 | 24 |
| kemukus | 154 | 24 | 24 |
| saffron | 154 | 24 | 24 |
| bawang merah | 152 | 24 | 24 |
| kayu manis | 152 | 24 | 24 |
| kapulaga | 151 | 24 | 24 |
| vanili | 150 | 24 | 24 |
| daun ketumbar | 148 | 24 | 24 |
| jinten | 147 | 24 | 24 |
| wijen | 147 | 24 | 24 |
| kemiri | 146 | 24 | 24 |
| lada | 146 | 24 | 24 |
| kunyit | 145 | 24 | 24 |
| bawang putih | 144 | 24 | 24 |
| daun jeruk | 141 | 24 | 24 |
| lengkuas | 141 | 24 | 24 |
| kencur | 135 | 24 | 24 |
| kluwek | 133 | 24 | 24 |
| serai | 130 | 24 | 24 |
| biji ketumbar | 125 | 24 | 24 |
| adas | 123 | 24 | 24 |
| cengkeh | 122 | 24 | 24 |
| bunga lawang | 112 | 24 | 24 |
| daun salam | 105 | 24 | 24 |
| andaliman | 98 | 24 | 24 |
| kayu secang | 93 | 24 | 24 |
| asam jawa | 59 | 24 | 24 |

</details>

---

## 🧠 Arsitektur Model

Kedua model memakai bobot awal ImageNet (transfer learning) dan bagian akhir yang sama.

### 1️⃣ MobileNetV2

```
Gambar 224 x 224 x 3
        ↓
MobileNetV2 (bobot ImageNet)
        ↓
Peta fitur 7 x 7 x 1280
        ↓
Rata-rata global → Dropout 0,3
        ↓
Linear 31 kelas → Softmax
```

- Parameter: 2,3 juta, file web 9 MB
- Dirancang untuk perangkat kecil, jadi dipakai untuk kamera langsung

### 2️⃣ ResNet50

```
Gambar 224 x 224 x 3
        ↓
ResNet50 (bobot ImageNet)
        ↓
Peta fitur 7 x 7 x 2048
        ↓
Rata-rata global → Dropout 0,3
        ↓
Linear 31 kelas → Softmax
```

- Parameter: 23,6 juta, file web 24 MB setelah dikecilkan ke 8-bit
- Akurasi uji 95,8% sebelum dan 95,8% sesudah dikecilkan

### ⚙️ Training

| Pengaturan | Nilai |
|---|---|
| Tahap 1 | 3 epoch, badan model dibekukan, hanya lapisan akhir yang dilatih |
| Tahap 2 | 22 epoch, seluruh model dilatih pelan (fine-tuning), BatchNorm tetap beku |
| Optimizer | AdamW, weight decay 0,05, jadwal OneCycle |
| Loss | Cross entropy, label smoothing 0,1, bobot kelas |
| Batch | 64 |
| Perangkat | NVIDIA GeForce RTX 5050 Laptop GPU |

**Pemilihan learning rate** (memakai data validasi, bukan data uji)

| Model | Learning rate | F1 validasi | Dipilih |
|---|---|---|---|
| MobileNetV2 | 0,0001 | 93,8% |  |
| MobileNetV2 | 0,0003 | 94,4% | ✅ |
| ResNet50 | 0,0001 | 95,1% | ✅ |
| ResNet50 | 0,0003 | 94,1% |  |

---

## 📈 Perbandingan Performa

Nilai di bawah berasal dari 744 foto uji, memakai file model yang benar-benar dipakai web. Presisi, recall, dan F1 adalah rata-rata semua kelas (macro).

| Model | Akurasi | Presisi | Recall | F1 | Masuk 3 besar | Parameter | Ukuran web |
|---|---|---|---|---|---|---|---|
| **MobileNetV2** | 95,0% | 95,2% | 95,0% | 95,0% | 98,8% | 2,3 juta | 9 MB |
| **ResNet50** | 95,8% | 96,0% | 95,8% | 95,8% | 99,2% | 23,6 juta | 24 MB |
| **Gabungan** | 96,5% | 96,7% | 96,5% | 96,5% | 99,3% | - | 33 MB |

```
Akurasi uji
MobileNetV2  ████████████████████████  95,0%
ResNet50     ████████████████████████  95,8%
Gabungan     ████████████████████████  96,5%
```

### Kurva training
![Kurva training](hasil/kurva_training.png)

### Model mana yang lebih baik?
ResNet50 unggul 0,8 poin, tetapi rentang 95%-nya dari -0,5 sampai 2,2 poin (bootstrap 5.000 kali). Rentang itu melewati nol, jadi **selisihnya bisa saja kebetulan**. Menggabungkan keduanya memberi akurasi tertinggi pada data uji ini.

---

## 🎯 Performa Tiap Kelas

- **F1 terendah (gabungan):** biji ketumbar, adas, kunyit
- **F1 sempurna (gabungan):** bawang bombai, bawang merah, bawang putih, jahe, kemukus, saffron, serai, vanili

![F1 tiap kelas](hasil/f1_per_kelas.png)

<details>
<summary><b>Tabel lengkap 31 kelas, diurutkan dari F1 gabungan terendah</b></summary>

| Kelas | MobileNetV2 presisi | recall | F1 | ResNet50 presisi | recall | F1 | Gabungan F1 |
|---|---|---|---|---|---|---|---|
| biji ketumbar | 0,88 | 0,88 | 0,88 | 0,92 | 0,92 | 0,92 | **0,92** |
| adas | 0,85 | 0,92 | 0,88 | 0,88 | 0,96 | 0,92 | **0,92** |
| kunyit | 0,86 | 1,00 | 0,92 | 0,89 | 1,00 | 0,94 | **0,92** |
| cengkeh | 1,00 | 0,88 | 0,93 | 1,00 | 0,88 | 0,93 | **0,93** |
| kencur | 0,91 | 0,83 | 0,87 | 1,00 | 0,83 | 0,91 | **0,93** |
| wijen | 0,96 | 0,92 | 0,94 | 0,96 | 0,92 | 0,94 | **0,94** |
| jinten | 0,91 | 0,88 | 0,89 | 0,95 | 0,83 | 0,89 | **0,94** |
| daun salam | 0,96 | 0,92 | 0,94 | 0,96 | 0,92 | 0,94 | **0,94** |
| kapulaga | 0,88 | 0,92 | 0,90 | 0,85 | 0,92 | 0,88 | **0,94** |
| bunga lawang | 0,96 | 0,92 | 0,94 | 1,00 | 0,96 | 0,98 | **0,96** |
| kayu secang | 1,00 | 0,92 | 0,96 | 1,00 | 0,92 | 0,96 | **0,96** |
| kemiri | 1,00 | 0,92 | 0,96 | 1,00 | 0,92 | 0,96 | **0,96** |
| bukan rempah | 0,91 | 0,88 | 0,89 | 0,92 | 0,96 | 0,94 | **0,96** |
| lengkuas | 0,96 | 0,92 | 0,94 | 0,96 | 1,00 | 0,98 | **0,96** |
| kayu manis | 0,92 | 1,00 | 0,96 | 0,96 | 1,00 | 0,98 | **0,96** |
| andaliman | 0,92 | 1,00 | 0,96 | 0,92 | 0,96 | 0,94 | **0,96** |
| lada | 0,92 | 0,96 | 0,94 | 0,88 | 0,96 | 0,92 | **0,96** |
| daun ketumbar | 1,00 | 0,96 | 0,98 | 1,00 | 0,96 | 0,98 | **0,98** |
| asam jawa | 1,00 | 1,00 | 1,00 | 1,00 | 0,96 | 0,98 | **0,98** |
| kluwek | 0,96 | 0,92 | 0,94 | 0,96 | 1,00 | 0,98 | **0,98** |
| daun jeruk | 0,96 | 1,00 | 0,98 | 1,00 | 1,00 | 1,00 | **0,98** |
| daun kemangi | 0,96 | 1,00 | 0,98 | 0,92 | 1,00 | 0,96 | **0,98** |
| pala | 0,89 | 1,00 | 0,94 | 1,00 | 1,00 | 1,00 | **0,98** |
| bawang merah | 1,00 | 1,00 | 1,00 | 1,00 | 0,96 | 0,98 | **1,00** |
| jahe | 1,00 | 0,96 | 0,98 | 0,96 | 1,00 | 0,98 | **1,00** |
| bawang bombai | 1,00 | 1,00 | 1,00 | 0,96 | 1,00 | 0,98 | **1,00** |
| bawang putih | 0,96 | 1,00 | 0,98 | 1,00 | 1,00 | 1,00 | **1,00** |
| kemukus | 1,00 | 1,00 | 1,00 | 0,92 | 1,00 | 0,96 | **1,00** |
| saffron | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** |
| serai | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** |
| vanili | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** |

</details>

---

## 🔍 Analisis Kesalahan

### Gabungan

**Pasangan yang salah lebih dari sekali**

| Label sebenarnya → tebakan | Foto |
|---|---|
| jinten → adas | 2 |

**Keyakinan model**

| | Nilai |
|---|---|
| Foto salah | 26 dari 744 |
| Rata-rata keyakinan saat benar | 95,6% |
| Rata-rata keyakinan saat salah | 65,6% |
| Salah dengan keyakinan rendah (< 60%) | 12 |
| Salah dengan keyakinan sedang (60–80%) | 2 |
| Salah dengan keyakinan tinggi (≥ 80%) | 12 |

![Analisis kesalahan Gabungan](hasil/kesalahan_gabungan.png)

![Contoh salah tebak Gabungan](hasil/contoh_salah_gabungan.jpg)

**Temuan**
- Dari 26 foto yang salah, **8 memang sudah ditandai salah atau ragu labelnya** saat pemeriksaan. Contohnya foto berlabel jinten yang isinya terlihat seperti adas.
- Tanpa foto yang labelnya ditandai, akurasi gabungan menjadi 97,5%.
- Kesalahan sisanya tersebar. Tidak ada satu pasangan yang mendominasi.

### Confusion matrix

| MobileNetV2 | ResNet50 |
|---|---|
| ![Confusion matrix MobileNetV2](hasil/confusion_mobilenetv2.png) | ![Confusion matrix ResNet50](hasil/confusion_resnet50.png) |

### MobileNetV2

**Pasangan yang salah lebih dari sekali**

| Label sebenarnya → tebakan | Foto |
|---|---|
| jinten → adas | 3 |
| adas → jinten | 2 |
| biji ketumbar → kapulaga | 2 |

**Keyakinan model**

| | Nilai |
|---|---|
| Foto salah | 37 dari 744 |
| Rata-rata keyakinan saat benar | 96,7% |
| Rata-rata keyakinan saat salah | 69,4% |
| Salah dengan keyakinan rendah (< 60%) | 14 |
| Salah dengan keyakinan sedang (60–80%) | 9 |
| Salah dengan keyakinan tinggi (≥ 80%) | 14 |

![Analisis kesalahan MobileNetV2](hasil/kesalahan_mobilenetv2.png)

![Contoh salah tebak MobileNetV2](hasil/contoh_salah_mobilenetv2.jpg)

**Temuan:** saat salah, keyakinan MobileNetV2 turun cukup jauh (96,7% menjadi 69,4%). Ini membantu web mengenali tebakan yang meragukan.

### ResNet50

**Pasangan yang salah lebih dari sekali**

| Label sebenarnya → tebakan | Foto |
|---|---|
| jinten → adas | 3 |
| daun salam → daun kemangi | 2 |
| kemiri → kapulaga | 2 |

**Keyakinan model**

| | Nilai |
|---|---|
| Foto salah | 31 dari 744 |
| Rata-rata keyakinan saat benar | 96,3% |
| Rata-rata keyakinan saat salah | 76,1% |
| Salah dengan keyakinan rendah (< 60%) | 8 |
| Salah dengan keyakinan sedang (60–80%) | 8 |
| Salah dengan keyakinan tinggi (≥ 80%) | 15 |

![Analisis kesalahan ResNet50](hasil/kesalahan_resnet50.png)

![Contoh salah tebak ResNet50](hasil/contoh_salah_resnet50.jpg)

**Temuan:** ResNet50 lebih jarang salah, tetapi saat salah ia lebih yakin (76,1%) daripada MobileNetV2.

---

## 🧪 Uji Tambahan

### 1. Pengaruh foto kembar
Resep MobileNetV2 yang sama dilatih dengan pembagian acak biasa.

| Pembagian data | Akurasi uji |
|---|---|
| Acak biasa, foto kembar bisa ada di latih dan uji | 97,2% |
| Foto kembar dipisahkan (dipakai di proyek ini) | 95,0% |

Foto kembar membuat nilai terlihat lebih tinggi. Foto uji keduanya berbeda, jadi selisih ini hanya perkiraan.

### 2. Apakah model menebak dari bingkai?
Banyak foto "bukan rempah" aslinya punya bingkai hitam. Bingkai lalu ditambahkan ke foto rempah yang sudah ditebak benar.

| Model | Bingkai | Foto | Berubah jadi "bukan rempah" | Tebakan berubah |
|---|---|---|---|---|
| MobileNetV2 | hitam | 686 | 0,3% | 2,2% |
| MobileNetV2 | putih | 686 | 0,1% | 2,2% |
| ResNet50 | hitam | 690 | 0,0% | 2,6% |
| ResNet50 | putih | 690 | 0,0% | 2,8% |

Hampir tidak ada yang berubah menjadi "bukan rempah", jadi model tidak bergantung pada bingkai.

### 3. Batas yakin
Batas 74% dipilih supaya tebakan yang lolos minimal 98% benar di data validasi. Pada data uji, 93,5% foto lolos dan 98,3% di antaranya benar.

### 4. Foto dari luar dataset

| | MobileNetV2 | ResNet50 | Gabungan |
|---|---|---|---|
| 54 foto Flickr dan Wikimedia Commons (17 kelas) | 81,5% | 87,0% | 87,0% |

Nilainya lebih rendah daripada di data uji. Jumlah fotonya sedikit dan belum mencakup jahe, kunyit, kencur, dan lengkuas, jadi ini hanya gambaran.

### 5. Tes kamera HP dengan rempah asli
| Rempah asli | Jawaban web | Dugaan penyebab |
|---|---|---|
| Biji pala bercangkang hitam | Kluwek, 76% (salah) | Sebagian besar foto latih pala sudah dikupas dan cokelat, sedangkan warna hitam umum di kelas kluwek |
| Sepotong kulit kayu manis tebal dan kasar | Belum yakin: jahe 37%, kencur 17%, kayu manis 12% | Sebagian besar foto latih kayu manis berupa batang tergulung yang halus |

Karena temuan ini, web menampilkan pembanding untuk rempah yang mirip, dan menampilkan semua calon saat belum yakin.

---

## 📐 Kelebihan dan Kekurangan Model

| Model | ✅ Kelebihan | ⚠️ Kekurangan | 💡 Cocok untuk |
|---|---|---|---|
| **MobileNetV2** | Kecil (9 MB) dan cepat, akurasinya dekat dengan ResNet50 | Turun paling banyak pada foto dari luar dataset | Kamera langsung di HP |
| **ResNet50** | Akurasi tunggal tertinggi, lebih baik pada foto luar | 24 MB, dan lebih yakin saat salah | Memeriksa satu foto |
| **Gabungan** | Akurasi uji tertinggi, kesalahan paling sedikit | Harus menjalankan dua model | Hasil akhir di web |

---

## 🚀 Instalasi

### Menjalankan web
Hanya butuh Python 3 dan browser.

```bash
git clone https://github.com/erwind21/final-project.git
cd final-project
python -m http.server 8000 --directory docs
```

Buka http://localhost:8000. Kamera hanya bisa dipakai lewat `localhost` atau alamat `https`.

### Training ulang
Disarankan memakai GPU NVIDIA.

```bash
pip install -r requirements.txt
python training/1_siapkan_data.py <folder_gambar_bersih> <pembagian_colab.csv> <cek_label_uji.csv> <usulan_label_uji.csv>
powershell -File training/latih_semua.ps1
```

Folder gambar bersih dibuat oleh `training/0_bersihkan_data_colab.ipynb` di Google Colab. Pembagian data yang dipakai tersimpan di `data/pembagian.csv`.

---

## 💻 Cara Memakai

1. Buka [live demo](https://erwind21.github.io/final-project/).
2. Tekan **Nyalakan kamera**, lalu izinkan akses kamera. Tidak ada rempah? Pilih salah satu foto contoh.
3. Penuhi kotak dengan satu jenis rempah, pakai cahaya terang dan latar polos.
4. Tekan **Ambil foto** untuk melihat hasil kedua model.
5. Nyalakan atau matikan **Peta panas** untuk melihat bagian yang diperhatikan model.

---

## 📁 Struktur Proyek

```
final-project/
├── docs/                             # Web (GitHub Pages)
│   ├── index.html, style.css         # Halaman dan tampilan
│   ├── app.js                        # Kamera, tebakan, peta panas
│   ├── olah.js                       # Potong bingkai dan ubah ukuran
│   ├── data.json                     # Info rempah dan hasil model
│   ├── model/                        # Model ONNX
│   ├── lib/                          # ONNX Runtime Web
│   └── acuan/, contoh/               # Foto acuan dan foto contoh
├── training/
│   ├── 0_bersihkan_data_colab.ipynb  # Cek dan bersihkan dataset
│   ├── 1_siapkan_data.py             # Siapkan data latih, validasi, uji
│   ├── 2_latih.py                    # Training
│   ├── 3_ekspor.py                   # Ubah ke ONNX
│   ├── 4_evaluasi.py                 # Nilai data uji
│   ├── 5_data_web.py                 # Data untuk web
│   ├── 6_analisis_kesalahan.py       # Grafik kesalahan
│   ├── model.py                      # Arsitektur
│   └── latih_semua.ps1               # Menjalankan semuanya
├── data/pembagian.csv                # Pembagian data
├── hasil/                            # Metrik, grafik, notebook analisis
├── requirements.txt
└── README.md
```

---

## 🔧 Teknologi

| Bagian | Alat |
|---|---|
| Training | PyTorch, torchvision |
| Pembersihan data | OpenCV, Pillow, Google Colab |
| Evaluasi dan grafik | scikit-learn, pandas, Matplotlib |
| Model di browser | ONNX, ONNX Runtime Web |
| Web | HTML, CSS, JavaScript (custom web) |
| Hosting | GitHub Pages |

---

## 🔮 Keterbatasan dan Pengembangan

**Keterbatasan**
- Pala yang masih bercangkang hitam bisa ditebak kluwek.
- Kulit kayu manis yang tebal dan kasar sulit dikenali.
- Kelas kemukus tercampur banyak foto lada hitam, jadi lada hitam bisa ditebak kemukus.
- Sekitar sepertiga kelas jinten adalah jintan hitam, dan kelas lada hampir seluruhnya lada putih.
- Data latih asam jawa paling sedikit (59 foto).
- Tebakan tidak boleh dipakai untuk menentukan apakah tanaman aman dimakan.

**Pengembangan berikutnya**
- Menambah foto pala bercangkang, kulit kayu manis tebal, dan foto kamera HP dari pasar.
- Memperbaiki label kemukus, lada, dan jinten, lalu melatih ulang.
- Menguji lebih banyak foto dari luar dataset.

---

## 📚 Referensi

- Albert Nathaniel. *Indonesian Spices Dataset*. [Kaggle](https://www.kaggle.com/datasets/albertnathaniel12/indonesian-spices-dataset).
- Sandler, M., dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [arXiv](https://arxiv.org/abs/1801.04381)
- He, K., dkk. (2016). *Deep Residual Learning for Image Recognition*. CVPR. [arXiv](https://arxiv.org/abs/1512.03385)
- Selvaraju, R. R., dkk. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV. [arXiv](https://arxiv.org/abs/1610.02391)
- Rublee, E., dkk. (2011). *ORB: An Efficient Alternative to SIFT or SURF*. ICCV.

---

## 👤 Pembuat

**Erwin Dinata** ([@erwind21](https://github.com/erwind21)), Universitas Muhammadiyah Malang

- Live demo: https://erwind21.github.io/final-project/
- Repo: https://github.com/erwind21/final-project
