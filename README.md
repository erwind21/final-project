# Rupa Rempah

Klasifikasi rempah-rempah Indonesia dari foto atau kamera, memakai MobileNetV2 dan ResNet50. Final Praktikum Machine Learning, Universitas Muhammadiyah Malang.

**Live demo:** https://erwind21.github.io/final-project/

## 1. Deskripsi proyek

Banyak rempah bentuknya mirip, misalnya jahe, lengkuas, kencur, dan kunyit. Web ini membantu mengenalinya: arahkan kamera ke rempah, lalu namanya muncul langsung.

Tujuan proyek:
- mengenali 30 rempah Indonesia, ditambah satu kelas "bukan rempah";
- membandingkan model ringan (MobileNetV2) dengan model yang lebih besar (ResNet50);
- mengukur akurasi dengan jujur, karena dataset ini berisi banyak foto kembar.

### Fitur web
- **Kamera langsung:** tebakan berganti mengikuti benda di depan kamera (MobileNetV2).
- **Ambil atau unggah foto:** kedua model memeriksa foto yang sama, lalu hasilnya dirata-rata.
- **Peta panas (Grad-CAM):** menunjukkan bagian foto yang paling mendorong tebakan.
- **Foto acuan**, ciri, kegunaan, dan daftar rempah yang sering tertukar.
- **Berani bilang belum yakin** jika nilainya di bawah 74%.
- Foto diproses di perangkat pengguna dan tidak dikirim ke server.

## 2. Cara menjalankan

Web (tidak perlu memasang apa pun selain Python):

```bash
git clone https://github.com/erwind21/final-project.git
cd final-project
python -m http.server 8000 --directory docs
```

Buka http://localhost:8000. Kamera hanya bisa dipakai lewat `localhost` atau alamat `https`.

Training ulang (disarankan memakai GPU NVIDIA):

```bash
pip install -r requirements.txt
python training/1_siapkan_data.py <folder_gambar_bersih> <pembagian_colab.csv> <cek_label_uji.csv> <usulan_label_uji.csv>
powershell -File training/latih_semua.ps1
```

Folder gambar bersih dibuat oleh `training/0_bersihkan_data_colab.ipynb`. Pembagian data yang dipakai ada di `data/pembagian.csv`.

## 3. Dataset

[Indonesian Spices Dataset](https://www.kaggle.com/datasets/albertnathaniel12/indonesian-spices-dataset) dari Kaggle: 6.510 gambar, 31 kelas.

| Tahap | Gambar |
|---|---|
| Gambar awal | 6.510 |
| Setelah kembar persis dibuang | 6.361 |
| Foto sama dengan dua label berbeda (dikeluarkan) | 43 |
| Kembaran foto uji dan validasi (tidak dipakai) | 592 |
| **Dipakai** | **5.726** (latih 4.238, validasi 744, uji 744) |

- Bingkai hitam dipotong dengan aturan yang sama untuk semua kelas.
- Foto yang sama (di-zoom, diputar, dicermin) dicari dengan pencocokan titik ORB + RANSAC, lalu dimasukkan ke bagian data yang sama.
- Augmentasi dibuat acak saat training (zoom, putar, cermin, cahaya, warna, buram, sebagian tertutup). Tidak ada gambar tambahan yang disimpan, dan tiap epoch hanya memuat satu versi dari setiap foto latih.
- Label 744 foto uji diperiksa dengan bantuan AI: 20 ditandai salah dan 11 ragu. Foto itu tetap dihitung di nilai utama; nilai tanpa foto tersebut ditampilkan terpisah.

## 4. Deskripsi model

Kedua model memakai bobot awal ImageNet, lalu rata-rata global, dropout 0,3, dan satu lapisan linear untuk 31 kelas. Input 224 x 224.

1. **Tahap 1 (3 epoch):** badan model dibekukan, hanya lapisan akhir yang dilatih.
2. **Tahap 2 (22 epoch):** seluruh model dilatih pelan (fine-tuning). BatchNorm tetap dibekukan.

Pengaturan lain: AdamW, label smoothing 0,1, bobot kelas, dan jadwal learning rate OneCycle. Learning rate dipilih dari data **validasi**:

| Model | Learning rate | F1 validasi |
|---|---|---|
| MobileNetV2 | 0.0001 | 93,8% |
| MobileNetV2 | 0.0003 | 94,4% (dipilih) |
| ResNet50 | 0.0001 | 95,1% (dipilih) |
| ResNet50 | 0.0003 | 94,1% |

Untuk web, model diubah ke ONNX dan dijalankan di browser dengan ONNX Runtime Web. ResNet50 dikecilkan ke 8-bit; akurasi ujinya 95,8% sebelum dan 95,8% sesudah dikecilkan. Tabel di bawah menilai file yang benar-benar dipakai web.

## 5. Hasil dan analisis

| Model | Akurasi | Presisi | Recall | F1 | Masuk 3 besar | Akurasi tanpa label keliru | Ukuran di web |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 95,0% | 95,2% | 95,0% | 95,0% | 98,8% | 96,1% | 9 MB |
| ResNet50 | 95,8% | 96,0% | 95,8% | 95,8% | 99,2% | 96,6% | 24 MB |
| Gabungan (rata-rata) | 96,5% | 96,7% | 96,5% | 96,5% | 99,3% | 97,5% | - |

Presisi, recall, dan F1 adalah rata-rata semua kelas (macro). Setiap kelas punya 24 foto uji.

![Kurva training](hasil/kurva_training.png)

### Foto kembar membuat nilai terlihat lebih tinggi
Resep training MobileNetV2 yang sama dijalankan dengan pembagian acak biasa. Akurasi ujinya **97,2%**, sedangkan dengan foto kembar dipisahkan **95,0%**. Kedua angka memakai foto uji yang berbeda, jadi ini perkiraan besar pengaruhnya, bukan ukuran pasti.

### Perbandingan model
Selisih akurasi ResNet50 dikurangi MobileNetV2 adalah 0,8 poin, dengan rentang 95% dari -0,5 sampai 2,2 poin (bootstrap 5.000 kali). Rentangnya melewati nol, jadi kami **tidak bisa** menyebut salah satu model pasti lebih akurat. MobileNetV2 jauh lebih kecil, sehingga dipakai untuk kamera langsung.

### Kelas yang sulit
F1 gabungan terendah: biji ketumbar (91,7%), adas (92,0%), kunyit (92,3%), cengkeh (93,3%), kencur (93,3%).

Model gabungan salah pada 26 dari 744 foto uji. Kesalahannya tersebar; pasangan yang terjadi lebih dari sekali:

| Label sebenarnya → tebakan | Foto |
|---|---|
| jinten → adas | 2 |

![F1 tiap kelas](hasil/f1_per_kelas.png)

Confusion matrix lengkap: [MobileNetV2](hasil/confusion_mobilenetv2.png), [ResNet50](hasil/confusion_resnet50.png).

### Batas yakin
Batas 74% dipilih dari data validasi, supaya tebakan yang lolos minimal 98% benar di sana. Pada data uji, 93,5% foto lolos batas ini dan 98,3% di antaranya benar. Di bawah batas, hanya 70,8% yang benar.

### Apakah model menebak dari bingkai?
Banyak foto "bukan rempah" aslinya punya bingkai hitam. Untuk mengujinya, bingkai ditambahkan ke foto rempah yang sudah ditebak benar:

| Model | Bingkai | Foto rempah yang diuji | Berubah jadi "bukan rempah" | Tebakan berubah |
|---|---|---|---|---|
| MobileNetV2 | hitam | 686 | 0,3% | 2,2% |
| MobileNetV2 | putih | 686 | 0,1% | 2,2% |
| ResNet50 | hitam | 690 | 0,0% | 2,6% |
| ResNet50 | putih | 690 | 0,0% | 2,8% |

### Foto dari luar dataset
Pada 54 foto dari Flickr dan Wikimedia Commons (17 kelas), akurasinya MobileNetV2 81,5%, ResNet50 87,0%, dan gabungan 87,0%. Jumlahnya sedikit dan jahe, kunyit, kencur, serta lengkuas belum terwakili, jadi angka ini hanya gambaran.

## 6. Keterbatasan
- Kelas **kemukus** tercampur banyak foto lada hitam, dan sekitar sepertiga kelas **jinten** adalah jintan hitam. Lada hitam bisa ditebak sebagai kemukus.
- Kelas lada hampir seluruhnya berisi lada putih.
- **Pala bercangkang hitam bisa ditebak kluwek.** Ini ditemukan saat uji kamera HP: sebagian besar foto latih pala sudah dikupas dan berwarna cokelat, sedangkan warna hitam umum di kelas kluwek. Web menampilkan foto dan ciri pembanding saat tebakan kedua adalah rempah yang mirip.
- Data latih asam jawa paling sedikit (59 foto).
- Tebakan bukan dasar untuk menentukan apakah tanaman aman dimakan.

## 7. Isi repo

| Folder | Isi |
|---|---|
| `docs/` | Web dan model ONNX (dipublikasikan lewat GitHub Pages) |
| `training/` | Kode pembersihan data, training, ekspor, dan evaluasi |
| `data/` | Pembagian data |
| `hasil/` | Metrik, grafik, tebakan tiap foto uji, dan notebook analisis |
