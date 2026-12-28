// Pengolahan gambar. Langkahnya dibuat sama dengan yang dipakai saat training.
const UKURAN = 224;

export function softmax(z, suhu = 1) {
  const m = Math.max(...z), e = Array.from(z, (v) => Math.exp((v - m) / suhu)), s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Potong bingkai hitam: baris/kolom yang 98% pikselnya hampir hitam dianggap bingkai.
export function potongBingkai(c) {
  const { width: w, height: h } = c, a = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  const terang = (x, y) => { const i = (y * w + x) * 4; return Math.max(a[i], a[i + 1], a[i + 2]) >= 25; };
  const batas = (n, m, ambil) => {
    let awal = -1, akhir = -1;
    for (let i = 0; i < n; i++) {
      let t = 0;
      for (let j = 0; j < m; j++) t += ambil(i, j);
      if (t > m * 0.02) { if (awal < 0) awal = i; akhir = i + 1; }
    }
    return awal < 0 ? [0, n] : [awal, akhir];
  };
  const [atas, bawah] = batas(h, w, (y, x) => terang(x, y));
  const [kiri, kanan] = batas(w, bawah - atas, (x, y) => terang(x, y + atas));
  const lebar = kanan - kiri, tinggi = bawah - atas;
  if (1 - (lebar * tinggi) / (w * h) < 0.01 || tinggi < 0.25 * h || lebar < 0.25 * w) return c;
  const k = document.createElement("canvas"); k.width = lebar; k.height = tinggi;
  k.getContext("2d", { willReadFrequently: true }).drawImage(c, kiri, atas, lebar, tinggi, 0, 0, lebar, tinggi);
  return k;
}

// Ubah ukuran satu arah dengan rata-rata berbobot, seperti resize antialias di PyTorch.
function kecilkan(asal, lebar, tinggi, tujuan) {
  const skala = lebar / tujuan, jangkau = Math.max(1, skala), keluar = new Float32Array(tujuan * tinggi * 3);
  for (let x = 0; x < tujuan; x++) {
    const pusat = (x + 0.5) * skala, dari = Math.max(0, Math.floor(pusat - jangkau)), ke = Math.min(lebar, Math.ceil(pusat + jangkau)), bobot = [];
    let jumlah = 0;
    for (let i = dari; i < ke; i++) { const b = Math.max(0, 1 - Math.abs((i + 0.5 - pusat) / jangkau)); bobot.push(b); jumlah += b; }
    for (let y = 0; y < tinggi; y++) for (let k = 0; k < 3; k++) {
      let s = 0;
      for (let i = dari; i < ke; i++) s += asal[(y * lebar + i) * 3 + k] * bobot[i - dari];
      keluar[(x * tinggi + y) * 3 + k] = s / jumlah;      // hasilnya ditukar baris-kolom untuk putaran kedua
    }
  }
  return keluar;
}

// Kanvas -> angka 0-1 ukuran 3 x 224 x 224
export function keTensor(c) {
  const { width: w, height: h } = c, a = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data, rgb = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < a.length; i += 4) { rgb[j++] = a[i]; rgb[j++] = a[i + 1]; rgb[j++] = a[i + 2]; }
  const hasil = kecilkan(kecilkan(rgb, w, h, UKURAN), h, UKURAN, UKURAN), t = new Float32Array(3 * UKURAN * UKURAN);
  for (let i = 0; i < UKURAN * UKURAN; i++) for (let k = 0; k < 3; k++) t[k * UKURAN * UKURAN + i] = hasil[i * 3 + k] / 255;
  return t;
}
