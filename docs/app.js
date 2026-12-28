import { potongBingkai, keTensor, softmax } from "./olah.js";

const $ = (id) => document.getElementById(id);
const persen = (x) => `${Math.round(x * 100)}%`;
const buat = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content; };
const NAMA = { mobilenetv2: "MobileNetV2", resnet50: "ResNet50" };

ort.env.wasm.wasmPaths = new URL("lib/", document.baseURI).href;
ort.env.wasm.numThreads = 1;          // GitHub Pages tidak mengizinkan banyak thread
ort.env.wasm.proxy = true;            // model berjalan di worker supaya halaman tidak macet

const data = await (await fetch("data.json")).json();
const { kelas, info, metrik } = data;
const sesi = {}, memuat = {};
let kamera = null, arah = "environment", putaran = 0, sumber = null;

function kabar(teks, salah = false) { $("kabar").textContent = teks; $("kabar").classList.toggle("salah", salah); }

function muat(nama) {
  memuat[nama] ??= ort.InferenceSession.create(`model/${nama}.onnx`, { executionProviders: ["wasm"] })
    .then((s) => (sesi[nama] = s))
    .catch((e) => { memuat[nama] = null; throw e; });
  return memuat[nama];
}

async function tebak(nama, tensor) {
  const s = await muat(nama);
  const mulai = performance.now();
  const keluar = await s.run({ gambar: new ort.Tensor("float32", tensor.slice(), [1, 3, 224, 224]) });
  return { p: softmax(keluar.skor.data, metrik.suhu[nama]), peta: keluar.peta.data, ms: performance.now() - mulai };
}

/* ---------- Kamera ---------- */
async function nyalakan() {
  matikan();
  const giliran = ++putaran;
  if (!navigator.mediaDevices?.getUserMedia) return kabar("Browser ini tidak bisa membuka kamera. Pakai tombol Pilih foto.", true);
  try {
    const aliran = await navigator.mediaDevices.getUserMedia({ video: { facingMode: arah, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
    if (giliran !== putaran) return aliran.getTracks().forEach((t) => t.stop());
    kamera = aliran;
  } catch (e) {
    const pesan = { NotAllowedError: "Izin kamera ditolak. Izinkan kamera di pengaturan browser, atau pakai Pilih foto.", NotFoundError: "Kamera tidak ditemukan. Pakai tombol Pilih foto." };
    return kabar(pesan[e.name] ?? "Kamera sedang dipakai aplikasi lain. Tutup aplikasinya, lalu coba lagi.", true);
  }
  const v = $("video"); v.srcObject = kamera; await v.play();
  $("layar").dataset.mode = "kamera";
  $("layar").dataset.cermin = kamera.getVideoTracks()[0].getSettings().facingMode === "user" ? "ya" : "tidak";
  $("l-nama").textContent = "Mencari rempah"; $("l-persen").textContent = "";
  tombol("kamera"); $("hasil").hidden = true; $("petunjuk").hidden = false;
  kabar(sesi.mobilenetv2 ? "" : "Menyiapkan model…");
  const alat = await navigator.mediaDevices.enumerateDevices();
  $("balik").hidden = alat.filter((a) => a.kind === "videoinput").length < 2;
  pantau(giliran);
}
function matikan() { putaran++; kamera?.getTracks().forEach((t) => t.stop()); kamera = null; }

function kotakTengah(v) {
  const s = Math.min(v.videoWidth, v.videoHeight), c = document.createElement("canvas");
  c.width = c.height = Math.min(512, s);
  const x = c.getContext("2d", { willReadFrequently: true }); x.imageSmoothingQuality = "high";
  x.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, c.width, c.height);
  return c;
}

// Tebakan langsung: MobileNetV2 saja karena ringan. Rata-rata bergerak supaya namanya tidak berkedip.
async function pantau(giliran) {
  let halus = null;
  while (giliran === putaran && kamera) {
    if (!document.hidden && $("video").videoWidth) {
      try {
        const { p } = await tebak("mobilenetv2", keTensor(kotakTengah($("video"))));
        if (giliran !== putaran) return;
        kabar("");
        halus = halus ? halus.map((h, i) => h * 0.65 + p[i] * 0.35) : Array.from(p);
        const i = halus.indexOf(Math.max(...halus)), yakin = halus[i] >= 0.5;
        $("l-nama").textContent = !yakin ? "Belum yakin, dekatkan" : kelas[i] === "bukan rempah" ? "Bukan rempah" : kelas[i];
        $("l-persen").textContent = yakin ? persen(halus[i]) : "";
      } catch (e) { console.error(e); return kabar("Model gagal dimuat. Periksa internet, lalu muat ulang halaman.", true); }
    }
    await new Promise((r) => setTimeout(r, 120));
  }
}

/* ---------- Periksa satu foto ---------- */
async function periksa(kanvas) {
  matikan();
  const giliran = putaran;
  sumber = potongBingkai(kanvas);
  const f = $("foto"), x = f.getContext("2d");
  x.fillStyle = "#231A12"; x.fillRect(0, 0, 640, 640);
  const r = Math.min(640 / sumber.width, 640 / sumber.height), w = sumber.width * r, h = sumber.height * r;
  x.imageSmoothingQuality = "high"; x.drawImage(sumber, (640 - w) / 2, (640 - h) / 2, w, h);
  $("panas").getContext("2d").clearRect(0, 0, 640, 640);
  $("layar").dataset.mode = "foto"; tombol("foto"); $("petunjuk").hidden = true; $("hasil").hidden = true;
  kabar(sesi.resnet50 ? "Memeriksa foto…" : "Memeriksa foto. ResNet50 diunduh sekali saja (sekitar 25 MB)…");
  try {
    const t = keTensor(sumber);
    const keluar = { mobilenetv2: await tebak("mobilenetv2", t) };
    if (giliran !== putaran) return;
    try { keluar.resnet50 = await tebak("resnet50", t); } catch (e) { console.error(e); }
    if (giliran !== putaran) return;
    kabar(keluar.resnet50 ? "" : "ResNet50 gagal diunduh. Hasil ini dari MobileNetV2 saja.", !keluar.resnet50);
    tampil(keluar, [(640 - w) / 2, (640 - h) / 2, w, h]);
  } catch (e) { console.error(e); kabar("Foto gagal diperiksa. Periksa internet, lalu coba lagi.", true); }
}

function tampil(keluar, letak) {
  const model = Object.keys(keluar);
  const p = kelas.map((_, i) => model.reduce((s, m) => s + keluar[m].p[i], 0) / model.length);
  const urut = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const [nilai, juara] = urut[0], nama = kelas[juara], d = info[nama];
  const yakin = nilai >= metrik.batas_yakin.batas, bukan = nama === "bukan rempah";
  // Pembanding ditampilkan kalau tebakan kedua minimal 10%, atau memang rempah yang mirip
  const [nilai2, kedua] = urut[1], dekat = nilai2 >= 0.1, kembar = !!d && (d.mirip || "").split(", ").includes(kelas[kedua]);
  const d2 = !bukan && (dekat || kembar) ? info[kelas[kedua]] : null;
  // Belum yakin: jangan tulis satu nama besar-besar, tampilkan semua calonnya
  const ragu = !bukan && !yakin, calon = urut.map(([, i]) => kelas[i]).filter((c) => info[c]);
  const vonis = bukan
    ? ["ragu", "Benda ini sepertinya bukan salah satu dari 30 rempah yang dikenali."]
    : yakin && d2 && dekat ? ["ragu", `Kemungkinan ${nama} (${persen(nilai)}), tetapi bisa juga ${kelas[kedua]} (${persen(nilai2)}). Bandingkan cirinya di bawah.`]
    : yakin ? ["yakin", `Yakin, ${persen(nilai)}${d2 ? `. Bentuknya mirip ${kelas[kedua]}, jadi bandingkan cirinya di bawah.` : ""}`] : ["ragu", `Mungkin ${calon.join(" atau ")}. Coba foto lebih dekat, lebih terang, atau dari sisi lain.`];
  const baris = urut.map(([v, i]) => `<div><span>${kelas[i]}</span><span class="isi"><b style="width:${v * 100}%"></b></span><span>${persen(v)}</span></div>`).join("");
  const tabel = model.map((m) => {
    const i = keluar[m].p.indexOf(Math.max(...keluar[m].p));
    return `<tr><th scope="row">${NAMA[m]}</th><td>${kelas[i]}</td><td>${persen(keluar[m].p[i])}</td><td>${Math.round(keluar[m].ms)} ms</td></tr>`;
  }).join("");
  $("hasil").replaceChildren(buat(`
    <div class="nama"><h2>${bukan ? "Bukan rempah" : ragu ? "Belum yakin" : nama}</h2>${d && !ragu ? `<i>${d.latin}</i>` : ""}<p class="vonis ${vonis[0]}">${vonis[1]}</p></div>
    <div class="batang">${baris}</div>
    ${ragu ? `<div class="dua"><figure><canvas id="punya" width="320" height="320"></canvas><figcaption>Foto Anda</figcaption></figure>
      ${calon.map((c) => `<figure><img src="acuan/${info[c].foto}" alt="Foto acuan ${c}"><figcaption>Contoh ${c}</figcaption></figure>`).join("")}</div>
      <div class="info">${calon.map((c) => `<p><b>Ciri ${c}:</b> ${info[c].ciri}</p>`).join("")}</div>` : d ? `<div class="dua"><figure><canvas id="punya" width="320" height="320"></canvas><figcaption>Foto Anda</figcaption></figure>
      <figure><img src="acuan/${d.foto}" alt="Foto acuan ${nama}"><figcaption>Contoh ${nama}</figcaption></figure>
      ${d2 ? `<figure><img src="acuan/${d2.foto}" alt="Foto acuan ${kelas[kedua]}"><figcaption>Contoh ${kelas[kedua]}</figcaption></figure>` : ""}</div>
      <div class="info"><p><b>Ciri${d2 ? ` ${nama}` : ""}:</b> ${d.ciri}</p>${d2 ? `<p><b>Ciri ${kelas[kedua]}:</b> ${d2.ciri}</p>` : ""}<p><b>Dipakai untuk:</b> ${d.dipakai}</p>${d.mirip ? `<p><b>Sering tertukar:</b> ${d.mirip}</p>` : ""}</div>` : ""}
    <table class="model"><thead><tr><th>Model</th><th>Tebakan</th><th>Nilai</th><th>Waktu</th></tr></thead><tbody>${tabel}</tbody></table>`));
  $("hasil").hidden = false;
  if (d) { const s = Math.min(sumber.width, sumber.height); $("punya").getContext("2d").drawImage(sumber, (sumber.width - s) / 2, (sumber.height - s) / 2, s, s, 0, 0, 320, 320); }
  gambarPanas(model.map((m) => keluar[m].peta.slice(juara * 49, juara * 49 + 49)), letak);
  if (matchMedia("(max-width: 860px)").matches) $("jawab").scrollIntoView({ block: "start" });
}

// Peta panas: bagian foto yang mendorong tebakan. Rata-rata dari model yang dipakai.
function gambarPanas(peta, [x0, y0, w, h]) {
  const gabung = new Float32Array(49);
  for (const p of peta) { const m = Math.max(...p, 1e-6); p.forEach((v, i) => (gabung[i] += Math.max(v, 0) / m / peta.length)); }
  const kecil = new OffscreenCanvas(7, 7), k = kecil.getContext("2d"), g = k.createImageData(7, 7);
  gabung.forEach((v, i) => g.data.set([255, Math.round(225 * (1 - v)), 0, Math.round(200 * v ** 1.3)], i * 4));
  k.putImageData(g, 0, 0);
  const c = $("panas").getContext("2d"); c.clearRect(0, 0, 640, 640);
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = "high"; c.drawImage(kecil, x0, y0, w, h);
}

function tombol(mode) {
  $("jepret").hidden = mode !== "kamera"; $("ulang").hidden = mode !== "foto"; $("saklar").hidden = mode !== "foto";
  if (mode !== "kamera") $("balik").hidden = true;
}

async function dariBerkas(b) {
  if (!b) return;
  try {
    const g = await createImageBitmap(b), r = Math.min(1, 512 / Math.max(g.width, g.height)), c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(g.width * r)); c.height = Math.max(1, Math.round(g.height * r));
    const x = c.getContext("2d", { willReadFrequently: true }); x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
    x.imageSmoothingQuality = "high"; x.drawImage(g, 0, 0, c.width, c.height);
    await periksa(c);
  } catch { kabar("Berkas ini tidak bisa dibaca sebagai foto. Pakai JPG, PNG, atau WEBP.", true); }
}

$("nyala").onclick = $("ulang").onclick = nyalakan;
$("jepret").onclick = () => $("video").videoWidth && periksa(kotakTengah($("video")));
$("balik").onclick = () => { arah = arah === "user" ? "environment" : "user"; nyalakan(); };
$("berkas").onchange = (e) => { dariBerkas(e.target.files[0]); e.target.value = ""; };
$("lihat-panas").onchange = (e) => $("panas").classList.toggle("nyala", e.target.checked);
$("panas").classList.add("nyala");
for (const j of ["dragover", "dragleave", "drop"]) $("layar").addEventListener(j, (e) => {
  e.preventDefault(); $("layar").classList.toggle("tarik", j === "dragover");
  if (j === "drop") dariBerkas(e.dataTransfer.files[0]);
});
addEventListener("pagehide", matikan);

/* ---------- Isi halaman ---------- */
for (const c of data.contoh) {
  const b = buat(`<button type="button" aria-label="Coba foto ${c.nama}"><img src="contoh/${c.file}" alt="" loading="lazy"></button>`).firstChild;
  b.onclick = async () => dariBerkas(await (await fetch(`contoh/${c.file}`)).blob());
  $("contoh").append(b);
}
for (const [nama, d] of Object.entries(info)) {
  $("rak").append(buat(`<figure><img src="acuan/${d.foto}" alt="${nama}" loading="lazy"><figcaption><b>${nama}</b><i>${d.latin}</i></figcaption></figure>`));
}
const kol = (v) => (v * 100).toFixed(1).replace(".", ",") + "%";
const br = (n, m, tambah) => `<tr><th scope="row">${n}</th><td>${kol(m.semua.akurasi)}</td><td>${kol(m.semua.f1)}</td><td>${kol(m.semua.top3)}</td><td>${kol(m.label_bersih.akurasi)}</td><td>${tambah}</td></tr>`;
$("nilai-isi").replaceChildren(buat(`
  <p>Diuji satu kali pada ${metrik.jumlah_uji} foto yang tidak pernah dilihat saat latihan, 24 foto untuk setiap kelas.</p>
  <div class="gulir"><table class="model"><thead><tr><th>Model</th><th>Akurasi</th><th>F1</th><th>Masuk 3 besar</th><th>Tanpa label keliru</th><th>Ukuran</th></tr></thead><tbody>
    ${["mobilenetv2", "resnet50"].map((m) => br(NAMA[m], metrik[m], `${Math.round(metrik[m].ukuran_mb)} MB`)).join("")}${br("Gabungan keduanya", metrik.gabungan, "dipakai di sini")}</tbody></table></div>
  <div class="sepasang">${data.temuan.map((t) => `<div><h3>${t.judul}</h3><p>${t.isi}</p></div>`).join("")}</div>
  <div class="kelas"><h3>Skor F1 setiap kelas</h3><div class="legenda"><span>MobileNetV2</span><span>ResNet50</span></div>
    <div class="titik">${data.per_kelas.map((k) => `<div><span>${k.kelas}</span><span class="rel"><i style="left:${k.m * 100}%"></i><i class="r" style="left:${k.r * 100}%"></i></span><span>${Math.round(((k.m + k.r) / 2) * 100)}</span></div>`).join("")}</div></div>`));

muat("mobilenetv2").then(() => { if ($("kabar").textContent.startsWith("Menyiapkan")) kabar(""); muat("resnet50").catch(() => {}); })
  .catch((e) => { console.error(e); kabar("Model gagal dimuat. Periksa internet, lalu muat ulang halaman.", true); });
