# Temu Kembali Citra Wayang Kulit (CBIR)

Aplikasi demo Streamlit untuk sistem *Content-Based Image Retrieval* citra wayang kulit Indonesia. Pengguna mengunggah satu citra tokoh wayang, lalu sistem menampilkan citra galeri yang paling mirip menggunakan *Cosine Similarity*.

*Analysis of HOG and MobileNetV2 Feature Fusion on Indonesian Wayang Kulit Content-Based Image Retrieval Using Cosine Similarity*

## Tautan

| Item | Tautan |
| :--- | :--- |
| Aplikasi Streamlit | _isi setelah deploy_ |
| Compute Capsule (Code Ocean) | _isi setelah publik_ |
| Video demo (YouTube) | _isi setelah diunggah_ |

## Fitur

- **Pencarian Top-K**: unggah citra atau pilih contoh, lalu lihat citra galeri paling mirip beserta skor similarity dan kelas dominannya.
- **Tiga model fitur** yang dapat dibandingkan pada citra yang sama:
  - **M1 (HOG)**: grayscale 64×64, 1.764 dimensi.
  - **M2 (MobileNetV2)**: backbone pralatih ImageNet, citra RGB 160×160, 1.280 dimensi.
  - **M3 (Fusi berbobot)**: `f_α = L2([√α·h ; √(1−α)·m])`, 3.044 dimensi, dengan α dapat diatur (optimal hasil kalibrasi validasi: 0,25).
- **Tab Hasil Penelitian**: tabel kinerja, ketahanan terhadap gangguan citra, kalibrasi α, dan uji signifikansi.
- **Unduh hasil** pencarian dalam format CSV.

## Ringkasan hasil (skenario S1, 1.037 kueri uji, galeri 4.535 citra)

| Model | P@5 | P@10 | R@10 | mAP@10 |
| :--- | :---: | :---: | :---: | :---: |
| M1 (HOG) | 0,2521 | 0,1985 | 0,0096 | 0,1362 |
| **M2 (MobileNetV2)** | **0,7311** | **0,5972** | **0,0293** | **0,5482** |
| M3 (Fusi, α = 0,25) | 0,6706 | 0,5392 | 0,0263 | 0,4801 |

Uji Wilcoxon signed-rank menunjukkan M3 secara signifikan lebih tinggi dari M1 (selisih +0,3438; p < 0,001) tetapi lebih rendah dari M2 (selisih −0,0681; p < 0,001).

## Struktur repositori

```text
app.py                  Aplikasi Streamlit
utils.py                Ekstraksi fitur HOG, MobileNetV2, dan fusi
config.py               Parameter global
prepare_gallery.py      Skrip penyiap gallery_images/ dari dataset asli
requirements.txt        Dependensi (versi dikunci)
.streamlit/config.toml  Tema aplikasi
data/
  gallery_index.npz           Indeks fitur 4.535 citra galeri + α optimal
  manifest_gallery.csv        Metadata galeri
  mobilenetv2_notop_160.h5    Bobot MobileNetV2 (tanpa top layer)
gallery_images/         Citra galeri (diperkecil) untuk tampilan hasil
samples/                Contoh citra kueri
```

## Menjalankan secara lokal

Gunakan Python 3.10 atau 3.11 (TensorFlow 2.17 belum mendukung versi lebih baru).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

Jika `activate` ditolak PowerShell, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` terlebih dahulu.

## Menyiapkan `gallery_images/` (opsional)

Folder ini hanya dipakai untuk menampilkan gambar pada kartu hasil. Tanpa folder ini, hasil tampil tanpa gambar. Untuk membuatnya dari dataset asli:

```bash
python prepare_gallery.py --dataset-dir "path/ke/dataset"
```

## Data dan metodologi

- Dataset: *Indonesian Wayang Traditional Puppet Show* (Kaggle), 6.576 citra, 22 kelas tokoh.
- Audit duplikasi global (MD5 dan pHash multi-orientasi) dan pembagian berbasis grup untuk mencegah kebocoran data: 4.535 galeri, 1.004 validasi, 1.037 uji.
- Bobot fusi α dikalibrasi hanya pada data validasi.

## Penulis

Tricahyo Diqolbu dan M. Rayhan Shaffarukhan Alkamaly
Dosen pembimbing: Agus Eko Minarno
Departemen Informatika, Fakultas Teknik, Universitas Muhammadiyah Malang
