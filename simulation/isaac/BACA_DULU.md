# Simulasi 3D Ender 3 Pro di Isaac Sim

Ukuran: rangka 440 x 440 x 465 mm, area cetak 220 x 220 x 250 mm. Geometri disederhanakan, bukan CAD resmi Creality.

## Cara menjalankan (Windows)

Skrip memakai Python Isaac Sim di `C:\isaacsim_venv`, sama seperti `JALANKAN_ISAAC_WINDOWS.bat` Anda. Jika letaknya lain, atur `ISAAC_PY`.

1. Klik dua kali **1_LIHAT_3D.bat**. Jendela Isaac Sim menampilkan printer mencetak normal, lalu gagal.
2. Klik dua kali **2_UJI_COBA.bat**. Hasilnya ada di `hasil\pratinjau`: gambar desain, pandangan kamera, dan perkiraan lama pembuatan data (`kecepatan.json`).
3. Jika pratinjau sudah baik, klik dua kali **3_BUAT_DATASET.bat**. Totalnya 107.656 gambar. Jendela boleh ditutup kapan saja; jalankan lagi untuk melanjutkan.

Berkas akhirnya `hasil_isaac_ender3.zip`. Data itu dipakai untuk melatih ulang model dan mengganti hasil di paper.

Jika gagal, pesan galat tersimpan di `hasil\galat.txt`.

## Pilihan tambahan

- Data lebih sedikit untuk percobaan: `3_BUAT_DATASET.bat --porsi 0.1`. Pakai `--keluar` dengan folder lain agar tidak tercampur dengan data lengkap.
- Ada bayangan sisa dari frame sebelumnya: naikkan `--subframe` menjadi 12.
- Buka adegannya langsung: `hasil\Ender3Pro_normal.usda` atau `Ender3Pro_gagal.usda` (dibuat oleh langkah 2), lewat File > Open.

## Isi

| Berkas | Fungsi |
|---|---|
| `adegan_ender3.py` | Geometri, bahan, cahaya, kamera, model untai spaghetti, dan model sensor |
| `isaac_ender3.py` | Render di Isaac Sim dan pembuatan dataset |
| `ke_format_latih.py` | Mengubah hasil menjadi format pelatihan |
| `../../docs/scene.jpg` | Gambar contoh (dirender dengan Blender Cycles) |

## Batasan

- Untai dibentuk dengan aturan kinematik, bukan simulasi termal atau material.
- Alur skrip sudah diuji dengan modul tiruan, dan berkas USD sudah dirender di Blender. Render di Isaac Sim sendiri pertama kali terjadi di komputer Anda pada langkah 1 dan 2.
