"""Ender 3 Pro di NVIDIA Isaac Sim: lihat adegan 3D, uji coba, dan buat dataset untuk paper.

  python isaac_ender3.py --mode lihat                 jendela Isaac Sim, animasi cetak normal lalu spaghetti
  python isaac_ender3.py --mode uji                   gambar pratinjau + ukur kecepatan (beberapa menit)
  python isaac_ender3.py --mode data                  dataset lengkap seperti Tabel 1 (berjam-jam, bisa dilanjutkan)

Dibuat untuk Isaac Sim 5.1 dan 6.x. Hasil ada di folder "hasil". Setiap berkas dibuat dari seed tetap.
"""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["lihat", "uji", "data"], default="uji")
p.add_argument("--porsi", type=float, default=1.0, help="bagian dataset yang dibuat, misalnya 0.1 = sepersepuluh")
p.add_argument("--res", type=int, default=384, help="resolusi render sebelum diperkecil ke 96x96")
p.add_argument("--subframe", type=int, default=6, help="subframe RTX per gambar; naikkan jika ada bayangan sisa (ghosting)")
p.add_argument("--keluar", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil"))
a = p.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.mode != "lihat", "renderer": "RaytracedLighting", "width": 1280, "height": 800})

import carb.settings
import numpy as np
import omni.usd
import omni.replicator.core as rep
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adegan_ender3 as A

os.makedirs(a.keluar, exist_ok=True)
S = carb.settings.get_settings()
for k, v in {"/rtx/post/dlss/execMode": 2, "/rtx/post/motionblur/enabled": False, "/rtx/post/histogram/enabled": False}.items():
    S.set(k, v)
ctx = omni.usd.get_context(); ctx.new_stage(); app.update()
stage = ctx.get_stage(); ad = A.Adegan(stage)
rep.orchestrator.set_capture_on_play(False)


def info(*x): print("[ender3]", *x, flush=True)


class Kamera:
    def __init__(self, jalur, res):
        self.rp = rep.create.render_product(jalur, res); self.an = rep.AnnotatorRegistry.get_annotator("rgb"); self.an.attach(self.rp)

    def ambil(self, sub):
        for _ in range(60):                                   # frame pertama setelah mulai bisa masih kosong
            rep.orchestrator.step(rt_subframes=sub, delta_time=0.0, pause_timeline=False)
            d = np.asarray(self.an.get_data())
            if d.size and d[..., :3].max() > 0: return d[..., :3].astype(np.uint8)
        raise RuntimeError("Kamera hanya menghasilkan gambar hitam. Periksa driver GPU, lalu coba lagi.")

    def lepas(self): self.an.detach(); self.rp.destroy()


def terangi(kam):
    """Atur lampu sampai kecerahan rata-rata wajar, seperti exposure otomatis kamera saat awal adegan."""
    k = 1.0
    for _ in range(6):
        m = float(kam.ambil(max(8, a.subframe)).mean())
        if 70 <= m <= 150: break
        k *= float(np.clip((105 / max(m, 4)) ** 1.6, .05, 12)); ad.skala_cahaya(k)
    return k


def lihat():
    from omni.kit.viewport.utility import get_active_viewport
    get_active_viewport().camera_path = "/World/KameraDesain"; seed = 8
    while app.is_running():
        sc = A.parameter_adegan(seed); ad.pasang(sc); ad.skala_cahaya(.35); r = np.random.default_rng(seed)
        for t in np.linspace(0, 1, 240):
            ad.normal(t, r)
            for _ in range(4): app.update()
            if not app.is_running(): return
        ad.pasang(sc); ad.skala_cahaya(.35)
        for s in np.linspace(.01, 1, 360):
            ad.gagal(s, r)
            for _ in range(4): app.update()
            if not app.is_running(): return
        seed += 1


def uji():
    d = os.path.join(a.keluar, "pratinjau"); os.makedirs(d, exist_ok=True)
    kam = Kamera("/World/Kamera", (a.res, a.res)); baris = {"normal": [], "gagal": []}; kecil = {"normal": [], "gagal": []}
    for i, seed in enumerate((11, 5, 8, 21, 34)):
        for jenis in ("normal", "gagal"):
            sc = A.parameter_adegan(seed); ad.pasang(sc); r = np.random.default_rng([seed, 1]); v = (.2, .4, .6, .8, 1.)[i]
            getattr(ad, jenis)(v, r); terangi(kam); im = kam.ambil(16); baris[jenis].append(im)
            import io; kecil[jenis].append(np.asarray(Image.open(io.BytesIO(A.sensor(im, sc, r)))))
    Image.fromarray(np.vstack([np.hstack(baris[j]) for j in baris])).save(os.path.join(d, "kamera_render.png"))
    Image.fromarray(np.vstack([np.hstack(kecil[j]) for j in kecil])).save(os.path.join(d, "masukan_model_96x96.png"))
    # kecepatan pada rangkaian frame
    sc = A.parameter_adegan(5); ad.pasang(sc); r = np.random.default_rng(1); ad.normal(.5, r); terangi(kam); t = time.time(); n = 40; urut = []
    for k in range(n):
        ad.normal(.5 + k / 300, r); im = kam.ambil(a.subframe)
        if k in (0, 13, 26, 39): urut.append(im)
    fps = n / (time.time() - t); kam.lepas(); Image.fromarray(np.hstack(urut)).save(os.path.join(d, "rangkaian.png"))
    # gambar desain untuk paper
    des = Kamera("/World/KameraDesain", (1600, 1200))
    for jenis, v in (("normal", .75), ("gagal", 1.)):
        sc = dict(A.parameter_adegan(8), warna=(225, 225, 225), suhu=6000., alas="magnet_hitam", meja=150, dinding=170); ad.pasang(sc)
        getattr(ad, jenis)(v, np.random.default_rng(3)); terangi(des); Image.fromarray(des.ambil(48)).save(os.path.join(d, f"desain_{jenis}.png"))
        stage.GetRootLayer().Export(os.path.join(a.keluar, f"Ender3Pro_{jenis}.usda"))
    des.lepas()
    jumlah = jumlah_gambar()
    json.dump({"fps": fps, "jumlah_gambar": jumlah, "perkiraan_jam": jumlah / fps / 3600, "res": a.res, "subframe": a.subframe, "versi_isaac": versi()},
              open(os.path.join(d, "kecepatan.json"), "w"), indent=1)
    info(f"Kecepatan {fps:.1f} gambar/s. Dataset lengkap {jumlah:,} gambar, kira-kira {jumlah / fps / 3600:.1f} jam.")
    info("Pratinjau tersimpan di", d)


def versi():
    try:
        from importlib.metadata import version
        return version("isaacsim")
    except Exception:  # noqa: BLE001
        return "tidak diketahui"


# himpunan data = Tabel 1 paper: (nama, jumlah adegan per kelas, seed awal)
CITRA = [("train", 1400, 1_000_000), ("val", 300, 2_000_000), ("calib", 128, 4_000_000), ("test2k", 1000, 3_000_000)]
URUT = [("dev", 5_000_000), ("eval", 6_000_000)]
N_NORMAL, F_NORMAL, N_GAGAL, F_GAGAL = 120, 300, 100, 150


def por(n): return max(2, int(round(n * a.porsi)))
def jumlah_gambar(): return sum(2 * por(n) for _, n, _ in CITRA) + 2 * (por(N_NORMAL) * F_NORMAL + por(N_GAGAL) * F_GAGAL)


def simpan(nama, jpg, **k):
    """JPEG digabung dalam satu larik byte, jadi berkasnya kecil dan mudah dikirim."""
    pj = np.array([len(b) for b in jpg], np.int32); t = os.path.join(a.keluar, nama + ".tmp.npz")
    np.savez(t, byte=np.frombuffer(b"".join(jpg), np.uint8), panjang=pj, **k); os.replace(t, os.path.join(a.keluar, nama + ".npz"))


def data():
    total, jadi, t0 = jumlah_gambar(), 0, time.time(); buat = 0
    kam = Kamera("/World/Kamera", (a.res, a.res))
    json.dump({"porsi": a.porsi, "res": a.res, "subframe": a.subframe, "versi_isaac": versi()}, open(os.path.join(a.keluar, "keterangan.json"), "w"), indent=1)

    def kemajuan(n):
        nonlocal jadi, buat; jadi += n; buat += n; v = buat / (time.time() - t0)
        info(f"{jadi:,}/{total:,} gambar ({100 * jadi / total:.1f}%), {v:.1f} gambar/s, sisa sekitar {(total - jadi) / v / 3600:.1f} jam")

    for nama, n, dasar in CITRA:                              # disimpan per 100 adegan supaya bisa dilanjutkan
        n = por(n)
        for awal in range(0, n, 100):
            f = f"{nama}_{awal:05d}"
            if os.path.exists(os.path.join(a.keluar, f + ".npz")): jadi += 2 * (min(n, awal + 100) - awal); continue
            J, y, s = [], [], []
            for i in range(awal, min(n, awal + 100)):
                for lab in (0, 1):
                    sd = dasar + 2 * i + lab; sc = A.parameter_adegan(sd); r = np.random.default_rng([sd, 9]); ad.pasang(sc)
                    v = r.uniform(.05, 1) if lab == 0 else r.uniform(.15, 1); (ad.gagal if lab else ad.normal)(v, r); terangi(kam)
                    J.append(A.sensor(kam.ambil(max(8, a.subframe)), sc, r)); y.append(lab); s.append(v if lab else 0.)
            simpan(f, J, y=np.array(y), s=np.array(s)); kemajuan(len(J))
    for tag, dasar in URUT:
        for jenis, n, nf, geser in (("normal", por(N_NORMAL), F_NORMAL, 0), ("fail", por(N_GAGAL), F_GAGAL, 500_000)):
            for i in range(n):
                f = f"seq_{jenis}_{tag}_{i:03d}"
                if os.path.exists(os.path.join(a.keluar, f + ".npz")): jadi += nf; continue
                sd = dasar + geser + i; sc = A.parameter_adegan(sd); ad.pasang(sc); J = []
                for t in range(nf):                           # 1 frame/s; hanya nozzle, tinggi atau untai, dan derau yang berubah
                    r = np.random.default_rng([sd, 77, t])
                    if jenis == "normal": ad.normal(t / nf, r)
                    else: ad.gagal(min(1., (t + 1) / 120), r)
                    if t == 0: terangi(kam)
                    J.append(A.sensor(kam.ambil(a.subframe), sc, r))
                simpan(f, J); kemajuan(nf)
    import zipfile                                            # satu berkas untuk dikirim; JPEG sudah padat, jadi cukup disimpan
    z = os.path.join(os.path.dirname(a.keluar.rstrip("/\\")), "hasil_isaac_ender3.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:
        for n in sorted(os.listdir(a.keluar)):
            if n.endswith((".npz", ".json")): f.write(os.path.join(a.keluar, n), n)
    info(f"SELESAI. Kirim berkas ini: {z} ({os.path.getsize(z) / 1e6:.0f} MB)")


try:
    {"lihat": lihat, "uji": uji, "data": data}[a.mode]()
except KeyboardInterrupt:
    info("Dihentikan. Jalankan lagi untuk melanjutkan.")
except Exception:                                             # app.close() dapat menelan pesan galat, jadi cetak dan simpan dulu
    import traceback
    e = traceback.format_exc(); print(e, flush=True); open(os.path.join(a.keluar, "galat.txt"), "w").write(e)
app.close()
