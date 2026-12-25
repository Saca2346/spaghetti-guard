"""Adegan 3D Creality Ender 3 Pro dalam USD (satuan meter, sumbu Z ke atas).

Hanya memakai numpy dan pxr, sehingga berkas ini sama untuk Isaac Sim dan untuk pemeriksaan tanpa GPU.
Ukuran utama: rangka 440 x 440 x 465 mm, area cetak 220 x 220 x 250 mm.
Geometri disederhanakan dari ukuran luar mesin, bukan berkas CAD resmi Creality.

  sc = parameter_adegan(seed)              semua besaran acak satu adegan (tetap di semua frame adegan itu)
  ad = Adegan(stage); ad.pasang(sc)        bangun printer, bahan, cahaya, kamera
  ad.normal(t01, rng)                      cetakan normal, t01 = kemajuan 0..1
  ad.gagal(s, rng)                         spaghetti dengan keparahan s = 0..1
"""
import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

MM = 1e-3
Z_BED = 95.0            # tinggi permukaan cetak dari meja (mm)
PANJANG_MAKS = 5400.0   # filamen yang keluar saat s = 1: 45 mm/s selama 120 s (mm)
SEG = 1.8               # panjang satu ruas untai (mm)

WARNA_PLA = [(230, 230, 230), (30, 30, 30), (200, 40, 40), (40, 90, 200), (240, 200, 40), (40, 170, 80),
             (250, 130, 30), (160, 60, 170), (120, 120, 120), (240, 240, 200), (20, 160, 170), (230, 110, 150)]
ALAS = {"magnet_hitam": ((35, 35, 38), .75), "kaca": ((70, 80, 85), .12), "magnet_abu": ((95, 95, 98), .7), "pei_emas": ((150, 115, 55), .35)}


def lin(c):
    c = np.asarray(c, float) / 255
    return tuple(float(v) for v in np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4))


def parameter_adegan(seed):
    r = np.random.default_rng(seed)
    warna = np.clip(np.array(WARNA_PLA[r.integers(len(WARNA_PLA))]) + r.integers(-12, 13, 3), 5, 250)
    return dict(
        seed=int(seed), warna=tuple(int(v) for v in warna), alas=list(ALAS)[r.integers(4)],
        bentuk=["kotak", "silinder", "limas", "vas"][r.integers(4)],
        lebar=r.uniform(28, 85), rasio=r.uniform(.6, 1.0), tinggi=r.uniform(20, 95), putar=r.uniform(0, 2 * np.pi),
        cx=r.uniform(-45, 45), cy=r.uniform(-45, 45), skirt=bool(r.random() < .5),
        menara=bool(r.random() < .35), n_benang=int(r.integers(2, 9)),                       # stringing menetap
        kedua=bool(r.random() < .2),
        lepas=bool(r.random() < .7), geser=r.uniform(-35, 35, 2), miring=r.uniform(-14, 14, 2), h_gagal=r.uniform(4, 45),
        d_untai=r.uniform(.42, .70), kompak=r.uniform(.6, 1.5),
        kam=(r.uniform(-150, 150), r.uniform(-330, -270), r.uniform(110, 230)), bidik=r.uniform(-12, 12, 3), fov=r.uniform(34, 48),
        rol=r.uniform(-5, 5), cahaya=(r.uniform(.4, 1.2), r.uniform(.2, 1.6), r.uniform(-1, 1), r.uniform(-1, 1)),
        suhu=r.uniform(3200, 7500), dinding=int(r.integers(40, 190)), meja=int(r.integers(40, 170)),
        # sensor kamera, dipakai setelah render
        kecerahan=r.uniform(70, 150), kontras=r.uniform(.8, 1.2), saturasi=r.uniform(.7, 1.3),
        blur=r.uniform(.3, 1.4) if r.random() < .4 else 0., cast=r.uniform(.88, 1.12, 3) if r.random() < .5 else np.ones(3),
        derau=r.uniform(2, 9), jpeg=int(r.integers(55, 92)))


# ---------------------------------------------------------------- mesh dasar (mm, float32)
def kotak(cx, cy, cz, lx, ly, lz):
    x, y, z = lx / 2, ly / 2, lz / 2
    p = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z], [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]]) + (cx, cy, cz)
    f = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    return p, f


def silinder(p0, p1, r0, r1=None, n=24):
    r1 = r0 if r1 is None else r1
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    c = np.cos(a) * u + np.sin(a) * v
    p = np.vstack([p0 + r0 * c, p1 + r1 * c, p0, p1])
    i = np.arange(n); j = (i + 1) % n
    f = np.vstack([np.c_[i, j, j + n, i + n], np.c_[j, i, np.full(n, 2 * n), np.full(n, 2 * n)], np.c_[i + n, j + n, np.full(n, 2 * n + 1), np.full(n, 2 * n + 1)]])
    return p, f


def normal_sisi(p, f):
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]; n = np.cross(b - a, c - a)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def normal_mesh(p, f, cara):
    """'rata' = satu normal per sisi (balok, benda berlapis); 'halus' = per titik (untai); 'tepi' = halus kecuali tepi > 40 derajat."""
    nf = normal_sisi(p, f)
    if cara == "rata": return nf
    if cara == "halus":
        nv = np.zeros_like(p)
        for k in range(4): np.add.at(nv, f[:, k], nf)
        return nv / (np.linalg.norm(nv, axis=1, keepdims=True) + 1e-12)
    tetangga = [[] for _ in range(len(p))]
    for i, q in enumerate(f):
        for v in set(q.tolist()): tetangga[v].append(i)
    N = np.zeros((len(f), 4, 3))
    for i, q in enumerate(f):
        for k, v in enumerate(q):
            t = nf[tetangga[v]]; n = t[t @ nf[i] > .766].sum(0); N[i, k] = n / (np.linalg.norm(n) + 1e-12)
    return N


def gabung(daftar):
    P, F, o = [], [], 0
    for p, f in daftar:
        P.append(p); F.append(f + o); o += len(p)
    return np.vstack(P), np.vstack(F)


def tabung(titik, r, sisi=5):
    """Untai filamen: poligon bersisi `sisi` sepanjang polyline."""
    t = np.gradient(titik, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    acuan = np.where(np.abs(t[:, 2:3]) < .9, np.array([[0., 0., 1.]]), np.array([[1., 0., 0.]]))
    u = np.cross(t, acuan); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    v = np.cross(t, u)
    a = np.linspace(0, 2 * np.pi, sisi, endpoint=False)
    p = (titik[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None])).reshape(-1, 3)
    n = len(titik); i = np.arange(n - 1)[:, None] * sisi; k = np.arange(sisi)[None]; k2 = (k + 1) % sisi
    return p, np.stack([i + k, i + k2, i + sisi + k2, i + sisi + k], -1).reshape(-1, 4)


def tapak(sc, u, w):
    """Tepi penampang pada sudut u untuk lebar w (mm, koordinat lokal benda)."""
    c, s = np.cos(u), np.sin(u)
    if sc["bentuk"] in ("kotak", "limas"):
        k = 1 / np.maximum(np.abs(c), np.abs(s)); k = np.minimum(k, 1.32)          # sudut sedikit membulat
    else:
        k = 1.
    x, y = w / 2 * k * c, w / 2 * sc["rasio"] * k * s
    ca, sa = math.cos(sc["putar"]), math.sin(sc["putar"])
    return np.stack([ca * x - sa * y, sa * x + ca * y], -1)


def benda(sc, h, lebar=None, h_total=None, bentuk=None):
    """Benda cetak setinggi h dengan alur lapisan yang terlihat."""
    sc = dict(sc, bentuk=bentuk or sc["bentuk"]); w0 = lebar or sc["lebar"]; H = h_total or sc["tinggi"]
    langkah, n = .6, 56
    m = max(3, int(h / langkah) + 1); z = np.linspace(0, h, m); q = z / H
    skala = {"kotak": np.ones(m), "silinder": np.ones(m), "limas": 1 - .85 * q, "vas": .72 + .28 * np.sin(np.pi * np.clip(q, 0, 1) + .25)}[sc["bentuk"]]
    alur = np.where(np.arange(m) % 2 == 0, .0, -.55)
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = np.stack([tapak(sc, u, max(2., w0 * k + a)) for k, a in zip(skala, alur)])
    p = np.concatenate([R, np.broadcast_to(z[:, None, None], (m, n, 1))], -1).reshape(-1, 3)
    i = np.arange(m - 1)[:, None] * n; k = np.arange(n)[None]; k2 = (k + 1) % n
    f = np.stack([i + k, i + k2, i + n + k2, i + n + k], -1).reshape(-1, 4)
    p = np.vstack([p, [[*R[-1].mean(0), h]]]); c = len(p) - 1; b = (m - 1) * n; j = np.arange(n)
    return p, np.vstack([f, np.c_[b + j, b + (j + 1) % n, np.full(n, c), np.full(n, c)]]), R[-1]


def untai_spaghetti(sc):
    """Satu untai kontinu yang jatuh dari nozzle dan menumpuk; diurutkan menurut waktu keluarnya (mm, lokal alas)."""
    r = np.random.default_rng([sc["seed"], 6]); n = int(PANJANG_MAKS / SEG)
    c0 = np.array([sc["cx"], sc["cy"]])
    kel = tapak(sc, np.linspace(0, 2 * np.pi, 200, endpoint=False), sc["lebar"]) + c0
    lap = np.cumsum(np.r_[0, np.linalg.norm(np.diff(np.vstack([kel, kel[:1]]), axis=0), axis=1)])
    d = sc["d_untai"]; sel = 4.; g = 80
    T = np.zeros((g, g), np.float32)
    yy, xx = np.mgrid[0:g, 0:g]; X, Y = (xx - g / 2 + .5) * sel, (yy - g / 2 + .5) * sel
    pusat = c0 + (sc["geser"] if sc["lepas"] else 0.)
    T[(X - pusat[0]) ** 2 + (Y - pusat[1]) ** 2 < (sc["lebar"] * .42) ** 2] = sc["h_gagal"]
    naik = .85 / sc["kompak"]
    q = kel[0].copy(); a = r.uniform(0, 6.28); kap = r.choice([-1, 1]) / 6.; R = 7.; loft = 0.
    kebal = r.normal(0, 1, (n, 4)); P = np.zeros((n, 3)); balik = r.random(n) < .012
    for i in range(n):
        s = (i * SEG) % lap[-1]; k = min(int(np.searchsorted(lap, s)), 199)
        q += (kel[k] - q) * .035 + (c0 - q) * .012
        kap += (np.sign(kap) / 8. - kap) * .1 + kebal[i, 0] * .02
        if balik[i]: kap = -kap
        a += kap * SEG; R += (12. * sc["kompak"] - R) * .03 + kebal[i, 1] * .8; R = max(2., R)
        loft += -loft * .06 + kebal[i, 2] * 1.7
        x, y = q + R * np.array([math.cos(a), math.sin(a)])
        gx, gy = int(np.clip(x / sel + g / 2, 0, g - 1)), int(np.clip(y / sel + g / 2, 0, g - 1))
        P[i] = x, y, T[gy, gx] + d / 2 + max(0., loft) * 1.1
        T[gy, gx] += naik
    w = np.hanning(11); w /= w.sum()                                                        # untai melengkung menjembatani celah
    zz = np.convolve(np.pad(P[:, 2], 5, "edge"), w, "valid"); P[:, 2] = np.maximum(zz, d / 2)
    b = np.abs(P[:, :2]) > 114                                                              # keluar dari alas: menjuntai di tepi
    P[:, :2] = np.where(b, np.sign(P[:, :2]) * (114 + (np.abs(P[:, :2]) - 114) * .2), P[:, :2])
    return P


class Adegan:
    def __init__(self, stage):
        self.st = stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        w = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(w.GetPrim())
        self.bahan = {}; self.geser = {}
        for n, warna, kasar, logam in [("rangka", (46, 46, 50), .42, .3), ("plastik", (28, 28, 30), .55, 0), ("logam", (175, 178, 182), .3, .9),
                                       ("kuningan", (200, 160, 60), .3, .9), ("lcd", (30, 70, 150), .2, 0), ("kipas", (12, 12, 13), .5, 0),
                                       ("pla", (200, 40, 40), .4, 0), ("alas", (35, 35, 38), .7, 0), ("meja", (120, 110, 100), .7, 0), ("dinding", (120, 120, 120), .9, 0)]:
            self._bahan(n, warna, kasar, logam)
        for g in ("Printer", "Alas", "Gantry", "Alas/Benda"): self._grup(g)
        self._printer(); self._cahaya_kamera()

    # ---- alat bantu USD
    def _grup(self, n):
        x = UsdGeom.Xform.Define(self.st, "/World/" + n); self.geser[n] = x.AddTransformOp()

    def _bahan(self, n, warna, kasar, logam):
        m = UsdShade.Material.Define(self.st, f"/World/Bahan/{n}"); s = UsdShade.Shader.Define(self.st, f"/World/Bahan/{n}/S")
        s.CreateIdAttr("UsdPreviewSurface")
        a = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f); a.Set(Gf.Vec3f(*lin(warna)))
        b = s.CreateInput("roughness", Sdf.ValueTypeNames.Float); b.Set(float(kasar))
        s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(logam))
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); self.bahan[n] = (m, a, b)

    def _mesh(self, jalur, pf, bahan, cara=None):
        p = "/World/" + jalur; m = UsdGeom.Mesh(self.st.GetPrimAtPath(p)) if self.st.GetPrimAtPath(p) else None
        if m is None:
            m = UsdGeom.Mesh.Define(self.st, p); m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.bahan[bahan][0])
        if pf is None:
            m.MakeInvisible(); return
        q = (np.asarray(pf[0]) * MM).astype(np.float32); f = np.asarray(pf[1])
        tiga = f[:, 2] == f[:, 3]; jml = np.where(tiga, 3, 4).astype(np.int32)              # tutup silinder = segitiga
        pilih = np.c_[np.ones((len(f), 3), bool), ~tiga]; idx = f[pilih].astype(np.int32)
        cara = cara or "tepi"; N = normal_mesh(np.asarray(pf[0], float), f, cara)
        if cara == "tepi": N = N[pilih]
        with Sdf.ChangeBlock():
            m.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(q))
            m.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(jml))
            m.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(idx))
            m.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
            m.SetNormalsInterpolation({"rata": "uniform", "halus": "vertex", "tepi": "faceVarying"}[cara])
            m.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([q.min(0), q.max(0)])))
        m.MakeVisible()

    # ---- printer
    def _printer(self):
        M = self._mesh; Z = Z_BED
        alur = []

        def prof(cx, cy, cz, lx, ly, lz):                                                    # profil aluminium; alur V dibuat sebagai jalur gelap
            u = [lx, ly, lz]; ax = int(np.argmax(u))
            for b in range(3):
                if b == ax: continue
                l = 3 - ax - b; jalur = (-10, 10) if u[l] >= 40 else (0,)
                for o in jalur:
                    for sg in (-1, 1):
                        ct, sz = [cx, cy, cz], [0, 0, 0]; ct[b] += sg * u[b] / 2; ct[l] += o; sz[ax] = u[ax] - .5; sz[b] = .5; sz[l] = 6.2
                        alur.append(kotak(*ct, *sz))
            return kotak(cx, cy, cz, lx, ly, lz)
        M("Printer/Rangka", gabung([prof(0, -170, 25, 330, 40, 40), prof(0, 170, 25, 330, 40, 40), prof(0, 0, 25, 40, 300, 40),   # dasar + balok Y 40x40
                                    prof(-175, 0, 25, 20, 380, 40), prof(175, 0, 25, 20, 380, 40),
                                    prof(-175, 20, 245, 20, 40, 400), prof(175, 20, 245, 20, 40, 400), prof(0, 20, 455, 370, 40, 20)]), "rangka")
        M("Printer/Alur", gabung(alur), "kipas"); alur.clear()
        M("Printer/Kaki", gabung([silinder((x, y, 0), (x, y, 6), 14) for x in (-160, 160) for y in (-170, 170)]), "plastik")
        M("Printer/Layar", gabung([kotak(150, -205, 60, 100, 26, 75)]), "plastik")
        M("Printer/LCD", gabung([kotak(150, -219, 66, 72, 2, 38)]), "lcd")
        M("Printer/Knob", silinder((186, -218, 36), (186, -230, 36), 9), "logam")
        M("Printer/CatuDaya", kotak(205, 70, 110, 50, 115, 215), "logam")
        M("Printer/UlirZ", gabung([silinder((-150, 20, 50), (-150, 20, 440), 4), kotak(-150, 20, 40, 42, 42, 40)]), "logam")
        M("Printer/Spul", gabung([silinder((-35, 20, 520), (-31, 20, 520), 90, n=48), silinder((31, 20, 520), (35, 20, 520), 90, n=48), silinder((-60, 20, 520), (60, 20, 520), 12)]), "plastik")
        M("Printer/Gulungan", silinder((-31, 20, 520), (31, 20, 520), 72, n=48), "pla")
        # alas bergerak pada sumbu Y
        M("Alas/Pelat", gabung([kotak(0, 0, Z - 2.5, 235, 235, 5)]), "alas")
        M("Alas/Rangka", gabung([kotak(0, 0, Z - 22, 200, 200, 4)] + [silinder((x, y, Z - 40), (x, y, Z - 26), 14) for x in (-85, 85) for y in (-85, 85)]), "logam")
        # gantry: titik nol = ujung nozzle, balok X hanya mengikuti Z
        self._grup("Balok")
        M("Balok/X", gabung([prof(0, 50, 30, 400, 20, 20), kotak(-178, 40, 25, 60, 45, 55), kotak(178, 40, 25, 34, 45, 50)]), "rangka")
        M("Balok/Alur", gabung(alur), "kipas")
        M("Gantry/Dudukan", kotak(0, 32, 34, 62, 8, 62), "logam")
        M("Gantry/Rumah", gabung([kotak(0, 8, 38, 46, 40, 50), kotak(-30, 6, 24, 14, 34, 34)]), "plastik")
        M("Gantry/Kipas", gabung([silinder((0, -12.2, 40), (0, -14, 40), 18, n=32)]), "kipas")
        M("Gantry/Baling", gabung([silinder((0, -14, 40), (0, -15, 40), 7)] + [kotak(11 * math.cos(a), -14.4, 40 + 11 * math.sin(a), 8, .8, 4) for a in np.arange(5) * 1.2566]), "logam")
        M("Gantry/Blok", kotak(0, 4, 8, 20, 18, 11), "logam")
        M("Gantry/Nozzle", silinder((0, 0, 0), (0, 0, 4), .6, 3.6), "kuningan")
        M("Balok/Ekstruder", gabung([kotak(-196, 40, 66, 42, 42, 28), silinder((-196, 40, 80), (-196, 40, 92), 9)]), "logam")
        M("Meja", kotak(0, 0, -10, 6000, 1400, 20), "meja")
        M("Dinding", kotak(0, 560, 900, 6000, 20, 2200), "dinding")

    def _cahaya_kamera(self):
        st = self.st
        self.dome = UsdLux.DomeLight.Define(st, "/World/Cahaya/Dome"); self.dome.CreateIntensityAttr(400.)
        self.kotak_l = UsdLux.RectLight.Define(st, "/World/Cahaya/Panel"); self.kotak_l.CreateWidthAttr(.6); self.kotak_l.CreateHeightAttr(.4)
        self.kotak_l.CreateIntensityAttr(4000.); self.kotak_l.CreateEnableColorTemperatureAttr(True); self.kotak_l.CreateColorTemperatureAttr(5500.)
        self.op_l = UsdGeom.Xformable(self.kotak_l).AddTransformOp()
        for n in ("Kamera", "KameraDesain"):
            c = UsdGeom.Camera.Define(st, f"/World/{n}"); c.CreateClippingRangeAttr(Gf.Vec2f(.01, 20)); c.CreateHorizontalApertureAttr(20.955)
            self.geser[n] = UsdGeom.Xformable(c).AddTransformOp()
        c = UsdGeom.Camera(st.GetPrimAtPath("/World/KameraDesain")); c.CreateVerticalApertureAttr(20.955 * .75); c.CreateFocalLengthAttr(30.)
        self.geser["KameraDesain"].Set(lihat((-700, -1060, 760), (0, 0, 262)))

    # ---- satu adegan
    def pasang(self, sc):
        self.sc = sc; B = self.bahan; w, k = ALAS[sc["alas"]]
        B["pla"][1].Set(Gf.Vec3f(*lin(sc["warna"]))); B["alas"][1].Set(Gf.Vec3f(*lin(w))); B["alas"][2].Set(k)
        B["dinding"][1].Set(Gf.Vec3f(*lin((sc["dinding"],) * 3))); B["meja"][1].Set(Gf.Vec3f(*lin((sc["meja"], sc["meja"] * .92, sc["meja"] * .84))))
        d, p, lx, ly = sc["cahaya"]
        self.skala_cahaya(1.); self.kotak_l.GetColorTemperatureAttr().Set(float(sc["suhu"]))
        self.op_l.Set(lihat((lx * 450, -300 + ly * 200, 900), (0, 0, Z_BED)))
        c = UsdGeom.Camera(self.st.GetPrimAtPath("/World/Kamera")); c.CreateVerticalApertureAttr(20.955)
        c.CreateFocalLengthAttr(20.955 / 2 / math.tan(math.radians(sc["fov"] / 2)))
        self.geser["Kamera"].Set(lihat((sc["kam"][0], sc["kam"][1], Z_BED + sc["kam"][2]), (sc["cx"] * .6 + sc["bidik"][0], sc["bidik"][1], Z_BED + 22 + sc["bidik"][2]), sc["rol"]))
        self._mesh("Alas/Skirt", None if not sc["skirt"] else self._skirt(sc), "pla", "halus")
        self._untai = None
        for n in ("Benda/Utama", "Benda/Menara", "Benda/Kedua", "Benda/Benang", "Benda/Untai", "Gantry/Tetes"):
            self._mesh(("Alas/" if n[0] == "B" else "") + n, None, "pla")

    def skala_cahaya(self, k):
        """Kalikan semua lampu dengan k; dipakai untuk mengatur pencahayaan awal tiap adegan seperti exposure otomatis."""
        d, p = self.sc["cahaya"][:2]
        self.dome.GetIntensityAttr().Set(float(900 * d * k)); self.kotak_l.GetIntensityAttr().Set(float(9000 * p * k))

    def _skirt(self, sc):
        u = np.linspace(0, 2 * np.pi, 90)
        P = np.c_[tapak(sc, u, sc["lebar"] + 16) + (sc["cx"], sc["cy"]), np.full(90, Z_BED + .15)]
        return tabung(P, .35, 5)

    def _posisi(self, nx, ny, nz):
        """Nozzle pada titik (nx, ny, nz) di koordinat alas: X oleh hotend, Y oleh alas, Z oleh gantry."""
        t = lambda x, y, z: Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(x * MM, y * MM, z * MM))
        self.geser["Alas"].Set(t(0, -ny, 0)); self.geser["Gantry"].Set(t(nx, 0, nz)); self.geser["Balok"].Set(t(0, 0, nz))
        q = np.linspace(0, 1, 40)[:, None]; b0, b3 = np.array([nx, 8, nz + 62.]), np.array([-196, 40, nz + 90.])     # selang Bowden: ekstruder -> hotend
        b1, b2 = b0 + (0, 6, 170), b3 + (0, 0, 175)
        self._mesh("Bowden", tabung((1 - q) ** 3 * b0 + 3 * q * (1 - q) ** 2 * b1 + 3 * q * q * (1 - q) * b2 + q ** 3 * b3, 2, 8), "dinding", "halus")

    def normal(self, t01, rng):
        sc = self.sc; h = 2 + (sc["tinggi"] - 2) * float(t01); c = np.array([sc["cx"], sc["cy"], Z_BED])
        p, f, tepi = benda(sc, h); self._mesh("Alas/Benda/Utama", (p + c, f), "pla", "rata")
        if sc["menara"]:                                                                     # dua menara dengan benang halus di antaranya
            r = np.random.default_rng([sc["seed"], 4]); arah = r.uniform(0, 6.28); jr = sc["lebar"] * .72 + r.uniform(14, 28)
            c2 = np.clip(c[:2] + jr * np.array([math.cos(arah), math.sin(arah)]), -95, 95)
            q, g, _ = benda(sc, h, 14, bentuk="silinder"); self._mesh("Alas/Benda/Menara", (q + (*c2, Z_BED), g), "pla", "rata")
            B = []
            for _ in range(sc["n_benang"]):
                zz = r.uniform(.1, 1) * sc["tinggi"]; turun = r.uniform(1, 9); rr = r.uniform(.12, .3); a0 = r.uniform(-4, 4, 2)
                if zz < h:
                    s = np.linspace(0, 1, 14)[:, None]; L = np.r_[c[:2] + a0, Z_BED + zz] * (1 - s) + np.r_[c2, Z_BED + zz] * s
                    L[:, 2] -= turun * 4 * s[:, 0] * (1 - s[:, 0]); B.append(tabung(L, rr))
            self._mesh("Alas/Benda/Benang", gabung(B) if B else None, "pla", "halus")
        if sc["kedua"]:
            q, g, _ = benda(sc, max(2, h * .35), 22, bentuk="kotak"); x = -80 if sc["cx"] > 0 else 80
            self._mesh("Alas/Benda/Kedua", (q + (x, sc["cy"] * .5, Z_BED), g), "pla", "rata")
        e = tepi[rng.integers(len(tepi))] * rng.uniform(.2, 1)
        self._posisi(c[0] + e[0], c[1] + e[1], Z_BED + h + .1)

    def gagal(self, s, rng):
        sc = self.sc; h = sc["h_gagal"]; c = np.array([sc["cx"], sc["cy"], Z_BED])
        if self._untai is None:
            self._untai = untai_spaghetti(sc)
            p, f, _ = benda(sc, h, h_total=max(h, sc["tinggi"]))
            if sc["lepas"]:                                                                  # benda terlepas: bergeser dan miring
                ax, ay = np.radians(sc["miring"]); Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
                Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
                p = p @ (Ry @ Rx).T; p[:, 2] -= p[:, 2].min(); p[:, :2] += sc["geser"]
            self._mesh("Alas/Benda/Utama", (p + c, f), "pla", "rata")
        n = max(8, int(len(self._untai) * float(np.clip(s, 0, 1)))); P = self._untai[:n] + (0, 0, Z_BED)
        kel = tapak(sc, rng.uniform(0, 6.28), sc["lebar"]); nx, ny = c[0] + kel[0], c[1] + kel[1]; nz = Z_BED + h + 1 + 4 * float(s)
        a = P[-1]; q = np.linspace(0, 1, 16)[:, None]; b = np.array([nx, ny, nz])             # untai yang masih tergantung di nozzle
        T = a * (1 - q) + b * q; T[:, 2] -= 6 * (q * (1 - q))[:, 0]; T[:, 2] = np.maximum(T[:, 2], Z_BED + .3)
        self._mesh("Alas/Benda/Untai", gabung([tabung(P, sc["d_untai"] / 2), tabung(T, sc["d_untai"] / 2)]), "pla", "halus")
        self._posisi(nx, ny, nz)


def lihat(mata, target, rol=0.):
    m, t = np.array(mata, float) * MM, np.array(target, float) * MM
    M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*m), Gf.Vec3d(*t), Gf.Vec3d(0, 0, 1)).GetInverse()
    return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(rol))) * M


def sensor(img, sc, rng, sisi=96):
    """Render (HxWx3 uint8) -> JPEG 96x96 seperti keluaran kamera USB: exposure otomatis, blur, warna, derau, JPEG."""
    import io
    from PIL import Image, ImageEnhance, ImageFilter
    a = np.asarray(img)[..., :3]; g = max(3., float(a.mean()))
    im = Image.fromarray(a).point(lambda v, k=sc["kecerahan"] / g: min(255, int(v * min(k, 4.))))
    im = ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(sc["kontras"])).enhance(sc["saturasi"])
    im = im.resize((sisi * 2, sisi * 2), Image.BOX)
    if sc["blur"]: im = im.filter(ImageFilter.GaussianBlur(sc["blur"]))
    x = np.asarray(im.resize((sisi, sisi), Image.BOX), np.float32) * np.asarray(sc["cast"], np.float32)
    x = np.clip(x + rng.normal(0, sc["derau"], x.shape), 0, 255).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=sc["jpeg"]); return b.getvalue()
