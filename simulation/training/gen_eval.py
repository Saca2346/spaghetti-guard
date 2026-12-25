"""Data evaluasi tambahan (tidak pernah dipakai melatih / memilih konfigurasi):
 test2k : 2.000 citra uji independen (1.000 per kelas, seed 1003)
 seq_*  : rangkaian frame 1 FPS dengan adegan TETAP (bed, warna, cahaya, sudut kamera sama antar-frame)
          normal   = cetakan normal, objek bertambah tinggi, sebagian punya stringing menetap
          fail     = kegagalan mulai pada frame ke-30, keparahan s naik linear 0 -> 1 dalam 120 s
 *_dev dipakai memilih K & ambang; *_eval dipakai melaporkan hasil."""
import numpy as np, io, sys
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from multiprocessing import Pool
import gen_dataset as g
R, OUT = g.R, g.OUT
N_FRAMES, T_ONSET, T_RAMP = 300, 30, 120.0

def scene_params(seed):
    r = np.random.default_rng(seed)
    return dict(seed=seed, color=g.rng_color(r, g.PLA_COLORS[r.integers(len(g.PLA_COLORS))], 12),
        base_y=int(R*r.uniform(.70,.90)), cx=int(R*r.uniform(.32,.68)),
        kind=["box","cyl","pyramid","vase"][r.integers(4)], skirt=r.random()<.5, bw=int(R*r.uniform(.25,.50)),
        hmax=r.uniform(.15,.42)*R, stringing=r.random()<.35, nstr=int(r.integers(1,4)),
        rot=r.uniform(-6,6) if r.random()<.5 else 0., br=r.uniform(.55,1.35), co=r.uniform(.7,1.3), sa=r.uniform(.7,1.3),
        blur=r.uniform(.3,1.4) if r.random()<.4 else 0., cast=r.uniform(.85,1.15,3) if r.random()<.5 else np.ones(3),
        noise=r.uniform(2,9), q=int(r.integers(55,92)), detach=r.random()<.7, ox=int(r.uniform(-.25,.25)*R),
        hfail=int(r.uniform(6,.30*R)))

def frame(sc, t, fail):
    fr = np.random.default_rng([sc["seed"], 77, t]); S = lambda k: np.random.default_rng([sc["seed"], k])
    img = Image.new("RGB",(R,R)); d = ImageDraw.Draw(img)
    g.draw_bed(S(1), img, d); d = ImageDraw.Draw(img)
    cx, by, col = sc["cx"], sc["base_y"], sc["color"]
    if sc["skirt"]: d.rectangle([cx-sc["bw"]//2, by-2, cx+sc["bw"]//2, by+3], outline=col, width=1)
    if not fail:
        h = int(6 + (sc["hmax"]-6)*t/N_FRAMES)
        top, w = g.draw_object(S(2), d, cx, by, col, h, sc["kind"])
        g.draw_gantry(S(3), d, (cx+int(fr.uniform(-.4,.4)*w), top-1))
        if sc["stringing"]:
            q = S(4)
            for _ in range(sc["nstr"]):
                x0 = cx+q.integers(-w//2, w//2)
                d.line([(x0,top),(x0+q.integers(-15,15), top-q.integers(5,20))], fill=col, width=1)
    else:
        s = min(1., max(0.02, (t+1)/T_RAMP))
        if sc["detach"]: g.draw_object(S(2), d, cx+sc["ox"], by, col, sc["hfail"], sc["kind"])
        q = S(5); ny = int(R*q.uniform(.40,.70))
        noz = (cx+int(fr.uniform(-.1,.1)*R), ny); g.draw_gantry(S(3), d, noz)
        sp = 8+s*40; bc = (cx+q.normal(0,6), ny+sp*.5+5)
        d.line([noz, bc], fill=col, width=2)
        g.bezier_tangle(S(6), d, bc, sp, col, int(2+s*22))
        if s>.5: g.bezier_tangle(S(7), d, (cx, by-5), sp*.8, col, int(s*10))
    if sc["rot"]: img = img.rotate(sc["rot"], resample=Image.BILINEAR, fillcolor=(20,20,20))
    img = ImageEnhance.Brightness(img).enhance(sc["br"]); img = ImageEnhance.Contrast(img).enhance(sc["co"]); img = ImageEnhance.Color(img).enhance(sc["sa"])
    if sc["blur"]: img = img.filter(ImageFilter.GaussianBlur(sc["blur"]))
    a = np.array(img).astype(np.float32)*sc["cast"]; img = Image.fromarray(np.clip(a,0,255).astype(np.uint8)).resize((OUT,OUT), Image.LANCZOS)
    a = np.array(img).astype(np.float32)+fr.normal(0, sc["noise"], (OUT,OUT,3))
    b = io.BytesIO(); Image.fromarray(np.clip(a,0,255).astype(np.uint8)).save(b,"JPEG",quality=sc["q"])
    return np.array(Image.open(b).convert("RGB"), dtype=np.uint8)

def seq_normal(seed): sc=scene_params(seed); return np.stack([frame(sc,t,False) for t in range(N_FRAMES)])
def seq_fail(seed):
    sc=scene_params(seed); return np.stack([frame(sc,t,True) for t in range(150)])

if __name__=="__main__":
    X,y,m = g.make_split(1000,1003); np.savez_compressed("out/test2k.npz",X=X,y=y,s=np.array([k["severity"] for k in m]))
    with Pool(2) as p:
        for tag,base in (("dev",50000),("eval",60000)):
            np.save(f"out/seq_normal_{tag}.npy", np.stack(p.map(seq_normal, range(base,base+120))))
            np.save(f"out/seq_fail_{tag}.npy", np.stack(p.map(seq_fail, range(base+500,base+600))))
            print(tag,"ok",flush=True)
