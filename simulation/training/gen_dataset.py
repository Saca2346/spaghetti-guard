"""Synthetic dataset generator: FDM print-bed camera views (Normal vs Spaghetti).

Each image is rendered at 192x192 then downsampled to 96x96 (anti-aliased),
mimicking an OV2640 QVGA frame cropped/resized for the model input.
Hard negatives (stringing, brim/skirt, partial objects) and hard positives
(early-stage spaghetti with few loops) are included so the task is non-trivial.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import io, json, sys

R = 192          # render resolution
OUT = 96         # model input resolution

PLA_COLORS = [(230, 230, 230), (30, 30, 30), (200, 40, 40), (40, 90, 200), (240, 200, 40),
              (40, 170, 80), (250, 130, 30), (160, 60, 170), (120, 120, 120), (240, 240, 200),
              (20, 160, 170), (230, 110, 150)]
BED_STYLES = ["pei_black", "glass", "magnetic_gray", "pei_gold"]


def rng_color(rng, base, jitter=18):
    return tuple(int(np.clip(c + rng.integers(-jitter, jitter + 1), 0, 255)) for c in base)


def draw_bed(rng, img, d):
    style = BED_STYLES[rng.integers(len(BED_STYLES))]
    base = {"pei_black": (35, 35, 38), "glass": (70, 80, 85), "magnetic_gray": (95, 95, 98),
            "pei_gold": (150, 115, 55)}[style]
    # background (frame / wall)
    bg = rng_color(rng, (rng.integers(20, 90),) * 3, 10)
    d.rectangle([0, 0, R, R], fill=bg)
    # bed as perspective trapezoid
    top_y = int(R * rng.uniform(0.30, 0.45))
    inset = int(R * rng.uniform(0.12, 0.22))
    shift = int(R * rng.uniform(-0.06, 0.06))
    poly = [(inset + shift, top_y), (R - inset + shift, top_y), (R + 10, R), (-10, R)]
    d.polygon(poly, fill=rng_color(rng, base, 12))
    # bed texture / grid / reflections
    arr = np.array(img).astype(np.float32)
    yy, xx = np.mgrid[0:R, 0:R]
    mask = yy >= top_y
    noise = rng.normal(0, 6 if style != "glass" else 3, (R, R))
    arr[mask] += noise[mask][:, None]
    if style == "glass":  # specular streak
        cx = rng.uniform(0.2, 0.8) * R
        streak = np.exp(-((xx - cx - (yy - top_y) * 0.3) ** 2) / (2 * (R * 0.05) ** 2)) * 40
        arr[mask] += streak[mask][:, None]
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
    return top_y, poly


def draw_gantry(rng, d, nozzle_xy):
    nx, ny = nozzle_xy
    # X-gantry bar across the top
    gy = ny - int(R * rng.uniform(0.18, 0.25))
    d.rectangle([0, gy - 6, R, gy + 6], fill=rng_color(rng, (25, 25, 28), 8))
    # hotend shroud
    w, h = int(R * 0.16), int(R * 0.17)
    d.rectangle([nx - w // 2, ny - h, nx + w // 2, ny - 6], fill=rng_color(rng, (45, 45, 50), 10))
    # fan circle
    d.ellipse([nx - w // 3, ny - h + 6, nx + w // 3, ny - h + 6 + 2 * w // 3], outline=(80, 80, 85), width=2)
    # nozzle tip (brass)
    d.polygon([(nx - 4, ny - 6), (nx + 4, ny - 6), (nx, ny)], fill=(200, 160, 60))


def draw_object(rng, d, cx, base_y, color, height, kind):
    """Layered printed part with visible layer lines."""
    w = int(R * rng.uniform(0.18, 0.38))
    n_layers = max(3, height // 3)
    dark = tuple(int(c * 0.72) for c in color)
    light = tuple(min(255, int(c * 1.12 + 10)) for c in color)
    for i in range(n_layers):
        y1 = base_y - i * 3
        if kind == "box":
            ww = w
        elif kind == "cyl":
            ww = w
        elif kind == "pyramid":
            ww = int(w * (1 - i / (n_layers * 1.15)))
        else:  # vase/bulge
            ww = int(w * (0.75 + 0.25 * np.sin(np.pi * i / n_layers)))
        x0, x1 = cx - ww // 2, cx + ww // 2
        fill = light if i % 2 == 0 else color
        d.rectangle([x0, y1 - 3, x1, y1], fill=fill)
        d.line([x0, y1, x1, y1], fill=dark, width=1)
        if kind == "cyl":  # shading on sides
            d.rectangle([x0, y1 - 3, x0 + ww // 7, y1], fill=dark)
    top = base_y - n_layers * 3
    return top, w


def bezier_tangle(rng, d, center, spread, color, n_strands, width_rng=(1, 3)):
    cx, cy = center
    for _ in range(n_strands):
        pts = []
        x, y = cx + rng.normal(0, spread * 0.3), cy + rng.normal(0, spread * 0.3)
        ang = rng.uniform(0, 2 * np.pi)
        steps = rng.integers(25, 70)
        curl = rng.uniform(0.15, 0.6) * rng.choice([-1, 1])
        for _ in range(steps):
            ang += curl + rng.normal(0, 0.35)
            step = rng.uniform(1.5, 4.0)
            x += np.cos(ang) * step
            y += np.sin(ang) * step * 0.8
            # pull back toward centre (loops / blobs)
            x += (cx - x) * 0.04
            y += (cy - y) * 0.04
            pts.append((x, y))
        c = rng_color(rng, color, 25)
        d.line(pts, fill=c, width=int(rng.integers(*width_rng)), joint="curve")


def render(rng, label):
    img = Image.new("RGB", (R, R))
    d = ImageDraw.Draw(img)
    top_y, poly = draw_bed(rng, img, d)
    d = ImageDraw.Draw(img)
    color = PLA_COLORS[rng.integers(len(PLA_COLORS))]
    color = rng_color(rng, color, 12)
    base_y = int(R * rng.uniform(0.70, 0.90))
    cx = int(R * rng.uniform(0.32, 0.68))
    kind = ["box", "cyl", "pyramid", "vase"][rng.integers(4)]
    meta = {"label": label, "kind": kind}

    # optional skirt/brim on bed (both classes)
    if rng.random() < 0.5:
        bw = int(R * rng.uniform(0.25, 0.50))
        d.rectangle([cx - bw // 2, base_y - 2, cx + bw // 2, base_y + 3], outline=color, width=1)

    if label == 0:  # NORMAL
        height = int(rng.uniform(6, 0.42 * R))
        top, w = draw_object(rng, d, cx, base_y, color, height, kind)
        nozzle = (cx + int(rng.uniform(-0.4, 0.4) * w), top - 1)
        draw_gantry(rng, d, nozzle)
        # hard negatives: stringing (few thin straight-ish strands), small ooze
        if rng.random() < 0.35:
            for _ in range(rng.integers(1, 4)):
                x0 = cx + rng.integers(-w // 2, w // 2)
                d.line([(x0, top), (x0 + rng.integers(-15, 15), top - rng.integers(5, 20))],
                       fill=color, width=1)
        if rng.random() < 0.2:  # second small part on bed
            draw_object(rng, d, int(R * rng.uniform(0.15, 0.85)), base_y + rng.integers(-8, 8),
                        color, int(rng.uniform(6, 25)), "box")
        meta["severity"] = 0.0
    else:  # SPAGHETTI
        severity = rng.uniform(0.15, 1.0)   # 0.15 = early stage, 1.0 = severe
        meta["severity"] = float(severity)
        # detached / knocked-over partial object (sometimes missing entirely)
        if rng.random() < 0.7:
            height = int(rng.uniform(6, 0.30 * R))
            ox = cx + int(rng.uniform(-0.25, 0.25) * R)
            top, w = draw_object(rng, d, ox, base_y + rng.integers(-5, 10), color, height, kind)
        nozzle = (cx + int(rng.uniform(-0.1, 0.1) * R), int(R * rng.uniform(0.40, 0.70)))
        draw_gantry(rng, d, nozzle)
        # filament hanging from nozzle into a tangle
        n_strands = int(2 + severity * 22)
        spread = 8 + severity * 40
        blob_center = (nozzle[0] + rng.normal(0, 6), nozzle[1] + spread * 0.5 + 5)
        d.line([nozzle, blob_center], fill=color, width=2)
        bezier_tangle(rng, d, blob_center, spread, color, n_strands)
        # extra mess on bed for severe cases
        if severity > 0.5:
            bezier_tangle(rng, d, (cx + rng.normal(0, 20), base_y - 5), spread * 0.8, color,
                          int(severity * 10))

    # ---- camera / lighting augmentations ----
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-6, 6), resample=Image.BILINEAR, fillcolor=(20, 20, 20))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.55, 1.35))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.4)))   # defocus / motion
    if rng.random() < 0.5:  # LED colour cast
        arr = np.array(img).astype(np.float32)
        arr *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)])
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.resize((OUT, OUT), Image.LANCZOS)
    arr = np.array(img).astype(np.float32)
    arr += rng.normal(0, rng.uniform(2, 9), arr.shape)  # sensor noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()   # JPEG artefacts (OV2640 outputs JPEG)
    img.save(buf, "JPEG", quality=int(rng.integers(55, 92)))
    img = Image.open(buf).convert("RGB")
    return np.array(img, dtype=np.uint8), meta


def make_split(n_per_class, seed):
    rng = np.random.default_rng(seed)
    X, y, metas = [], [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            im, m = render(rng, label)
            X.append(im); y.append(label); metas.append(m)
    idx = rng.permutation(len(X))
    return np.stack(X)[idx], np.array(y)[idx], [metas[i] for i in idx]


if __name__ == "__main__":
    splits = {"train": (1400, 1), "val": (300, 2), "test": (200, 3), "calib": (128, 4)}
    for name, (n, seed) in splits.items():
        X, y, metas = make_split(n, seed)
        np.savez_compressed(f"out/{name}.npz", X=X, y=y)
        with open(f"out/{name}_meta.json", "w") as f:
            json.dump(metas, f)
        print(name, X.shape, np.bincount(y))
