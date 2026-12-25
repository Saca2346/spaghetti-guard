"""Hardware performance estimation (ESP32-S3) + figures, from simulation results."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8})

ref = json.load(open("out/ref_macs.json"))
R = {m: json.load(open(f"out/results_{m}.json")) for m in ("mobilenetv2_035", "std_cnn")}

# ---------- calibration points (published benchmarks) ----------
# ESP-DL imagenet_cls: mobilenetv2_s8_v1_s3, 224x224x3 int8, single core: 437.9 ms (pre 8.5 ms)
ETA_DL = ref["mbv2_1.0_224"]["macs"] / 437.9e-3          # MAC/s
# ESP-NN README: person detection (VWW, int8) 54 ms with ESP-NN on ESP32-S3 (TFLM)
ETA_NN = ref["mbv1_0.25_96x96x1"]["macs"] / 54e-3
T_PRE = 8.5e-3 * (96 * 96) / (224 * 224)                 # scaled pre-processing
T_POST = 0.1e-3
# ---------- datasheet currents ----------
V = 3.3
I_INF = 87.9e-3      # ESP32-S3 240 MHz, single core 128-bit access, peripherals on (Typ2)
I_IDLE = 47.6e-3     # ESP32-S3 240 MHz WAITI dual-core idle, peripherals on (Typ2)
I_CAM = (30 + 25 + 6) * 1e-3   # OV2640 active, typ. analog+core+IO (UXGA 15 fps, upper bound)
FS = 1.0             # monitoring rate (frame/s) for duty-cycled operation
K = 3                # consecutive positive frames before stop

out = {"eta_dl_MMACs": ETA_DL / 1e6, "eta_nn_MMACs": ETA_NN / 1e6, "t_pre_ms": T_PRE * 1e3}
for m, r in R.items():
    macs = r["macs"]
    lat = {"dl": macs / ETA_DL, "nn": macs / ETA_NN}
    e2e = {k: T_PRE + v + T_POST for k, v in lat.items()}
    nw, nb = r["n_weights"], r["n_biases"]
    flash_int8 = nw * 1 + nb * 4
    flash_fp32 = (nw + nb) * 4
    d = {k: min(1.0, v * FS) for k, v in e2e.items()}
    i_avg = {k: I_INF * d[k] + I_IDLE * (1 - d[k]) for k in d}
    out[m] = {
        "macs_M": macs / 1e6,
        "params": nw + nb,
        "flash_fp32_kB": flash_fp32 / 1024, "flash_int8_kB": flash_int8 / 1024,
        "lat_ms": {k: v * 1e3 for k, v in lat.items()},
        "e2e_ms": {k: v * 1e3 for k, v in e2e.items()},
        "fps": {k: 1 / v for k, v in e2e.items()},
        "I_inf_total_mA": (I_INF + I_CAM) * 1e3,
        "P_inf_total_mW": V * (I_INF + I_CAM) * 1e3,
        "E_inf_mJ": {k: V * I_INF * v * 1e3 for k, v in lat.items()},
        "P_avg_1Hz_mW": {k: V * (i_avg[k] + I_CAM) * 1e3 for k in i_avg},
    }

# ---------- detection-delay model (expected trials to K consecutive successes) ----------
m = R["mobilenetv2_035"]
rec = m["ptq"][m["final_int8_key"]]["recall_spaghetti"]
cm = np.array(m["ptq"][m["final_int8_key"]]["cm"])
fpr = cm[0, 1] / cm[0].sum()
def exp_trials(p, k):
    if p <= 0: return float("inf")
    return (1 - p ** k) / ((1 - p) * p ** k) if p < 1 else float(k)
out["detect"] = {"recall": rec, "fpr": fpr, "K": K, "FS": FS,
                 "E_frames": exp_trials(rec, K), "E_delay_s": exp_trials(rec, K) / FS,
                 "p_false_stop_per_window": fpr ** K}

# ---------- filament-waste model ----------
w, h, v, rho = 0.4, 0.2, 50.0, 1.24e-3     # mm, mm, mm/s, g/mm^3
Q = w * h * v                              # mm^3/s
mdot = Q * rho                             # g/s
out["waste"] = {"Q_mm3s": Q, "mdot_gph": mdot * 3600,
                "manual_15min_g": mdot * 15 * 60, "system_g": mdot * out["detect"]["E_delay_s"]}

# ---------- recall vs severity ----------
meta = json.load(open("out/test_meta.json"))
yte = np.load("out/test.npz")["y"]
sev = np.array([x["severity"] for x in meta])
p8 = np.load("out/mobilenetv2_035_int8_test_pred.npy")
p32 = np.load("out/mobilenetv2_035_fp32_test_pred.npy")
bins = [(0.15, 0.35), (0.35, 0.55), (0.55, 0.75), (0.75, 1.01)]
sv = []
for lo, hi in bins:
    idx = (yte == 1) & (sev >= lo) & (sev < hi)
    sv.append({"bin": f"{lo:.2f}–{min(hi,1):.2f}", "n": int(idx.sum()),
               "recall_fp32": float((p32[idx] == 1).mean()), "recall_int8": float((p8[idx] == 1).mean())})
out["severity"] = sv
json.dump(out, open("out/analysis.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in out if k not in ("severity",)}, indent=1, default=float))
print(sv)

# ---------- Figure 4: training curves ----------
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.3), dpi=300)
for mname, lab, ls in (("mobilenetv2_035", "MobileNetV2-0,35", "-"), ("std_cnn", "CNN konvensional", "--")):
    hst = R[mname]["history"]
    ep = np.arange(1, len(hst["loss"]) + 1)
    ax[0].plot(ep, hst["loss"], ls, color="#1f4e79", lw=1, label=f"{lab} (latih)")
    ax[0].plot(ep, hst["val_loss"], ls, color="#c55a11", lw=1, label=f"{lab} (validasi)")
    ax[1].plot(ep, np.array(hst["accuracy"]) * 100, ls, color="#1f4e79", lw=1)
    ax[1].plot(ep, np.array(hst["val_accuracy"]) * 100, ls, color="#c55a11", lw=1)
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss (cross-entropy)")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Akurasi (%)")
ax[0].legend(fontsize=6, frameon=False)
for a in ax: a.grid(alpha=0.3, lw=0.4); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(pad=0.4); plt.savefig("fig/fig4_training.png", dpi=300); plt.close()

# ---------- Figure 5: accuracy per quantisation scheme ----------
mb = R["mobilenetv2_035"]
keys = [("fp32", "FP32"), ("int16", "INT16 po2"), ("int8_minmax", "INT8 po2\nmin-max"),
        ("int8_percentile", "INT8 po2\npersentil"), ("int8_mse", "INT8 po2\nMSE"),
        ("int8_mse_w", "INT8 po2\nMSE (+bobot)"), ("int8_dw16", "INT8 + DW\nINT16"),
        ("tflite", "INT8 TFLite\nper-kanal")]
vals = []
for k, lab in keys:
    if k == "fp32": vals.append(mb["fp32"]["accuracy"])
    elif k == "tflite": vals.append(mb["tflite_int8_affine_per_channel"]["accuracy"])
    else: vals.append(mb["ptq"][k]["accuracy"])
fig, ax = plt.subplots(figsize=(6.3, 2.4), dpi=300)
cols = ["#7f7f7f"] + ["#1f4e79"] * 6 + ["#c55a11"]
b = ax.bar(range(len(vals)), np.array(vals) * 100, color=cols, width=0.65)
for i, v_ in enumerate(vals):
    ax.text(i, v_ * 100 + 0.3, f"{v_*100:.2f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(range(len(vals))); ax.set_xticklabels([l for _, l in keys], fontsize=6.3)
lo = min(vals) * 100
ax.set_ylim(max(0, lo - 6), 101.5); ax.set_ylabel("Akurasi uji (%)")
ax.grid(axis="y", alpha=0.3, lw=0.4); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(pad=0.4); plt.savefig("fig/fig5_quant.png", dpi=300); plt.close()

# ---------- Figure 6: recall vs severity ----------
fig, ax = plt.subplots(figsize=(4.2, 2.2), dpi=300)
x = np.arange(len(sv))
ax.bar(x - 0.18, [s["recall_fp32"] * 100 for s in sv], 0.36, color="#7f7f7f", label="FP32")
ax.bar(x + 0.18, [s["recall_int8"] * 100 for s in sv], 0.36, color="#1f4e79", label="INT8 (gaya ESP-DL)")
ax.set_xticks(x); ax.set_xticklabels([f"{s['bin']}\n(n={s['n']})" for s in sv], fontsize=6.5)
ax.set_xlabel("Tingkat keparahan spaghetti (s)"); ax.set_ylabel("Recall (%)")
ax.set_ylim(min(min(s["recall_int8"], s["recall_fp32"]) for s in sv) * 100 - 8, 102)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
ax.grid(axis="y", alpha=0.3, lw=0.4); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(pad=0.4); plt.savefig("fig/fig6_severity.png", dpi=300); plt.close()
print("figs ok")

# ---------- peak activation memory (tensor liveness, INT8 = 1 byte/elem) ----------
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from models import BUILDERS
from keras import layers as KL
def peak_live_bytes(model):
    ops = [l for l in model.layers if not isinstance(l, KL.InputLayer)]
    prod, last = {}, {}
    def tid(t): return id(t)
    size = {}
    inp = model.inputs[0]; prod[tid(inp)] = -1; size[tid(inp)] = int(np.prod(inp.shape[1:]))
    for i, l in enumerate(ops):
        ins = l.input if isinstance(l.input, list) else [l.input]
        for t in ins: last[tid(t)] = i
        o = l.output; prod[tid(o)] = i; size[tid(o)] = int(np.prod(o.shape[1:]))
    last[tid(model.outputs[0])] = len(ops)
    peak = 0
    for i, l in enumerate(ops):
        if isinstance(l, (KL.ReLU,)):  # in-place
            continue
        live = sum(size[t] for t in size if prod[t] <= i and last.get(t, -2) >= i)
        peak = max(peak, live)
    return peak
pk = {}
for m in ("mobilenetv2_035", "std_cnn"):
    mdl, _ = BUILDERS[m](folded=True, use_fq=False)
    pk[m] = peak_live_bytes(mdl) / 1024
out["peak_act_kB"] = pk
json.dump(out, open("out/analysis.json", "w"), indent=1)
print("peak activation kB", pk)

# ---------- McNemar exact test FP32 vs INT8 (MobileNetV2) ----------
from scipy.stats import binomtest
c32 = (p32 == yte); c8 = (p8 == yte)
b = int((c32 & ~c8).sum()); c = int((~c32 & c8).sum())
pval = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
out["mcnemar"] = {"b": b, "c": c, "p": pval}
json.dump(out, open("out/analysis.json", "w"), indent=1)
print("mcnemar", out["mcnemar"])

# ---------- choose K: expected delay vs false-stop rate per print hour ----------
ks = []
for k in range(1, 8):
    ed = exp_trials(rec, k) / FS
    fa_h = 3600 * FS * fpr ** k
    ks.append({"K": k, "E_delay_s": ed, "false_stops_per_h": fa_h})
Ksel = next(x for x in ks if x["E_delay_s"] < 10 and x["false_stops_per_h"] < 0.01)
out["K_table"] = ks; out["K_sel"] = Ksel
out["waste"]["system_g"] = mdot * Ksel["E_delay_s"]
json.dump(out, open("out/analysis.json", "w"), indent=1)
for x in ks: print(x)
print("selected", Ksel)
