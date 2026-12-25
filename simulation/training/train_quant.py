"""Train FP32 models, fold BN, run ESP-DL-style PTQ simulation, TFLite INT8 baseline,
and export all metrics to out/results_<model>.json."""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
from models import BUILDERS, FakeQuant, count_macs, param_breakdown

MODEL = sys.argv[1] if len(sys.argv) > 1 else "mobilenetv2_035"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
keras.utils.set_random_seed(SEED)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)


def load(name):
    d = np.load(f"out/{name}.npz")
    return ((d["X"].astype(np.float32) - 128.0) / 128.0), d["y"].astype(np.int64)  # exact at exp=-7


Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test"); Xca, _ = load("calib")
print("data", Xtr.shape, Xva.shape, Xte.shape, Xca.shape, flush=True)

# ------------------------------------------------------------------ 1. train FP32
build = BUILDERS[MODEL]
model, pairs = build(folded=False, use_fq=False)   # FQ tidak aktif saat latih; dilepas agar cepat
print(model.name, "params", model.count_params(), flush=True)


def aug(x, y):
    x = tf.image.random_flip_left_right(x)
    x = x + tf.random.uniform([], -0.08, 0.08)          # global brightness jitter
    return tf.clip_by_value(x, -1.0, 127 / 128), y


ds = (tf.data.Dataset.from_tensor_slices((Xtr, ytr)).shuffle(4000, seed=SEED)
      .map(aug, num_parallel_calls=2).batch(32).prefetch(2))
steps = int(np.ceil(len(Xtr) / 32)) * EPOCHS
sched = keras.optimizers.schedules.CosineDecay(2e-3, steps, alpha=0.01, warmup_target=None)
model.compile(keras.optimizers.Adam(sched),
              keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
es = keras.callbacks.EarlyStopping("val_loss", patience=15, restore_best_weights=True, start_from_epoch=20)
t0 = time.time()
CK = f"out/{MODEL}_s{SEED}_fp32.keras"
if os.path.exists(CK):                       # lanjutkan dari model tersimpan; riwayat dibaca dari log
    import re, types
    model = keras.models.load_model(CK, compile=False); H = {k: [] for k in ("accuracy", "loss", "val_accuracy", "val_loss")}
    for m in re.finditer(r"- accuracy: ([\d.]+) - loss: ([\d.]+) - val_accuracy: ([\d.]+) - val_loss: ([\d.]+)", open(f"out/hist_{MODEL}_s{SEED}.txt").read()):
        for k, v in zip(H, m.groups()): H[k].append(float(v))
    hist = types.SimpleNamespace(history=H)
else:
    hist = model.fit(ds, validation_data=(Xva, yva), epochs=EPOCHS, callbacks=[es], verbose=2)
train_time = time.time() - t0
if not os.path.exists(CK): model.save(CK)


def evaluate(m, X, y):
    logits = m.predict(X, batch_size=128, verbose=0)
    p = logits.argmax(1)
    return p, logits


def metrics(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1])
    return {"accuracy": float(accuracy_score(y, p)),
            "precision_spaghetti": float(precision_score(y, p, pos_label=1, zero_division=0)),
            "recall_spaghetti": float(recall_score(y, p, pos_label=1, zero_division=0)),
            "f1_spaghetti": float(f1_score(y, p, pos_label=1, zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "cm": cm.tolist()}


res = {"model": MODEL, "params_train_graph": int(model.count_params()),
       "epochs_run": len(hist.history["loss"]), "train_time_s": train_time,
       "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
p_fp32, _ = evaluate(model, Xte, yte)
res["fp32"] = metrics(yte, p_fp32)
print("FP32 test", res["fp32"], flush=True)

# ------------------------------------------------------------------ 2. fold BN
fmodel, _ = build(folded=True)
for cname, bname in pairs:
    conv = model.get_layer(cname)
    W = conv.get_weights()[0]
    if bname is not None and any(l.name == bname for l in model.layers):
        g, beta, mu, var = model.get_layer(bname).get_weights()
        eps = model.get_layer(bname).epsilon
        s = g / np.sqrt(var + eps)
        if isinstance(conv, layers.DepthwiseConv2D):   # kernel (kh,kw,C,1)
            Wf = W * s[None, None, :, None]
        else:                                           # kernel (kh,kw,Cin,Cout)
            Wf = W * s[None, None, None, :]
        bf = beta - mu * s
    fmodel.get_layer(cname).set_weights([Wf.astype(np.float32), bf.astype(np.float32)])
fmodel.get_layer("logits").set_weights(model.get_layer("logits").get_weights())
p_fold, _ = evaluate(fmodel, Xte, yte)
res["fp32_folded_agreement"] = float((p_fold == p_fp32).mean())
print("fold agreement", res["fp32_folded_agreement"], flush=True)

macs, per_layer = count_macs(fmodel)
nw, nb = param_breakdown(fmodel)
res.update({"macs": macs, "n_weights": nw, "n_biases": nb, "per_layer_macs": per_layer})
fq_layers = [l for l in fmodel.layers if isinstance(l, FakeQuant)]
res["n_quantized_tensors"] = len(fq_layers)

# ------------------------------------------------------------------ 3. PTQ simulation
float_w = {l.name: [w.copy() for w in l.get_weights()] for l in fmodel.layers
           if isinstance(l, (layers.Conv2D, layers.DepthwiseConv2D, layers.Dense))}
probe = keras.Model(fmodel.input, [l.input for l in fq_layers])


def po2_exp_minmax(a, qmax):
    m = float(np.max(np.abs(a)))
    return float(np.ceil(np.log2(max(m, 1e-12) / qmax)))


def quant_po2(a, e, qmax):
    return np.clip(np.floor(a / 2.0 ** e + 0.5), -qmax - 1, qmax) * 2.0 ** e


def choose_exp(a, qmax, method):
    e0 = po2_exp_minmax(a, qmax)
    if method == "minmax":
        return e0
    if method == "percentile":
        m = float(np.percentile(np.abs(a), 99.99))
        return float(np.ceil(np.log2(max(m, 1e-12) / qmax)))
    if method == "mse":            # search a few exponents below min-max (allow clipping)
        best, be = None, e0
        flat = a.ravel()
        if flat.size > 400000:
            flat = np.random.default_rng(0).choice(flat, 400000, replace=False)
        for e in (e0, e0 - 1, e0 - 2, e0 - 3):
            err = np.mean((quant_po2(flat, e, qmax) - flat) ** 2)
            if best is None or err < best:
                best, be = err, e
        return be
    raise ValueError(method)


# float activations on calibration set (FQ in pass-through mode)
for l in fq_layers:
    l.set_weights([np.float32(0), np.float32(0), np.float32(127)])
acts = probe.predict(Xca, batch_size=64, verbose=0)
if not isinstance(acts, list):
    acts = [acts]


def apply_ptq(w_bits, a_bits, act_method, w_method="minmax", dw_a16=False, dw_w16=False):
    """Configure fmodel for a given quantisation scheme. Returns exps dict."""
    qmax_w = 2 ** (w_bits - 1) - 1
    exps = {}
    # activations
    names_dw_out = set()
    for l in fmodel.layers:  # tensors feeding / leaving depthwise convs (for mixed precision)
        if isinstance(l, layers.DepthwiseConv2D):
            names_dw_out.add(l.name)
    for l, a in zip(fq_layers, acts):
        bits = a_bits
        if dw_a16:
            # FQ layer right after a depthwise (dw -> relu6 -> fq) or feeding it
            src = l.input._keras_history[0]
            while isinstance(src, layers.ReLU):
                src = src.input._keras_history[0]
            if isinstance(src, layers.DepthwiseConv2D):
                bits = 16
        qmax = 2 ** (bits - 1) - 1
        e = choose_exp(a, qmax, act_method if l.name != fq_layers[0].name else "minmax")
        if l.name == fq_layers[0].name:
            e = -7.0 if bits == 8 else -15.0     # input (x-128)/128 exactly representable
        l.set_weights([np.float32(2), np.float32(e), np.float32(qmax)])
        exps[l.name] = (bits, e)
    # weights (per-tensor po2) + bias (int32, exp = e_in + e_w)
    for name, ws in float_w.items():
        lyr = fmodel.get_layer(name)
        bits = 16 if (dw_w16 and isinstance(lyr, layers.DepthwiseConv2D)) else w_bits
        qm = 2 ** (bits - 1) - 1
        W, b = ws
        ew = choose_exp(W, qm, w_method)
        Wq = quant_po2(W, ew, qm)
        src = lyr.input._keras_history[0]
        e_in = exps[src.name][1] if src.name in exps else 0.0
        bq = quant_po2(b, ew + e_in, 2 ** 31 - 1)
        lyr.set_weights([Wq.astype(np.float32), bq.astype(np.float32)])
    return exps


def restore_float():
    for name, ws in float_w.items():
        fmodel.get_layer(name).set_weights(ws)
    for l in fq_layers:
        l.set_weights([np.float32(0), np.float32(0), np.float32(127)])


def run_cfg(tag, **kw):
    restore_float()
    apply_ptq(**kw)
    pv, _ = evaluate(fmodel, Xva, yva)
    pt, lt = evaluate(fmodel, Xte, yte)
    r = {"val_acc": float((pv == yva).mean()), **metrics(yte, pt),
         "agreement_with_fp32": float((pt == p_fp32).mean())}
    print(tag, {k: r[k] for k in ("val_acc", "accuracy", "f1_spaghetti", "agreement_with_fp32")}, flush=True)
    return r, pt


ptq = {}
for meth in ("minmax", "percentile", "mse"):
    ptq[f"int8_{meth}"], _ = run_cfg(f"int8_{meth}", w_bits=8, a_bits=8, act_method=meth)
# pick calibration method on VALIDATION set only
best = max(("minmax", "percentile", "mse"), key=lambda m: ptq[f"int8_{m}"]["val_acc"])
res["ptq_best_calib"] = best
ptq["int8_mse_w"], _ = run_cfg("int8 (mse weights)", w_bits=8, a_bits=8, act_method=best, w_method="mse")
ptq["int16"], _ = run_cfg("int16", w_bits=16, a_bits=16, act_method=best)
if MODEL.startswith("mobilenet"):
    ptq["int8_dw16"], _ = run_cfg("int8 + depthwise int16 (mixed)", w_bits=8, a_bits=8,
                                  act_method=best, dw_w16=True, dw_a16=True)
res["ptq"] = ptq

# final deployment config = best INT8 on val (between plain and mse-weights)
final_key = max(("int8_" + best, "int8_mse_w"), key=lambda k: ptq[k]["val_acc"])
res["final_int8_key"] = final_key
restore_float()
apply_ptq(w_bits=8, a_bits=8, act_method=best, w_method="mse" if final_key == "int8_mse_w" else "minmax")
pt, lt = evaluate(fmodel, Xte, yte)
np.save(f"out/{MODEL}_s{SEED}_int8_test_pred.npy", pt)
np.save(f"out/{MODEL}_s{SEED}_fp32_test_pred.npy", p_fp32)
# per-layer weight quantisation SQNR (dB) for the deployment config
sqnr = []
for name, ws in float_w.items():
    W = ws[0]; Wq = fmodel.get_layer(name).get_weights()[0]
    sqnr.append((name, float(10 * np.log10(np.sum(W ** 2) / max(np.sum((W - Wq) ** 2), 1e-30)))))
res["weight_sqnr_db"] = sqnr

# ------------------------------------------------------------------ 3b. evaluasi tambahan (konfigurasi INT8 final)
def soft(l):
    e = np.exp(l - l.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]
norm = lambda X: (X.astype(np.float32) - 128.0) / 128.0
d2 = np.load("out/test2k.npz"); X2 = norm(d2["X"])
out = {"y": d2["y"], "s": d2["s"], "p_int8": soft(fmodel.predict(X2, batch_size=128, verbose=0)),
       "p_fp32": soft(model.predict(X2, batch_size=128, verbose=0))}
if MODEL.startswith("mobilenet"):
    for k in ("normal_dev", "normal_eval", "fail_dev", "fail_eval"):
        S = np.load(f"out/seq_{k}.npy"); n, t = S.shape[:2]
        P = np.concatenate([soft(fmodel.predict(norm(S[i]), batch_size=150, verbose=0)) for i in range(n)])
        out["seq_" + k] = P.reshape(n, t)
np.savez_compressed(f"out/extra_{MODEL}_s{SEED}.npz", **out)
print("EXTRA acc int8", ((out["p_int8"] > .5) == (out["y"] == 1)).mean(), "fp32", ((out["p_fp32"] > .5) == (out["y"] == 1)).mean(), flush=True)

# ------------------------------------------------------------------ 4. TFLite INT8 baseline
def rep():
    for i in range(0, len(Xca), 1):
        yield [Xca[i:i + 1]]


clean, _ = build(folded=False, use_fq=False)
for l in clean.layers:
    if l.get_weights():
        l.set_weights(model.get_layer(l.name).get_weights())
assert (clean.predict(Xte[:64], verbose=0).argmax(1) == p_fp32[:64]).all()
conv = tf.lite.TFLiteConverter.from_keras_model(clean)
fp32_tfl = conv.convert()
open(f"out/{MODEL}_s{SEED}_fp32.tflite", "wb").write(fp32_tfl)
conv = tf.lite.TFLiteConverter.from_keras_model(clean)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
int8_tfl = conv.convert()
open(f"out/{MODEL}_s{SEED}_int8.tflite", "wb").write(int8_tfl)
interp = tf.lite.Interpreter(model_content=int8_tfl)
interp.allocate_tensors()
ind, outd = interp.get_input_details()[0], interp.get_output_details()[0]
sc, zp = ind["quantization"]
preds = []
for i in range(len(Xte)):
    xi = np.clip(np.round(Xte[i:i + 1] / sc + zp), -128, 127).astype(np.int8)
    interp.set_tensor(ind["index"], xi)
    interp.invoke()
    preds.append(int(interp.get_tensor(outd["index"]).argmax()))
res["tflite_int8_affine_per_channel"] = metrics(yte, np.array(preds))
res["tflite_bytes"] = {"fp32": len(fp32_tfl), "int8": len(int8_tfl)}
print("TFLite int8", res["tflite_int8_affine_per_channel"]["accuracy"], res["tflite_bytes"], flush=True)

with open(f"out/results_{MODEL}_s{SEED}.json", "w") as f:
    json.dump(res, f, indent=1)
print("DONE", MODEL, flush=True)
