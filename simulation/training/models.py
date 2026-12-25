"""Model builders with fake-quantization hooks that emulate the ESP-DL scheme
(symmetric, per-tensor, power-of-two scale, ROUND_HALF_UP on ESP32-S3)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
import keras
from keras import layers


@keras.saving.register_keras_serializable()
class FakeQuant(layers.Layer):
    """mode 0 = pass-through (float), mode 2 = fake-quantise with po2 scale 2**exp."""
    def __init__(self, bits=8, **kw):
        super().__init__(**kw)
        self.bits = bits

    def build(self, input_shape):
        self.mode = self.add_weight(name="mode", shape=(), initializer="zeros", trainable=False)
        self.exp = self.add_weight(name="exp", shape=(), initializer="zeros", trainable=False)
        self.qmax = self.add_weight(name="qmax", shape=(), initializer="zeros", trainable=False)

    def call(self, x):
        exp, qm, mode = (tf.convert_to_tensor(v) for v in (self.exp, self.qmax, self.mode))
        scale = tf.pow(2.0, exp)
        q = tf.floor(x / scale + 0.5)                      # ROUND_HALF_UP
        q = tf.clip_by_value(q, -qm - 1.0, qm) * scale
        return tf.where(mode > 1.5, q, x)

    def get_config(self):
        c = super().get_config(); c["bits"] = self.bits; return c


def make_divisible(v, divisor=8, min_value=None):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class Builder:
    """Builds the same topology either with BatchNorm (training) or with BN folded
    into conv bias (deployment graph), inserting FakeQuant after every tensor."""
    def __init__(self, folded, use_fq=True):
        self.folded = folded
        self.use_fq = use_fq
        self.pairs = []   # (conv_name, bn_name)
        self.n = 0

    def _name(self, p):
        self.n += 1
        return f"{p}_{self.n}"

    def fq(self, x):
        name = self._name("fq")
        return FakeQuant(name=name)(x) if self.use_fq else x

    def conv_bn(self, x, filters, k, s, act=True, depthwise=False):
        cname, bname = self._name("dw" if depthwise else "conv"), self._name("bn")
        if depthwise:
            conv = layers.DepthwiseConv2D(k, s, padding="same", use_bias=self.folded, name=cname)
        else:
            conv = layers.Conv2D(filters, k, s, padding="same", use_bias=self.folded, name=cname)
        x = conv(x)
        if not self.folded:
            x = layers.BatchNormalization(momentum=0.9, epsilon=1e-3, name=bname)(x)
        self.pairs.append((cname, bname))
        if act:
            x = layers.ReLU(6.0, name=self._name("relu6"))(x)
        return self.fq(x)


def mobilenetv2(folded=False, alpha=0.35, input_shape=(96, 96, 3), classes=2, use_fq=True):
    b = Builder(folded, use_fq)
    inp = keras.Input(input_shape, name="input")
    x = b.fq(inp)
    x = b.conv_bn(x, make_divisible(32 * alpha), 3, 2)
    cfg = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
           (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
    in_c = make_divisible(32 * alpha)
    for t, c, n, s in cfg:
        out_c = make_divisible(c * alpha)
        for i in range(n):
            stride = s if i == 0 else 1
            sc = x
            h = x
            if t != 1:
                h = b.conv_bn(h, in_c * t, 1, 1)
            h = b.conv_bn(h, None, 3, stride, depthwise=True)
            h = b.conv_bn(h, out_c, 1, 1, act=False)   # linear bottleneck
            if stride == 1 and in_c == out_c:
                h = layers.Add(name=b._name("add"))([sc, h])
                h = b.fq(h)
            x = h
            in_c = out_c
    x = b.conv_bn(x, 1280 if alpha <= 1.0 else make_divisible(1280 * alpha), 1, 1)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = b.fq(x)
    x = layers.Dense(classes, name="logits")(x)
    x = b.fq(x)
    return keras.Model(inp, x, name="mobilenetv2_035"), b.pairs


def std_cnn(folded=False, input_shape=(96, 96, 3), classes=2, widths=(32, 64, 128, 256, 256), use_fq=True):
    """Conventional (non-separable) CNN baseline of comparable depth."""
    b = Builder(folded, use_fq)
    inp = keras.Input(input_shape, name="input")
    x = b.fq(inp)
    for i, w in enumerate(widths):
        x = b.conv_bn(x, w, 3, 2 if i < 4 else 1)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = b.fq(x)
    x = layers.Dense(classes, name="logits")(x)
    x = b.fq(x)
    return keras.Model(inp, x, name="std_cnn"), b.pairs


BUILDERS = {"mobilenetv2_035": mobilenetv2, "std_cnn": std_cnn}


# ----------------------------------------------------------------- analysis utils
def count_macs(model):
    """Multiply-accumulate count for Conv2D / DepthwiseConv2D / Dense layers."""
    total, per_layer = 0, []
    for l in model.layers:
        if isinstance(l, layers.DepthwiseConv2D):
            _, h, w, c = l.output.shape
            k = l.kernel_size[0] * l.kernel_size[1]
            m = h * w * c * k * l.depth_multiplier
        elif isinstance(l, layers.Conv2D):
            _, h, w, co = l.output.shape
            ci = l.input.shape[-1]
            k = l.kernel_size[0] * l.kernel_size[1]
            m = h * w * co * k * ci // l.groups
        elif isinstance(l, layers.Dense):
            m = l.input.shape[-1] * l.units
        else:
            continue
        total += m
        per_layer.append((l.name, int(m)))
    return int(total), per_layer


def param_breakdown(model):
    """Return (#weights, #biases) for compute layers (deployment graph)."""
    nw = nb = 0
    for l in model.layers:
        if isinstance(l, (layers.Conv2D, layers.DepthwiseConv2D, layers.Dense)):
            ws = l.get_weights()
            nw += ws[0].size
            if len(ws) > 1:
                nb += ws[1].size
    return int(nw), int(nb)


def peak_activation_bytes(model, bytes_per_elem=1):
    """Rough peak SRAM for activations: for each compute op, live = inputs + output,
    plus any residual tensor kept alive across an inverted-residual block."""
    peak = 0
    for l in model.layers:
        if isinstance(l, (FakeQuant, layers.ReLU, layers.InputLayer)):
            continue
        ins = l.input if isinstance(l.input, list) else [l.input]
        size = sum(int(np.prod(t.shape[1:])) for t in ins) + int(np.prod(l.output.shape[1:]))
        peak = max(peak, size)
    # residual: largest block input that must stay alive while the expanded tensor exists
    return int(peak * bytes_per_elem)
