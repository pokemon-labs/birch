"""A checkpoint's weights to the pkmn.ai bundle's weight file, without torch
(2026-11-27; the reader and the .bin writer are oak's ataraxos/arena/export.py's):

    python tools/arena/export_weights.py CKPT_OR_NPZ OUT.npz|OUT.bin [--weights ema|net]

A torch checkpoint is a zip: `data.pkl` (a pickle whose tensors are
persistent ids naming raw storages) and `data/KEY` (the storages' bytes).
`load` reads it with a restricted unpickler: torch's tensor rebuilders and
storage classes become numpy, a few plain containers and numpy's own
classes are allowed, and anything else becomes an inert stub (the
optimizer's or the RNG's odds and ends; never called).

OUT.npz: the state dict's arrays, unchanged, and `__size__`, the config's
size name (birch.nn.causal.SIZES); torch can load it into make_net (the
fidelity check, tools/arena/check_net.py, does). The input can be such an
npz too.

OUT.bin, src/net.hpp's (`write`): "BIRCHNET1\\n", text lines "cfg KEY VALUE"
and "t NAME OFFSET DIM...", "end\\n", zero padding to HEADER bytes, then each
tensor as little-endian float32 at OFFSET (from the data's start, 64-byte
aligned). The config is what the shapes don't say, heads and window, from
the size name (SIZES below mirrors causal.py's; check_net.py compares)."""

import argparse
import io
import pickle
import sys
import zipfile

import numpy as np

MAGIC = b"BIRCHNET1\n"
HEADER = 1 << 16  # the text header's room; the data starts here
ALIGN = 64

# birch.nn.causal.SIZES' (heads, window) per size name
SIZES = {"cs": (4, 32), "cs2": (4, 32), "cs_tiny": (2, 6)}

DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "BFloat16Storage": "bfloat16", "LongStorage": np.int64, "IntStorage": np.int32,
    "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class Stub:
    """Whatever the checkpoint pickles that the net doesn't need."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return Stub()

    def __setstate__(self, state):
        pass


class StorageType:
    def __init__(self, name):
        self.name = name


def rebuild_tensor(storage, offset, size, stride, *rest):
    data, dtype = storage
    item = np.dtype(dtype).itemsize
    if not size:
        return data[offset].copy()
    return np.lib.stride_tricks.as_strided(data[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


def rebuild_parameter(data, *rest):
    return data


class Unpickler(pickle.Unpickler):
    ALLOWED = {("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset"),
               ("builtins", "slice"), ("builtins", "complex"),
               ("_codecs", "encode")}  # numpy arrays' bytes in protocol 2

    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix, self.cache = zf, prefix, {}

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return rebuild_parameter
        if module == "torch" and name in DTYPES:
            return StorageType(name)
        if (module, name) in self.ALLOWED or module.split(".")[0] == "numpy" and name in (
                "_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(module, name)
        return Stub

    def persistent_load(self, pid):
        kind, stype, key, _location, numel = pid[:5]
        assert kind == "storage", pid
        name = stype.name if isinstance(stype, StorageType) else "?"
        if name not in DTYPES:
            raise ValueError(f"storage type {stype!r}")
        if key not in self.cache:
            raw = self.zf.read(f"{self.prefix}data/{key}")
            dtype = DTYPES[name]
            if dtype == "bfloat16":
                a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                dtype = np.float32
            else:
                a = np.frombuffer(raw, dtype)
            self.cache[key] = (a, dtype)
        return self.cache[key]


def load(path):
    """The checkpoint's pickled object, its tensors as numpy arrays."""
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("data.pkl") and n.count("/") == 1]
        if len(pkl) != 1:
            raise ValueError(f"{path}: not a torch zip checkpoint ({pkl})")
        prefix = pkl[0][:-len("data.pkl")]
        order = prefix + "byteorder"
        if order in zf.namelist() and zf.read(order).strip() != b"little":
            raise ValueError("big-endian checkpoint")
        return Unpickler(io.BytesIO(zf.read(pkl[0])), zf, prefix).load()


def net_config(size, weights):
    """src/net.hpp's config: what the shapes give, heads and window by size."""
    if size not in SIZES:
        raise ValueError(f"size {size!r} not in SIZES (mirror birch.nn.causal.SIZES)")
    heads, window = SIZES[size]
    count = lambda p: len({k.split(".")[len(p.split("."))] for k in weights if k.startswith(p + ".")})
    return dict(
        d=weights["norm.weight"].shape[0], heads=heads, window=window,
        ff=weights["layers.0.ff.0.weight"].shape[0],
        field_d=weights["line_encoder.slot.0.weight"].shape[0],
        line_ff=weights["line_encoder.mlp.0.weight"].shape[0],
        max_lines=weights["line_pos"].shape[0], max_pos=weights["pos"].shape[0],
        depth=count("history_encoder.layers"), update_depth=count("update_encoder.encoder.layers"),
        causal_depth=count("layers"), state=int("weather.weight" in weights))


def write(path, config, weights):
    lines, off, blobs = [MAGIC.decode()], 0, []
    for k, v in config.items():
        lines.append(f"cfg {k} {v}\n")
    for name in sorted(weights):
        a = np.ascontiguousarray(weights[name], dtype="<f4")
        lines.append(f"t {name} {off} {' '.join(str(s) for s in a.shape)}\n".replace("  ", " "))
        blobs.append((off, a))
        off += -(-a.nbytes // ALIGN) * ALIGN
    lines.append("end\n")
    head = "".join(lines).encode()
    if len(head) > HEADER:
        raise ValueError(f"header {len(head)} > {HEADER}")
    with open(path, "wb") as f:
        f.write(head + b"\0" * (HEADER - len(head)))
        for o, a in blobs:
            f.seek(HEADER + o)
            f.write(a.tobytes())
        f.truncate(HEADER + off)


def read(path, weights="ema"):
    """(state dict {name: array}, size name) from a checkpoint or an npz."""
    if path.endswith(".npz"):
        z = np.load(path)
        return {k: z[k] for k in z.files if k != "__size__"}, str(z["__size__"])
    ck = load(path)
    return {k: np.ascontiguousarray(v) for k, v in ck[weights].items()}, ck["config"]["size"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a checkpoint (.pt) or this script's .npz")
    ap.add_argument("out", help=".npz (the state dict) or .bin (src/net.hpp's)")
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    a = ap.parse_args(argv)
    w, size = read(a.src, a.weights)
    params = sum(v.size for v in w.values())
    dtypes = sorted({str(v.dtype) for v in w.values()})
    if a.out.endswith(".bin"):
        cfg = net_config(size, w)
        write(a.out, cfg, w)
        print(f"{a.out}: {len(w)} tensors, {params / 1e6:.2f}M values, config {cfg}", file=sys.stderr)
    else:
        np.savez(a.out, __size__=np.array(size), **w)
        print(f"{a.out}: {len(w)} tensors, {params / 1e6:.2f}M values, dtypes {dtypes}, size {size!r}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
