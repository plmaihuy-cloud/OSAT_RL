"""Minimal torch-free reader for torch.save() zip checkpoints of float32 state_dicts."""
import pickle, zipfile, collections
import numpy as np

class _Storage:
    def __init__(self, key, dtype): self.key, self.dtype = key, dtype

def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    arr = storage.arr
    if len(size) == 0:
        return arr[offset].copy()
    n = 1
    for s in size: n *= s
    st = [x * arr.itemsize for x in stride]
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size), strides=tuple(st)).copy()

class _DT:
    def __init__(self, np_dtype): self.np = np_dtype

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
           "IntStorage": np.int32, "BoolStorage": np.bool_, "HalfStorage": np.float16}

def load(path):
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    root = names[0].split("/")[0]
    pkl = [n for n in names if n.endswith("data.pkl")][0]
    prefix = pkl[:-len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if mod == "torch" and name in _DTYPES:
                return _DT(_DTYPES[name])
            if mod == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *a: data
            if mod == "torch" and name == "device":
                return lambda *a: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, dt, key, loc, numel = pid
            raw = zf.read(f"{prefix}data/{key}")
            s = _Storage(key, dt.np)
            s.arr = np.frombuffer(raw, dtype=dt.np)
            return s

    with zf.open(pkl) as f:
        return U(f).load()

class NPMLP:
    """Linear-Tanh-Linear-Tanh-Linear, matching OSAT_RL_Final.MLP."""
    def __init__(self, sd):
        ks = sorted({k.split(".")[1] for k in sd}, key=int)
        self.W = [sd[f"net.{k}.weight"] for k in ks]
        self.b = [sd[f"net.{k}.bias"] for k in ks]
    def __call__(self, x):
        h = np.asarray(x, dtype=np.float32)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W.T + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
        return h
    def n_params(self):
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))
