import time

import numpy as np
import torch

torch.set_num_threads(2)

model_names = {
    "bmshj2018": "bmshj2018_hyperprior",
    "mbt2018": "mbt2018_mean",
    "cheng2020": "cheng2020_anchor",
}
quality_ranges = {"bmshj2018": range(1, 9), "mbt2018": range(1, 9), "cheng2020": range(1, 7)}

_models = {}


def stub_torch_geometric():
    import sys
    import types
    try:
        import torch_geometric.transforms
        return False
    except Exception:
        pass
    for k in [k for k in sys.modules if k == "torch_geometric" or k.startswith("torch_geometric.")]:
        del sys.modules[k]

    class BaseTransform:
        pass

    class Data:
        pass

    def functional_transform(name):
        return lambda cls: cls

    root = types.ModuleType("torch_geometric")
    transforms = types.ModuleType("torch_geometric.transforms")
    transforms.BaseTransform = BaseTransform
    transforms.Center = type("Center", (BaseTransform,), {})
    data = types.ModuleType("torch_geometric.data")
    data.Data = Data
    datapipes = types.ModuleType("torch_geometric.data.datapipes")
    datapipes.functional_transform = functional_transform
    root.transforms, root.data, data.datapipes = transforms, data, datapipes
    sys.modules.update({"torch_geometric": root, "torch_geometric.transforms": transforms,
                        "torch_geometric.data": data, "torch_geometric.data.datapipes": datapipes})
    return True


def get_model(name, quality):
    key = (name, quality)
    if key not in _models:
        stub_torch_geometric()
        from compressai import zoo
        m = getattr(zoo, model_names[name])(quality=quality, pretrained=True).eval()
        m.update(force=True)
        _models[key] = m
    return _models[key]


def pad64(x):
    h, w = x.shape[2:]
    ph, pw = (-h) % 64, (-w) % 64
    return torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")


def run_model(model, img):
    h, w = img.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[None])).float()
    x = pad64(x)
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model.compress(x)
        t1 = time.perf_counter()
        dec = model.decompress(out["strings"], out["shape"])
        t2 = time.perf_counter()
    nbytes = sum(len(s) for group in out["strings"] for s in group)
    rec = dec["x_hat"][0, :, :h, :w].clamp(0, 1).numpy().transpose(1, 2, 0)
    return rec.astype(np.float32), nbytes * 8.0 / (h * w), t1 - t0, t2 - t1


def learned(img, name, quality):
    return run_model(get_model(name, quality), img)


def model_info(name, quality):
    m = get_model(name, quality)
    return sum(p.numel() for p in m.parameters())
