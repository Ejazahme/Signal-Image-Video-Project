import cv2
import numpy as np


def psnr(x, y):
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    if mse == 0:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)


def gaussian_kernel(size=11, sigma=1.5):
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    k = np.outer(g, g)
    return k / k.sum()


def ssim_channel(x, y, kernel, c1, c2):
    f = lambda a: cv2.filter2D(a, -1, kernel, borderType=cv2.BORDER_REFLECT)
    mx, my = f(x), f(y)
    vx = f(x * x) - mx * mx
    vy = f(y * y) - my * my
    cxy = f(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    p = kernel.shape[0] // 2
    return float(s[p:-p, p:-p].mean())


def ssim(x, y, size=11, sigma=1.5):
    k = gaussian_kernel(size, sigma)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    return float(np.mean([ssim_channel(x[..., c], y[..., c], k, c1, c2) for c in range(3)]))


def blockiness(x, block=8):
    y = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).astype(np.float64)
    num, den = [], []
    for a in (y, y.T):
        d = np.abs(np.diff(a, axis=1))
        border = (np.arange(d.shape[1]) % block) == block - 1
        num.append(d[:, border].mean())
        den.append(d[:, ~border].mean())
    return float(np.mean(num) / (np.mean(den) + 1e-12))


def blocking(ref, rec):
    return blockiness(rec) - blockiness(ref)


def to_tensor(x):
    import torch
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None].astype(np.float32)))


def msssim(x, y):
    import torch
    from pytorch_msssim import ms_ssim
    with torch.no_grad():
        return float(ms_ssim(to_tensor(x), to_tensor(y), data_range=1.0, size_average=True))


_lpips_net = None


def load_lpips(lpips, torch, pnet_rand=False, net_name="alex"):
    import os
    net = lpips.LPIPS(pretrained=False, net=net_name, pnet_rand=pnet_rand, verbose=False)
    path = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", net_name + ".pth")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
    return net.eval()


def lpips_distance(x, y):
    import lpips
    import torch
    global _lpips_net
    if _lpips_net is None:
        _lpips_net = load_lpips(lpips, torch)
    with torch.no_grad():
        return float(_lpips_net(to_tensor(x) * 2 - 1, to_tensor(y) * 2 - 1).item())


def all_metrics(ref, rec):
    rec = np.clip(rec, 0.0, 1.0)
    return {
        "psnr": psnr(ref, rec),
        "ssim": ssim(ref, rec),
        "msssim": msssim(ref, rec),
        "lpips": lpips_distance(ref, rec),
        "blocking": blocking(ref, rec),
    }
