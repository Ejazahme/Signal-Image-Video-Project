import numpy as np
from scipy.fft import dctn
from skimage.metrics import structural_similarity

import codecs_classic
import data
import mini_jpeg as mj
import metrics

rng = np.random.default_rng(0)


def test_image():
    import tempfile
    d = tempfile.mkdtemp()
    data.make_synthetic(d, count=1, size=(120, 200))
    return data.load_dataset(d)[0][1]


def check_dct():
    x = rng.standard_normal((8, 8))
    mine = mj.c8 @ x @ mj.c8.T
    assert np.allclose(mine, dctn(x, norm="ortho"), atol=1e-9)
    assert np.allclose(mj.c8.T @ mine @ mj.c8, x, atol=1e-9)
    print("ok  dct matches scipy and is invertible")


def check_zigzag():
    assert sorted(mj.zz.tolist()) == list(range(64))
    assert mj.zz[:6].tolist() == [0, 1, 8, 16, 9, 2]
    print("ok  zig-zag order")


def check_psnr_ssim(img):
    noisy = np.clip(img + 0.03 * rng.standard_normal(img.shape).astype(np.float32), 0, 1)
    ref = structural_similarity(img, noisy, channel_axis=2, data_range=1.0,
                                gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    mine = metrics.ssim(img, noisy)
    assert abs(ref - mine) < 2e-3, (ref, mine)
    assert abs(metrics.ssim(img, img) - 1.0) < 1e-9
    mse = np.mean((img.astype(np.float64) - noisy.astype(np.float64)) ** 2)
    assert abs(metrics.psnr(img, noisy) - 10 * np.log10(1 / mse)) < 1e-6
    print("ok  ssim matches skimage (diff {:.1e}), psnr formula".format(abs(ref - mine)))


def check_huffman_roundtrip(img):
    enc = mj.encode(img, 50)
    dec = mj.parse(enc.payload, enc.huff, enc.grids)
    for k in enc.coefs:
        assert np.array_equal(dec[k], enc.coefs[k]), k
    a = mj.reconstruct(enc, from_bitstream=False)
    b = mj.reconstruct(enc, from_bitstream=True)
    assert np.array_equal(a, b)
    print("ok  huffman bitstream decodes to the same coefficients")


def check_quality(img):
    enc = mj.encode(img, 95)
    p = metrics.psnr(img, mj.reconstruct(enc))
    assert p > 28, p
    enc_nosub = mj.encode(img, 100, subsample=False)
    p2 = metrics.psnr(img, mj.reconstruct(enc_nosub))
    assert p2 > 40, p2
    print("ok  mini-jpeg psnr {:.1f} dB at q95 (4:2:0), {:.1f} dB at q100 without subsampling".format(p, p2))


def check_against_pillow(img):
    for q in (20, 50, 80):
        enc = mj.encode(img, q)
        rec = mj.reconstruct(enc)
        _, bpp_p, _, _ = codecs_classic.jpeg(img, q)
        print("    q{}: mini {:.3f} bpp {:.2f} dB | pillow {:.3f} bpp".format(q, enc.bpp, metrics.psnr(img, rec), bpp_p))
    print("ok  mini-jpeg runs next to pillow (compare the rate by eye, tiny test image)")


def check_jpeg2000_rate(img):
    for target in (0.3, 1.0):
        _, bpp, _, _ = codecs_classic.jpeg2000(img, target)
        assert abs(bpp - target) / target < 0.1, (target, bpp)
    print("ok  jpeg2000 rate control lands within 10 percent of the target")


def check_odd_size():
    img = rng.random((37, 53, 3)).astype(np.float32)
    rec = mj.reconstruct(mj.encode(img, 60))
    assert rec.shape == img.shape
    print("ok  odd image sizes")


if __name__ == "__main__":
    im = test_image()
    check_dct()
    check_zigzag()
    check_psnr_ssim(im)
    check_huffman_roundtrip(im)
    check_quality(im)
    check_against_pillow(im)
    check_jpeg2000_rate(im)
    check_odd_size()
    print("all checks passed")
