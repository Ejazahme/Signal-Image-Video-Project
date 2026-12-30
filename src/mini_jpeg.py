import heapq
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from deblock import deblock_plane, thresholds

q_luma = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)

q_chroma = np.full((8, 8), 99.0)
q_chroma[:4, :4] = [
    [17, 18, 24, 47],
    [18, 21, 26, 66],
    [24, 26, 56, 99],
    [47, 66, 99, 99]]

fixed_header_bytes = 2 + 2 * (2 + 2 + 1 + 64) + (2 + 2 + 15) + (2 + 2 + 10) + 2
components = (("y", 0, 1), ("cb", 2, 3), ("cr", 2, 3))


def zigzag_indices():
    order = sorted(((i, j) for i in range(8) for j in range(8)),
                   key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else -p[0]))
    return np.array([i * 8 + j for i, j in order])


zz = zigzag_indices()


def dct_matrix(n=8):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    c[0, :] = np.sqrt(1.0 / n)
    return c


c8 = dct_matrix()


def scale_table(base, quality):
    quality = min(max(int(quality), 1), 100)
    s = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    return np.clip(np.floor((s * base + 50.0) / 100.0), 1, 255)


def rgb_to_ycbcr(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    return np.stack([r, g, b], axis=-1)


def to_blocks(plane):
    h, w = plane.shape
    return plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def from_blocks(blocks):
    nby, nbx = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(nby * 8, nbx * 8)


def quantize_plane(plane, table):
    f = c8 @ to_blocks(plane - 128.0) @ c8.T
    q = np.rint(f / table).astype(np.int32)
    grid = q.shape[:2]
    return q.reshape(-1, 64)[:, zz], grid


def dequantize_plane(coefs, grid, table):
    full = np.zeros((coefs.shape[0], 64))
    full[:, zz] = coefs
    f = full.reshape(grid[0], grid[1], 8, 8) * table
    return from_blocks(c8.T @ f @ c8) + 128.0



def category(v):
    return int(abs(v)).bit_length()


def amplitude_bits(v, s):
    return 0 if s == 0 else (v if v > 0 else v + (1 << s) - 1)


def amplitude_value(bits, s):
    return 0 if s == 0 else (bits if bits >= (1 << (s - 1)) else bits - (1 << s) + 1)


def plane_symbols(coefs, dc_t, ac_t):
    out = []
    diff = np.diff(coefs[:, 0], prepend=0)
    ac = coefs[:, 1:]
    rows, cols = np.nonzero(ac)
    starts = np.searchsorted(rows, np.arange(coefs.shape[0] + 1))
    for b in range(coefs.shape[0]):
        d = int(diff[b])
        s = category(d)
        out.append((dc_t, s, amplitude_bits(d, s), s))
        last = -1
        for k in range(starts[b], starts[b + 1]):
            pos = int(cols[k])
            run = pos - last - 1
            last = pos
            while run > 15:
                out.append((ac_t, 0xF0, 0, 0))
                run -= 16
            v = int(ac[b, pos])
            s = category(v)
            out.append((ac_t, (run << 4) | s, amplitude_bits(v, s), s))
        if last < 62:
            out.append((ac_t, 0x00, 0, 0))
    return out


def code_lengths(freq):
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    heap = [(c, i, [s]) for i, (s, c) in enumerate(sorted(freq.items()))]
    heapq.heapify(heap)
    lengths = dict.fromkeys(freq, 0)
    uid = len(heap)
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            lengths[s] += 1
        heapq.heappush(heap, (c1 + c2, uid, s1 + s2))
        uid += 1
    return lengths


def canonical_codes(lengths):
    codes, code, prev = {}, 0, 0
    for s, l in sorted(lengths.items(), key=lambda t: (t[1], t[0])):
        code <<= l - prev
        codes[s] = (code, l)
        code += 1
        prev = l
    return codes


def pack(stream, huff):
    parts = []
    for t, s, extra, n in stream:
        code, l = huff[t][s]
        parts.append(format(code, "0{}b".format(l)))
        if n:
            parts.append(format(extra, "0{}b".format(n)))
    bits = "".join(parts)
    bits += "1" * ((-len(bits)) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""


def parse(payload, huff, grids):
    bits = bin(int.from_bytes(payload, "big"))[2:].zfill(len(payload) * 8)
    dec = {t: {(l, c): s for s, (c, l) in huff[t].items()} for t in huff}
    maxlen = {t: max(l for _, l in huff[t].values()) for t in huff}
    pos = 0

    def read_symbol(t):
        nonlocal pos
        code = 0
        for l in range(1, maxlen[t] + 1):
            code = (code << 1) | (bits[pos + l - 1] == "1")
            if (l, code) in dec[t]:
                pos += l
                return dec[t][(l, code)]
        raise ValueError("bad huffman code")

    def read_bits(n):
        nonlocal pos
        v = int(bits[pos:pos + n], 2) if n else 0
        pos += n
        return v

    coefs = {}
    for name, dc_t, ac_t in components:
        nb = grids[name][0] * grids[name][1]
        c = np.zeros((nb, 64), np.int32)
        prev = 0
        for b in range(nb):
            s = read_symbol(dc_t)
            prev += amplitude_value(read_bits(s), s)
            c[b, 0] = prev
            k = 1
            while k < 64:
                sym = read_symbol(ac_t)
                if sym == 0x00:
                    break
                if sym == 0xF0:
                    k += 16
                    continue
                k += sym >> 4
                s = sym & 15
                c[b, k] = amplitude_value(read_bits(s), s)
                k += 1
        coefs[name] = c
    return coefs


@dataclass
class Encoded:
    payload: bytes
    header_bytes: int
    coefs: dict
    grids: dict
    huff: dict
    tables: dict
    size: tuple
    subsample: bool
    entropy_bytes: float = 0.0

    @property
    def bpp(self):
        return (len(self.payload) + self.header_bytes) * 8.0 / (self.size[0] * self.size[1])


def encode(img, quality, subsample=True):
    h, w = img.shape[:2]
    rgb = np.pad(img.astype(np.float64) * 255.0, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="edge")
    y, cb, cr = rgb_to_ycbcr(rgb)
    if subsample:
        half = (rgb.shape[1] // 2, rgb.shape[0] // 2)
        cb = cv2.resize(cb.astype(np.float32), half, interpolation=cv2.INTER_AREA).astype(np.float64)
        cr = cv2.resize(cr.astype(np.float32), half, interpolation=cv2.INTER_AREA).astype(np.float64)
    tables = {"luma": scale_table(q_luma, quality), "chroma": scale_table(q_chroma, quality)}
    coefs, grids, stream = {}, {}, []
    for (name, dc_t, ac_t), plane in zip(components, (y, cb, cr)):
        table = tables["luma" if name == "y" else "chroma"]
        coefs[name], grids[name] = quantize_plane(plane, table)
        stream += plane_symbols(coefs[name], dc_t, ac_t)
    freq = [Counter() for _ in range(4)]
    for t, s, _, _ in stream:
        freq[t][s] += 1
    huff = {t: canonical_codes(code_lengths(freq[t])) for t in range(4)}
    header = fixed_header_bytes + sum(21 + len(huff[t]) for t in huff)
    bits = sum(n for _, _, _, n in stream)
    for t in range(4):
        total = sum(freq[t].values())
        bits += sum(-c * np.log2(c / total) for c in freq[t].values())
    return Encoded(pack(stream, huff), header, coefs, grids, huff, tables, (h, w), subsample, bits / 8.0)


def reconstruct(enc, from_bitstream=False, deblock_params=None):
    coefs = parse(enc.payload, enc.huff, enc.grids) if from_bitstream else enc.coefs
    planes = {}
    for name, _, _ in components:
        kind = "luma" if name == "y" else "chroma"
        p = dequantize_plane(coefs[name], enc.grids[name], enc.tables[kind])
        if deblock_params is not None:
            alpha, beta = thresholds(enc.tables[kind], *deblock_params)
            p = deblock_plane(p, alpha, beta)
        planes[name] = p
    y, cb, cr = planes["y"], planes["cb"], planes["cr"]
    if enc.subsample:
        full = (y.shape[1], y.shape[0])
        cb = cv2.resize(cb.astype(np.float32), full, interpolation=cv2.INTER_LINEAR).astype(np.float64)
        cr = cv2.resize(cr.astype(np.float32), full, interpolation=cv2.INTER_LINEAR).astype(np.float64)
    rgb = np.clip(ycbcr_to_rgb(y, cb, cr), 0, 255) / 255.0
    return rgb[:enc.size[0], :enc.size[1]].astype(np.float32)
