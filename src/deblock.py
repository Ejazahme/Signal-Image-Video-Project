import cv2
import numpy as np


def thresholds(table, c_alpha, c_beta):
    step = float(table[:2, :2].mean())
    return c_alpha * step, c_beta * step


def filter_vertical_borders(p, alpha, beta, block):
    h, w = p.shape
    q0i = np.arange(block, w, block)
    p1, p0, q0, q1 = p[:, q0i - 2], p[:, q0i - 1], p[:, q0i], p[:, q0i + 1]
    mask = (np.abs(p0 - q0) < alpha) & (np.abs(p1 - p0) < beta) & (np.abs(q1 - q0) < beta)
    out = p.copy()
    out[:, q0i - 1] = np.where(mask, (p1 + 2 * p0 + q0) / 4.0, p0)
    out[:, q0i] = np.where(mask, (q1 + 2 * q0 + p0) / 4.0, q0)
    return out


def deblock_plane(plane, alpha, beta, block=8):
    out = filter_vertical_borders(plane.astype(np.float64), alpha, beta, block)
    return filter_vertical_borders(out.T, alpha, beta, block).T


def blur_image(img, sigma=0.8):
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
