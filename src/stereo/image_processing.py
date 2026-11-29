import numpy as np


def rgb_to_gray(image: np.ndarray) -> np.ndarray:

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    image = image.astype(np.float32)

    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]

    # uint8に変換しない．
    gray = 0.299 * R + 0.587 * G + 0.114 * B

    return gray


def bilinear(
    image: np.ndarray, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    # 1. Image size
    H, W = image.shape[:2]

    u, v = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    )

    # 2. Valid coordinates
    valid = (
        np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u <= W - 1)
        & (v >= 0)
        & (v <= H - 1)
    )

    # Safe coordinates for indexing
    u = np.where(valid, u, 0)
    v = np.where(valid, v, 0)

    # 3. Coordinates of four neighbors
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)

    u1 = np.minimum(u0 + 1, W - 1)
    v1 = np.minimum(v0 + 1, H - 1)

    # 4. Interpolation coefficients
    alpha = (u - u0).astype(np.float32)
    beta = (v - v0).astype(np.float32)

    # Broadcast weights over RGB channels
    if image.ndim == 3:
        alpha = alpha[..., None]
        beta = beta[..., None]

    # 5. Pixel values
    J00 = image[v0, u0].astype(np.float32)
    J10 = image[v0, u1].astype(np.float32)
    J01 = image[v1, u0].astype(np.float32)
    J11 = image[v1, u1].astype(np.float32)

    # 6. Bilinear interpolation
    result = (
        (1 - alpha) * (1 - beta) * J00
        + alpha * (1 - beta) * J10
        + (1 - alpha) * beta * J01
        + alpha * beta * J11
    )

    # 7. Invalid coordinates
    if image.ndim == 3:
        result = np.where(valid[..., None], result, 0.0)

    else:
        result = np.where(valid, result, 0.0)

    return result, valid
