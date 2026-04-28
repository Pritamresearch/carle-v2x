import numpy as np


def xor_masks(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    return np.bitwise_xor(cur, prev)


def rle_encode(flat: np.ndarray):
    """
    Sequential RLE on a flat uint8 array.
    Returns list of [start, length, value] — matches compression_output.csv format.
    Zeros included: a million-zero region = one entry: [0, 1000000, 0].
    """
    if len(flat) == 0:
        return []

    change_idx = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate([[0], change_idx])
    values = flat[starts].tolist()
    lengths = np.diff(np.concatenate([starts, [len(flat)]])).tolist()

    return [[int(s), int(l), int(v)] for s, l, v in zip(starts.tolist(), lengths, values)]


def human_readable_bytes(num, suffix='B'):
    for unit in ['', 'K', 'M', 'G', 'T']:
        if abs(num) < 1024:
            return f"{num:.2f}{unit}{suffix}"
        num /= 1024
    return f"{num:.2f}P{suffix}"


def xor_and_compress(cur_mask: np.ndarray, prev_mask: np.ndarray):
    """
    XOR two priority masks and RLE-compress the result.
    Returns (rle, total_pixels, changed_pixels, original_bytes, compressed_bytes).
    """
    xor = xor_masks(cur_mask, prev_mask)
    flat = xor.ravel()

    total_px = len(flat)
    changed_px = int(np.count_nonzero(flat))

    rle = rle_encode(flat)

    original_bytes   = total_px       # 1 byte per pixel (uint8)
    compressed_bytes = len(rle) * 6  # 3 ints × 2 bytes each (int16)

    return rle, total_px, changed_px, original_bytes, compressed_bytes
