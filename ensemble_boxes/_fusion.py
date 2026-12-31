"""Common fast paths for axis-aligned boxes.

The kernels built on this module do not use numba's cache=True: it makes the import fail when
there is no writable cache directory, and it does not notice changes in functions inlined from
another file.
"""

import numpy as np
from numba import njit


def _threshold(value):
    return (isinstance(value, (int, float, np.integer, np.float16, np.float32, np.float64))
            and 0 <= value <= 1)


def match_threshold(thr):
    """Convert the first Python-float > NumPy-scalar comparison to a double cutoff.

    NMW and 3D compare a boxed Python float to the threshold, then to the
    previous winning Python float. Under weak promotion only the first
    comparison rounds to the threshold's precision. Include a midpoint tie
    precisely when rounding it to that precision would round up.
    """
    if isinstance(thr, (np.float16, np.float32)) and np.result_type(1., thr).itemsize < 8:
        midpoint = (float(thr) + float(np.nextafter(thr, type(thr)(np.inf)))) / 2
        if midpoint > thr:
            return float(np.nextafter(midpoint, -np.inf))
        return midpoint
    return float(thr)


def prefilter_arrays(boxes, scores, labels, weights, thr, dimensions, with_model=False):
    """Return None to let the scalar implementation handle warnings and unusual inputs."""
    if not all(type(x) in (list, tuple, np.ndarray) for x in (boxes, scores, labels, weights)):
        return None
    if not (len(boxes) == len(scores) == len(labels) == len(weights)):
        return None
    if not _threshold(thr) or np.geterr()['under'] != 'ignore':
        return None
    offset = 4 if with_model else 2
    chunks = []
    for t, (b, s, lab) in enumerate(zip(boxes, scores, labels)):
        if not (type(b) is type(s) is type(lab) is np.ndarray
                and s.ndim == lab.ndim == 1 and b.shape == (len(s), 2 * dimensions)
                and len(lab) == len(s) and b.dtype.kind in 'fiu' and s.dtype.kind == 'f'
                and lab.dtype.kind in 'iuf' and max(b.itemsize, s.itemsize, lab.itemsize) <= 8):
            return None
        if not len(s):
            continue
        # Match scalar comparisons, including NumPy's promotion of a Python threshold.
        keep = ~(s.astype(np.result_type(s[0], thr), copy=False) < thr)
        if not keep.any():
            continue
        coords = b[keep].astype(np.float64, copy=False)
        classes = lab[keep].astype(np.float64, copy=False)
        weight = weights[t]
        # Tiny sides can underflow in the scalar area/volume test. Never silently
        # correct invalid inputs here: the original loop issues warnings in row order.
        if not (coords.min() >= 0 and coords.max() <= 1
                and (coords[:, dimensions:] - coords[:, :dimensions]).min() > 1e-100):
            return None
        # Beyond this range distinct integer labels can round to the same
        # float64 key, including rounding *onto* either endpoint.
        if not (classes.min() > -(2 ** 53) and classes.max() < 2 ** 53):
            return None
        # Compare as Python scalars: casting 2**53 to float16 would overflow.
        scalar_weight = weight.item() if isinstance(weight, np.generic) else weight
        if not isinstance(scalar_weight, (int, float)) or not 0 < scalar_weight < 2 ** 53:
            return None
        values = s[keep].astype(np.float64, copy=False)
        if not (values.min() >= 0 and values.max() <= 1):
            return None
        rows = np.empty((len(values), offset + 2 * dimensions))
        rows[:, 0] = classes.astype(np.int64, copy=False)
        # A Python float is weakly typed on NumPy 2. Round the operands
        # before multiplication, just like float(score) * weights[t].
        rows[:, 1] = values.astype(np.result_type(1., weight), copy=False) * weight
        if with_model:
            rows[:, 2] = weight
            rows[:, 3] = t
        rows[:, offset:] = coords
        chunks.append(rows)

    if not chunks:
        return {}
    rows = np.concatenate(chunks)
    # Stable grouping preserves model and row order *before* the original
    # (unstable) descending score sort. Visit labels in first-occurrence order.
    order = rows[:, 0].argsort(kind='stable')
    grouped = rows[order]
    starts = np.r_[0, np.flatnonzero(np.diff(grouped[:, 0])) + 1]
    ends = np.r_[starts[1:], len(rows)]
    result = {}
    for i in order[starts].argsort():
        group = grouped[starts[i]:ends[i]]
        result[int(group[0, 0])] = group[group[:, 1].argsort()[::-1]]
    return result


@njit(inline='always')
def update_cluster(sums, first, row, count, use_max, offset, out):
    """Append one member, keeping the undivided sums separate from the center."""
    if count == 2:
        sums[1] = first[1]
        if offset == 4:
            sums[2] = first[2]
        for k in range(offset, out.shape[0]):
            sums[k] = np.float32(0. + first[1] * first[k])

    sums[1] += row[1]
    out[0] = np.float32(first[0])
    # The first member has the largest score, since the input is sorted.
    out[1] = np.float32(first[1] if use_max else sums[1] / count)
    if offset == 4:
        sums[2] += row[2]
        out[2] = np.float32(sums[2])
        out[3] = -1
    for k in range(offset, out.shape[0]):
        # get_weighted_box adds a float64 product to a float32 running sum.
        sums[k] = np.float32(sums[k] + row[1] * row[k])
        out[k] = np.float32(sums[k] / sums[1])


def confidence_divisor(weights, use_max, absent=False):
    """Compute the invariant scalar once, retaining NumPy's reduction dtype."""
    if weights.ndim != 1 or weights.dtype.kind not in 'iuf' or weights.itemsize > 8:
        return None
    # A positive weight can round to zero in a merged float32 row.
    if not (float(weights.min()) >= np.finfo(np.float32).tiny and float(weights.max()) < 2 ** 53):
        return None
    # Leave warnings and exceptional division to the original rescaling loop.
    with np.errstate(over='ignore', invalid='ignore'):
        scale = weights.max() if use_max else weights.sum()
    if np.isfinite(scale) and scale > 0:
        return 1. if absent else float(scale)
    return None


def can_accumulate(boxes, iou_thr):
    # Keep zero/negative confidence, non-finite values and possible float32
    # overflow on the public helper's path, including its divide warnings.
    return (_threshold(iou_thr) and boxes.dtype == np.float64 and np.geterr()['under'] == 'ignore'
            and boxes[:, 1].min() > 0 and np.abs(boxes).max() < 1e20)
