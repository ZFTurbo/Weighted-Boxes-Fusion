"""Exact comparisons with the original per-cluster fusion helpers."""

import warnings

import numpy as np
import pytest

from ensemble_boxes import ensemble_boxes_nmw as nmw
from ensemble_boxes import ensemble_boxes_wbf as wbf
from ensemble_boxes import ensemble_boxes_wbf_3d as wbf3
from ensemble_boxes._fusion import prefilter_arrays, update_cluster


METHODS = [(wbf, wbf.weighted_boxes_fusion, 2), (wbf3, wbf3.weighted_boxes_fusion_3d, 3),
           (nmw, nmw.non_maximum_weighted, 2)]


def assert_same(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b, strict=True)
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize('mode', ['avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg'])
@pytest.mark.parametrize('overflow', [False, True])
@pytest.mark.parametrize('weights', [None, [1.75, .25, .75], [1., 0., 2.]])
def test_running_sums_match_full_reduction(mode, overflow, weights):
    # One long cluster with repeated model ids, and one model that did not detect it.
    rng = np.random.default_rng(42)
    boxes = [rng.uniform(-.01, .01, (n, 4)) + [.1, .2, .6, .8] for n in (37, 46, 0)]
    scores = [rng.uniform(.05, .45, len(b)) for b in boxes]
    labels = [np.full(len(b), 5) for b in boxes]
    actual = wbf.weighted_boxes_fusion(boxes, scores, labels, weights=weights,
                                       conf_type=mode, allows_overflow=overflow)

    w = np.ones(3) if weights is None else np.array(weights)
    members = [[5, score * w[i], w[i], i, *box] for i in range(2) if w[i]
               for box, score in zip(boxes[i], scores[i])]
    members = np.array(sorted(members, key=lambda row: -row[1]))
    fused = wbf.get_weighted_box(members, mode)
    assert fused.dtype == np.float32
    score, total = map(float, fused[1:3])
    if mode == 'avg':
        score = score * (len(members) if overflow else np.count_nonzero(w)) / w.sum()
    elif mode == 'max':
        score /= w.max()
    elif mode == 'box_and_model_avg':
        score = score * len(members) / total * w[:2].sum() / w.sum()
    else:
        score = score * len(members) / (total + w[2])
    assert_same(actual, (fused[None, 4:].astype(float), np.array([score]), np.array([5.])))


@pytest.mark.parametrize('module,method,dim', METHODS)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_equal_scores_keep_original_order(module, method, dim, dtype):
    rng = np.random.default_rng(21)
    start = rng.uniform(.05, .45, (3, 80, dim))
    boxes = np.concatenate((start, start + .5), axis=2).astype(dtype)
    scores = rng.choice([.25, .5, .75], size=(3, 80)).astype(dtype)
    labels = np.tile([9, 3, 2, 9], (3, 20))
    weights = np.ones(3)
    rows = module.prefilter_boxes(boxes, scores, labels, weights, .5)
    # Preserve first-seen labels and the input to the original unstable score sort.
    mask = scores >= .5
    assert list(rows) == list(dict.fromkeys(labels[mask]))
    for label, group in rows.items():
        take = mask & (labels == label)
        order = scores[take].astype(float).argsort()[::-1]
        np.testing.assert_array_equal(group[:, -2 * dim:], boxes[take][order])
        np.testing.assert_array_equal(group[:, 1], scores[take][order])
    arrays = method(boxes, scores, labels, skip_box_thr=.5)
    lists = method(boxes.tolist(), scores.tolist(), labels.tolist(), skip_box_thr=.5)
    assert_same(arrays, lists)


@pytest.mark.parametrize('module,method,dim', METHODS)
def test_threshold_singleton_and_empty(module, method, dim):
    boxes = np.array([[0.] * dim + [1.] * dim, [0.] * dim + [.5] + [1.] * (dim - 1)])
    data = [boxes], [np.array([.8, .7])], [np.ones(2)]
    assert len(method(*data, iou_thr=.5)[0]) == 2
    assert len(method(*data, iou_thr=np.nextafter(.5, 0.))[0]) == 1
    single = method(*data, skip_box_thr=.8)
    dtype = np.float32 if module is nmw else np.float64
    assert_same(single, (boxes[:1].astype(dtype), np.array([.8], dtype), np.ones(1, dtype)))
    empty = np.empty((0, 2 * dim)), np.empty(0), np.empty(0)
    assert_same(method(*data, weights=[0]), empty)
    assert_same(method(*data, skip_box_thr=.81), empty)
    assert_same(method([[]], [[]], [[]]), empty)


@pytest.mark.parametrize('module,method,dim', METHODS)
def test_repeated_fusion_rounding_and_zero_scores(module, method, dim):
    rng = np.random.default_rng(19)
    boxes = rng.uniform(-.01, .01, (48, 2 * dim)) + ([.1] * dim + [.9] * dim)
    labels = np.ones(len(boxes))
    for scores in (np.linspace(.9, .55, len(boxes)), np.zeros(2)):
        data = [boxes[:len(scores)]], [scores], [labels[:len(scores)]]
        rows = module.prefilter_boxes(*data, np.ones(1), 0.)[1]
        with np.errstate(invalid='ignore'):
            # All members overlap. NMW compares to the first box throughout.
            fused = module.get_weighted_box(rows)
            actual = method(*data)
        dtype = np.float64 if module is wbf else np.float32
        expected = fused[None].astype(dtype)
        assert_same(actual, (expected[:, -2 * dim:], expected[:, 1], expected[:, 0]))


@pytest.mark.parametrize('mode', ['avg', 'max'])
def test_3d_threshold_after_first_fusion(mode):
    # Computing the fused box volume in float64 gives IoU 0.598772568 instead
    # of 0.598772604, putting the last box on the other side of the threshold.
    boxes = [[.1] * 3 + [.8] * 3] * 2 + [[.12] * 3 + [.71] * 3]
    result = wbf3.weighted_boxes_fusion_3d([boxes], [[.75, .5, .4]], [[1] * 3],
                                           iou_thr=.598772586, conf_type=mode)
    assert result[0].shape == (1, 6)
    assert result[0].dtype == np.float32


def test_nmw_keeps_first_box_as_anchor():
    # The last box matches the running WBF center but not the original anchor.
    boxes = np.array([[0., 0., .5, 1.], [.1, 0., .6, 1.], [.2, 0., .7, 1.]])
    data = [boxes], [np.array([.9, .8, .7])], [np.ones(3)]
    assert len(nmw.non_maximum_weighted(*data, iou_thr=.5)[0]) == 2
    assert len(wbf.weighted_boxes_fusion(*data, iou_thr=.5)[0]) == 1


@pytest.mark.parametrize('module,method,dim', METHODS)
def test_warnings_and_nan(module, method, dim):
    boxes = np.array([[1.1] * dim + [-.2] * dim, [.3] * (2 * dim),
                      [np.nan] * dim + [.8] * dim, [-1.] * (2 * dim)])
    scores = np.array([.75, .75, np.nan, .01])
    labels = np.array([1, 1, 2, 3])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = module.prefilter_boxes([boxes], [scores], [labels], np.ones(1), .05)
    axes = 'XYZ'[:dim]
    messages = [f'{a}2 < {a}1 value in box. Swap them.' for a in axes]
    for a in axes:
        messages.extend([f'{a}1 < 0 in box. Set it to 0.',
                         f'{a}2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.'])
    kind = 'area' if dim == 2 else 'volume'
    messages.append(f'Zero {kind} box skipped: {boxes[1]}.')
    assert [(w.category, str(w.message)) for w in caught] == [(UserWarning, m) for m in messages]
    assert list(out) == [1, 2]
    np.testing.assert_array_equal(out[1][0, -2 * dim:], [0.] * dim + [1.] * dim)
    assert np.isnan(out[2][0, 1])
    assert np.isnan(out[2][0, -2 * dim:-dim]).all()


@pytest.mark.parametrize('module,method,dim', METHODS)
@pytest.mark.parametrize('field', ['scores', 'labels'])
def test_mismatched_lengths(module, method, dim, field, capsys):
    scores = np.ones(0 if field == 'scores' else 1)
    labels = np.ones(0 if field == 'labels' else 1)
    with pytest.raises(SystemExit):
        method([np.ones((1, 2 * dim))], [scores], [labels])
    assert capsys.readouterr().out == f'Error. Length of boxes arrays not equal to length of {field} array: 1 != 0\n'


@pytest.mark.parametrize('module,method,dim', METHODS)
def test_threshold_precedes_score_conversion(module, method, dim):
    # float32(.7) is below the double precision .7. Which scores pass depends
    # on the scalar promotion rules in the installed version of NumPy.
    scores = np.array([.6, .7, .8], np.float32)
    boxes = np.tile([0.] * dim + [1.] * dim, (3, 1))
    labels = np.array([3., 2., 1.])
    for thr in (.7, np.float64(.7), np.float32(.7)):
        result = module.prefilter_boxes([boxes], [scores], [labels], np.ones(1), thr)
        assert list(result) == [int(lab) for lab, score in zip(labels, scores) if not score < thr]


def test_invalid_confidence_and_weight_count(capsys):
    data = [[[0., 0., 1., 1.]]], [[.75]], [[1]]
    with pytest.raises(SystemExit):
        wbf.weighted_boxes_fusion(*data, conf_type='unsupported')
    assert 'Unknown conf_type: unsupported' in capsys.readouterr().out
    for _, method, dim in METHODS:
        args = [[[0.] * dim + [1.] * dim]], data[1], data[2]
        assert_same(method(*args, weights=[1, 2]), method(*args))
        assert 'incorrect number of weights' in capsys.readouterr().out
    assert_same(wbf3.weighted_boxes_fusion_3d([[[0.] * 3 + [1.] * 3]], *data[1:], conf_type='bad'),
                wbf3.weighted_boxes_fusion_3d([[[0.] * 3 + [1.] * 3]], *data[1:]))
    assert 'Unknown conf_type: bad' in capsys.readouterr().out


@pytest.mark.parametrize('module,method,dim', METHODS)
def test_large_integer_keys_are_grouped_before_casting(module, method, dim):
    boxes = np.tile([0.] * dim + [1.] * dim, (4, 1))
    scores = np.full(4, .75)
    labels = np.array([2**53, 2**53 + 1, -2**53, -2**53 - 1], dtype=np.int64)
    groups = module.prefilter_boxes([boxes], [scores], [labels], np.ones(1), 0.)
    assert list(groups) == labels.tolist()
    assert len(method([boxes], [scores], [labels])[0]) == 4


def test_prefilter_preserves_arbitrary_precision_integer_weights():
    args = [np.array([[0., 0., 1., 1.]])], [np.array([.5])], [np.array([0])]
    weight = 2**65 + 1
    rows = wbf.prefilter_boxes(*args, np.array([weight], dtype=object), 0.)[0]
    assert rows.dtype == object
    assert rows[0, 2] == weight


@pytest.mark.parametrize('module,method,dim', METHODS)
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
@pytest.mark.parametrize('threshold_type', [np.float16, np.float32])
def test_low_precision_fast_paths(module, method, dim, dtype, threshold_type):
    rng = np.random.default_rng(8723)
    boxes = rng.uniform(-.02, .02, (3, 13, 2 * dim)) + ([.1] * dim + [.8] * dim)
    scores = rng.uniform(.05, .96, (3, 13)).astype(dtype)
    scores[:, :3] = [.3, .5, .7]
    labels = rng.integers(0, 3, scores.shape).astype(dtype)
    data = boxes.astype(dtype), scores, labels
    weights = np.array([1.113, .719, 2.087], dtype=dtype)
    skip, iou = threshold_type(.3), threshold_type(.55)
    groups = prefilter_arrays(*data, weights, skip, dim, with_model=module is wbf)
    assert groups is not None
    assert all(module.can_accumulate(rows, iou) for rows in groups.values())
    # A list of rows forces the scalar filter without changing scalar dtypes.
    reference = module.prefilter_boxes([list(b) for b in data[0]], scores, labels, weights, skip)
    assert list(groups) == list(reference)
    assert_same(groups.values(), reference.values())

    modes = ['avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg']
    if module is not wbf:
        modes = [None] if module is nmw else modes[:2]
    kwargs = dict(weights=weights, skip_box_thr=skip, iou_thr=iou)
    options = [dict(kwargs, conf_type=m) if m else kwargs for m in modes]
    actual = [method(*data, **opt) for opt in options]
    # Requesting underflow warnings forces the original scalar helpers.
    with np.errstate(under='warn'):
        for result, opt in zip(actual, options):
            assert_same(result, method(*data, **opt))


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
@pytest.mark.parametrize('mode', ['box_and_model_avg', 'absent_model_aware_avg'])
def test_model_reductions_match_numpy(dtype, mode):
    # Traverse models in score order, with a duplicate and different numbers
    # of present/absent models on both sides of NumPy's pairwise sum boundary.
    rng = np.random.default_rng(13)
    weights = np.exp2(rng.uniform(-5, 5, 19)).astype(dtype)
    labels = [np.array([0, 0, 1] if i < 2 else [0] if i < 15 else []) for i in range(len(weights))]
    boxes = [np.tile([.1, .2, .7, .8], (len(lab), 1)) for lab in labels]
    scores = [rng.uniform(.2, .9, len(b)) for b in boxes]
    data = boxes, scores, labels, weights
    with np.errstate(under='warn'):
        expected = wbf.weighted_boxes_fusion(*data, conf_type=mode)
    assert_same(wbf.weighted_boxes_fusion(*data, conf_type=mode), expected)


@pytest.mark.parametrize('module,method,dim', METHODS)
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_iou_midpoint_is_compared_at_original_precision(module, method, dim, dtype):
    # 2D compares np.float64; 3D and NMW compare Python floats returned by JIT.
    for thr in (dtype(.5), np.nextafter(dtype(.5), dtype(1))):
        mid = (float(thr) + float(np.nextafter(thr, dtype(1)))) / 2
        for width in (np.nextafter(mid, 0.), mid, np.nextafter(mid, 1.)):
            boxes = np.tile([0.] * dim + [1.] * dim, (2, 1))
            boxes[1, dim] = width
            data = [boxes], [np.array([.9, .8])], [np.ones(2)]
            with np.errstate(under='warn'):
                expected = method(*data, iou_thr=thr)
            assert_same(method(*data, iou_thr=thr), expected)


def test_update_cluster_uses_the_full_coordinate_tail():
    first = np.array([1., .75, 1., 0., -.0, .1, .2, .7, .8, .9])
    second = np.array([1., .25, 1., 1., -.0, .2, .3, .8, .9, 1.])
    out = np.full_like(first, np.nan)
    update_cluster(np.empty_like(first), first, second, 2, False, 4, out)
    coords = np.zeros(6, dtype=np.float32)
    for row in (first, second):
        coords += row[1] * row[4:]
    assert_same([out[4:]], [coords.astype(float)])


@pytest.mark.parametrize('mode', ['box_and_model_avg', 'absent_model_aware_avg'])
def test_tiny_cluster_weight_keeps_numpy_division_warning(mode):
    data = [np.tile([0., 0., .8, .8], (2, 1))], [np.array([.7, .5])], [np.ones(2)]
    with pytest.warns(RuntimeWarning, match='invalid value encountered in scalar divide'):
        _, scores, _ = wbf.weighted_boxes_fusion(*data, weights=[1e-50], conf_type=mode)
    assert np.isnan(scores[0])
