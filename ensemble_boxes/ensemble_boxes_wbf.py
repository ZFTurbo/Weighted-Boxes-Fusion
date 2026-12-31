# coding: utf-8
__author__ = 'ZFTurbo: https://kaggle.com/zfturbo'


import warnings
import numpy as np
from numba import njit
from ._fusion import can_accumulate, confidence_divisor, prefilter_arrays, update_cluster


def drop_zero_weight_models(boxes_list, scores_list, labels_list, weights):
    """
    Remove models with zero weight from the ensemble. Their boxes would get zero confidence
    and make the weighted average of a cluster divide by zero. After this, weights=[1, 0] is
    exactly equivalent to passing only the first model with weights=[1].
    """
    keep = [i for i in range(len(weights)) if weights[i] != 0]
    if len(keep) == len(weights):
        return boxes_list, scores_list, labels_list, weights
    return (
        [boxes_list[i] for i in keep],
        [scores_list[i] for i in keep],
        [labels_list[i] for i in keep],
        weights[keep],
    )


def _sort_and_cap_scores(boxes, conf_type, allows_overflow):
    # Repeated detections from a heavier model can push the average above one.
    # Sort first so capping these scores preserves their relative ranking.
    boxes = boxes[boxes[:, 1].argsort()[::-1]]
    if conf_type == 'avg' and not allows_overflow:
        np.minimum(boxes[:, 1], 1.0, out=boxes[:, 1])
    return boxes


def prefilter_boxes(boxes, scores, labels, weights, thr):
    filtered = prefilter_arrays(boxes, scores, labels, weights, thr, 2, with_model=True)
    if filtered is not None:
        return filtered

    # Create dict with boxes stored by its label
    new_boxes = dict()

    for t in range(len(boxes)):

        if len(boxes[t]) != len(scores[t]):
            print('Error. Length of boxes arrays not equal to length of scores array: {} != {}'.format(len(boxes[t]), len(scores[t])))
            exit()

        if len(boxes[t]) != len(labels[t]):
            print('Error. Length of boxes arrays not equal to length of labels array: {} != {}'.format(len(boxes[t]), len(labels[t])))
            exit()

        for j in range(len(boxes[t])):
            score = scores[t][j]
            if score < thr:
                continue
            label = int(labels[t][j])
            box_part = boxes[t][j]
            x1 = float(box_part[0])
            y1 = float(box_part[1])
            x2 = float(box_part[2])
            y2 = float(box_part[3])

            # Box data checks
            if x2 < x1:
                warnings.warn('X2 < X1 value in box. Swap them.')
                x1, x2 = x2, x1
            if y2 < y1:
                warnings.warn('Y2 < Y1 value in box. Swap them.')
                y1, y2 = y2, y1
            if x1 < 0:
                warnings.warn('X1 < 0 in box. Set it to 0.')
                x1 = 0
            if x1 > 1:
                warnings.warn('X1 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.')
                x1 = 1
            if x2 < 0:
                warnings.warn('X2 < 0 in box. Set it to 0.')
                x2 = 0
            if x2 > 1:
                warnings.warn('X2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.')
                x2 = 1
            if y1 < 0:
                warnings.warn('Y1 < 0 in box. Set it to 0.')
                y1 = 0
            if y1 > 1:
                warnings.warn('Y1 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.')
                y1 = 1
            if y2 < 0:
                warnings.warn('Y2 < 0 in box. Set it to 0.')
                y2 = 0
            if y2 > 1:
                warnings.warn('Y2 > 1 in box. Set it to 1. Check that you normalize boxes in [0, 1] range.')
                y2 = 1
            if (x2 - x1) * (y2 - y1) == 0.0:
                warnings.warn("Zero area box skipped: {}.".format(box_part))
                continue

            # [label, score, weight, model index, x1, y1, x2, y2]
            b = [int(label), float(score) * weights[t], weights[t], t, x1, y1, x2, y2]
            if label not in new_boxes:
                new_boxes[label] = []
            new_boxes[label].append(b)

    # Sort each list in dict by score and transform it to numpy array
    for k in new_boxes:
        current_boxes = np.array(new_boxes[k])
        new_boxes[k] = current_boxes[current_boxes[:, 1].argsort()[::-1]]

    return new_boxes


def get_weighted_box(boxes, conf_type='avg'):
    """
    Create weighted box for set of boxes
    :param boxes: set of boxes to fuse
    :param conf_type: type of confidence one of 'avg' or 'max'
    :return: weighted box (label, score, weight, model index, x1, y1, x2, y2)
    """

    box = np.zeros(8, dtype=np.float32)
    coords = box[4:]
    conf = 0
    w = 0
    use_max = conf_type == 'max'
    conf_list = [] if use_max else None
    for b in boxes:
        score = b[1]
        coords += score * b[4:]
        conf += score
        if use_max:
            conf_list.append(score)
        w += b[2]
    box[0] = boxes[0][0]
    if conf_type in ('avg', 'box_and_model_avg', 'absent_model_aware_avg'):
        box[1] = conf / len(boxes)
    elif use_max:
        box[1] = np.maximum.reduce(conf_list)
    box[2] = w
    box[3] = -1 # model index field is retained for consistency but is not used.
    if conf == 0:
        # All scores are zero, so there is nothing to weight by: average the coordinates equally
        coords[:] = np.mean([b[4:] for b in boxes], axis=0)
    else:
        coords /= conf
    return box


def find_matching_box_fast(boxes_list, new_box, match_iou):
    """
        Reimplementation of find_matching_box with numpy instead of loops. Gives significant speed up for larger arrays
        (~100x). This was previously the bottleneck since the function is called for every entry in the array.
    """
    if boxes_list.shape[0] == 0:
        return -1, match_iou

    boxes = boxes_list
    native = (type(boxes) is np.ndarray and type(new_box) is np.ndarray
              and boxes.dtype == np.float64 and new_box.dtype == np.float64
              and boxes.ndim == 2 and new_box.ndim == 1
              and boxes.shape[1] == 8 and new_box.shape[0] == 8)
    matching_box = getattr(find_matching_box_fast, '_matching_box', None) if native else None
    if matching_box is None:
        def iou(x1, y1, x2, y2, new_box, new_area, scalar=False):
            xA = np.maximum(x1, new_box[0])
            yA = np.maximum(y1, new_box[1])
            xB = np.minimum(x2, new_box[2])
            yB = np.minimum(y2, new_box[3])
            intersection = np.maximum(xB - xA, 0) * np.maximum(yB - yA, 0)
            area = (x2 - x1) * (y2 - y1)
            union = area + new_area - intersection
            if scalar and intersection == 0 and union > 0:
                return 0.0
            return intersection / union

        if native:
            scalar_iou = njit(iou, error_model='numpy', inline='always')

            @njit(error_model='numpy')
            def matching_box(boxes, new_box):
                best_idx = 0
                best_iou = -np.inf
                new_area = (new_box[6] - new_box[4]) * (new_box[7] - new_box[5])
                coordinates = new_box[4:]
                for index in range(len(boxes)):
                    value = -1.0
                    if boxes[index, 0] == new_box[0]:
                        value = scalar_iou(boxes[index, 4], boxes[index, 5],
                                           boxes[index, 6], boxes[index, 7], coordinates, new_area, True)
                    if np.isnan(value):
                        return index, value
                    if value > best_iou:
                        best_idx = index
                        best_iou = value
                return best_idx, best_iou

            find_matching_box_fast._matching_box = matching_box
        else:
            coordinates = boxes[:, 4:]
            new_coordinates = new_box[4:]
            x1, y1 = coordinates[:, 0], coordinates[:, 1]
            x2, y2 = coordinates[:, 2], coordinates[:, 3]
            new_area = (new_coordinates[2] - new_coordinates[0]) * (new_coordinates[3] - new_coordinates[1])
            ious = iou(x1, y1, x2, y2, new_coordinates, new_area)
            ious[boxes[:, 0] != new_box[0]] = -1
            best_idx = np.argmax(ious)
            best_iou = ious[best_idx]

    if native:
        best_idx, best_iou = matching_box(boxes, new_box)
        best_iou = np.float64(best_iou)

    if best_iou <= match_iou:
        best_iou = match_iou
        best_idx = -1

    return best_idx, best_iou


@njit(cache=True)
def _cluster(boxes, threshold, use_max, divisor, limit, centers, sums, counts, seen_models):
    """Greedy matching against the current centers of one score-sorted label."""
    size = 0
    for row in boxes:
        best = -1
        best_iou = threshold
        area = (row[6] - row[4]) * (row[7] - row[5])
        for i in range(size):
            other = centers[i]
            # After a merge even the label is rounded to float32.
            if other[0] != row[0]:
                continue
            width = min(other[6], row[6]) - max(other[4], row[4])
            if width <= 0:
                continue
            height = min(other[7], row[7]) - max(other[5], row[5])
            if height <= 0:
                continue
            intersection = width * height
            other_area = (other[6] - other[4]) * (other[7] - other[5])
            iou = intersection / (other_area + area - intersection)
            if iou > best_iou:
                best, best_iou = i, iou

        if best == -1:
            best = size
            size += 1
            counts[best] = 1
            for k in range(row.size):
                centers[best, k] = row[k]
        else:
            counts[best] += 1
            center = centers[best]
            update_cluster(sums[best], center, row, counts[best], use_max, 4, center)
        if seen_models.shape[1]:
            seen_models[best, int(row[3])] = True
    if not seen_models.shape[1]:
        for i in range(size):
            factor = 1 if use_max else min(limit, counts[i])
            centers[i, 1] = centers[i, 1] * factor / divisor
    return size


def _model_totals(seen, weights, absent):
    # Compact in model-index order, exactly as unique(..., return_index=True)
    # or weights[mask] would. Group by length so NumPy uses the same pairwise
    # reduction tree and accumulator dtype, including for float16 weights.
    if absent:
        seen = ~seen
    else:
        weights = weights.astype(np.float64, copy=False)
    # Fewer than eight terms are added serially. Zero padding then leaves
    # the rounding order unchanged, even with repeated detections.
    if len(weights) < 8:
        return np.where(seen, weights, 0).sum(axis=1).astype(np.float64, copy=False)
    lengths = seen.sum(axis=1)
    totals = np.empty(len(seen))
    for length in np.flatnonzero(np.bincount(lengths)):
        take = lengths == length
        mask = seen[take]
        selected = np.broadcast_to(weights, mask.shape)[mask]
        totals[take] = selected.reshape(len(mask), length).sum(axis=1)
    return totals


@njit(cache=True)
def _rescale_models(centers, counts, model_totals, divisor, absent):
    for i in range(len(centers)):
        score = centers[i, 1]
        if absent:
            score = score * counts[i] / (centers[i, 2] + model_totals[i])
        else:
            score = score * counts[i] / centers[i, 2]
            score = score * model_totals[i] / divisor
        centers[i, 1] = score


def weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=None,
        iou_thr=0.55,
        skip_box_thr=0.0,
        conf_type='avg',
        allows_overflow=False
):
    '''
    :param boxes_list: list of boxes predictions from each model, each box is 4 numbers.
    It has 3 dimensions (models_number, model_preds, 4)
    Order of boxes: x1, y1, x2, y2. We expect float normalized coordinates [0; 1]
    :param scores_list: list of scores for each model. We expect scores in range [0; 1]
    :param labels_list: list of labels for each model
    :param weights: list of weights for each model. Default: None, which means weight == 1 for each model
    :param iou_thr: IoU value for boxes to be a match
    :param skip_box_thr: exclude boxes with score lower than this variable
    :param conf_type: how to calculate confidence in weighted boxes.
        'avg': average value,
        'max': maximum value,
        'box_and_model_avg': box and model wise hybrid weighted average,
        'absent_model_aware_avg': weighted average that takes into account the absent model.
    :param allows_overflow: false if we want confidence score not exceed 1.0.
    With conf_type='avg' larger scores are cut to 1.0

    :return: boxes: boxes coordinates (Order of boxes: x1, y1, x2, y2).
    :return: scores: confidence scores
    :return: labels: boxes labels
    '''

    if weights is None:
        weights = np.ones(len(boxes_list))
    if len(weights) != len(boxes_list):
        print('Warning: incorrect number of weights {}. Must be: {}. Set weights equal to 1.'.format(len(weights), len(boxes_list)))
        weights = np.ones(len(boxes_list))
    weights = np.array(weights)
    boxes_list, scores_list, labels_list, weights = drop_zero_weight_models(
        boxes_list, scores_list, labels_list, weights)
    if len(weights) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))

    if conf_type not in ['avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg']:
        print('Unknown conf_type: {}. Must be "avg", "max" or "box_and_model_avg", or "absent_model_aware_avg"'.format(conf_type))
        exit()

    filtered_boxes = prefilter_boxes(boxes_list, scores_list, labels_list, weights, skip_box_thr)
    if len(filtered_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))

    use_max = conf_type == 'max'
    absent = conf_type == 'absent_model_aware_avg'
    track_models = absent or conf_type == 'box_and_model_avg'
    divisor = confidence_divisor(weights, use_max, absent)
    overall_boxes = []
    for label in filtered_boxes:
        boxes = filtered_boxes[label]
        if divisor is not None and can_accumulate(boxes, iou_thr):
            counts = np.empty(len(boxes), dtype=np.intp)
            seen = np.zeros((len(boxes), len(weights) if track_models else 0), dtype=bool)
            centers = np.empty_like(boxes)
            limit = len(boxes) if allows_overflow else len(weights)
            size = _cluster(boxes, float(iou_thr), use_max, divisor, limit,
                            centers, np.empty_like(boxes), counts, seen)
            if track_models:
                totals = _model_totals(seen[:size], weights, absent)
                _rescale_models(centers[:size], counts, totals, divisor, absent)
            overall_boxes.append(centers[:size])
            continue

        new_boxes = []
        weighted_boxes = np.empty((len(boxes), 8), dtype=np.float64)

        # Clusterize boxes
        for row in boxes:
            index, _ = find_matching_box_fast(weighted_boxes[:len(new_boxes)], row, iou_thr)
            if index != -1:
                members = new_boxes[index]
                members.append(row)
                weighted_boxes[index] = get_weighted_box(members, conf_type)
            else:
                weighted_boxes[len(new_boxes)] = row
                new_boxes.append([row])
        weighted_boxes = weighted_boxes[:len(new_boxes)]

        # Rescale confidence based on number of models and boxes
        for i in range(len(new_boxes)):
            clustered_boxes = new_boxes[i]
            if conf_type == 'box_and_model_avg':
                clustered_boxes = np.array(clustered_boxes)
                # weighted average for boxes
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / weighted_boxes[i, 2]
                # identify unique model index by model index column
                _, idx = np.unique(clustered_boxes[:, 3], return_index=True)
                # rescale by unique model weights
                weighted_boxes[i, 1] = weighted_boxes[i, 1] *  clustered_boxes[idx, 2].sum() / weights.sum()
            elif conf_type == 'absent_model_aware_avg':
                clustered_boxes = np.array(clustered_boxes)
                # get unique model index in the cluster
                models = np.unique(clustered_boxes[:, 3]).astype(int)
                # create a mask to get unused model weights
                mask = np.ones(len(weights), dtype=bool)
                mask[models] = False
                # absent model aware weighted average
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / (weighted_boxes[i, 2] + weights[mask].sum())
            elif conf_type == 'max':
                weighted_boxes[i, 1] = weighted_boxes[i, 1] / weights.max()
            elif not allows_overflow:
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * min(len(weights), len(clustered_boxes)) / weights.sum()
            else:
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / weights.sum()
        overall_boxes.append(weighted_boxes)
    overall_boxes = np.concatenate(overall_boxes, axis=0)
    overall_boxes = _sort_and_cap_scores(overall_boxes, conf_type, allows_overflow)
    boxes = overall_boxes[:, 4:]
    scores = overall_boxes[:, 1]
    labels = overall_boxes[:, 0]
    return boxes, scores, labels
