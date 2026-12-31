import unittest
import warnings
import numpy as np
from ensemble_boxes import *


class TestWBF(unittest.TestCase):
    def test_box_and_model_avg(self):
        boxes_list = [
            [
                [0.10, 0.10, 0.50, 0.50], # cluster 2
                [0.11, 0.11, 0.51, 0.51], # cluster 2
                [0.60, 0.60, 0.80, 0.80], # cluster 1

            ],
            [
                [0.59, 0.59, 0.79, 0.79], # cluster 1
                [0.61, 0.61, 0.81, 0.81], # cluster 1
                [0.80, 0.80, 0.90, 0.90], # cluster 3
            ],
        ]

        scores_list = [[0.9, 0.8, 0.7], [0.85, 0.75, 0.65]]
        labels_list = [[1, 1, 1], [1, 1, 0]]
        weights = [2, 1]
        iou_thr = 0.5
        skip_box_thr = 0.0001

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type='box_and_model_avg'
        )

        print("box_and_model_avg")
        print(boxes)
        print(scores)

        ## test for bbox

        # cluster 1
        np.testing.assert_allclose(boxes[0][0],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][1],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][2],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][3],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))

        # cluster 2
        np.testing.assert_allclose(boxes[1][0], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][1], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][2], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][3], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))

        # cluster 3
        np.testing.assert_allclose(boxes[2][0], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][1], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][2], (0.9 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][3], (0.9 * 0.65 * 1) / (0.65 * 1))

        ## test for scores

        # cluster 11c`
        box_avg = (0.7 * 2 + 0.85 * 1 + 0.75 * 1) / (2 + 1 + 1)
        model_avg = (2 + 1) / (2 + 1)
        np.testing.assert_allclose(scores[0],  box_avg * model_avg)

        # cluster 2
        box_avg = (0.9 * 2 + 0.8 * 2) / (2 + 2)
        model_avg = 2 / (2 + 1)
        np.testing.assert_allclose(scores[1],  box_avg * model_avg)

        # cluster 3
        box_avg = 0.65 * 1 / 1
        model_avg = 1 / (2 + 1)
        np.testing.assert_allclose(scores[2],  box_avg * model_avg)

        ## test for labels
        np.testing.assert_array_equal(labels, [1, 1, 0])

    def test_absent_model_aware_avg(self):
        boxes_list = [
            [
                [0.10, 0.10, 0.50, 0.50], # cluster 2
                [0.11, 0.11, 0.51, 0.51], # cluster 2
                [0.60, 0.60, 0.80, 0.80], # cluster 1

            ],
            [
                [0.59, 0.59, 0.79, 0.79], # cluster 1
                [0.61, 0.61, 0.81, 0.81], # cluster 1
                [0.80, 0.80, 0.90, 0.90], # cluster 3
            ],
        ]

        scores_list = [[0.9, 0.8, 0.7], [0.85, 0.75, 0.65]]
        labels_list = [[1, 1, 1], [1, 1, 0]]
        weights = [2, 1]
        iou_thr = 0.5
        skip_box_thr = 0.0001

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type='absent_model_aware_avg'
        )
        print("absent_model_aware_avg")
        print(boxes)
        print(scores)

        ## test for bbox

        # cluster 1
        np.testing.assert_allclose(boxes[0][0],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][1],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][2],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[0][3],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))

        # cluster 2
        np.testing.assert_allclose(boxes[1][0], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][1], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][2], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[1][3], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))

        # cluster 3
        np.testing.assert_allclose(boxes[2][0], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][1], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][2], (0.9 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][3], (0.9 * 0.65 * 1) / (0.65 * 1))

        ## test for scores

        # cluster 1
        absent_weights = 0
        avg = (0.7 * 2 + 0.85 * 1 + 0.75 * 1) / (2 + 1 + 1 + absent_weights)
        np.testing.assert_allclose(scores[0],  avg)

        # cluster 2
        absent_weights = 1
        avg = (0.9 * 2 + 0.8 * 2) / (2 + 2 + absent_weights)
        np.testing.assert_allclose(scores[1],  avg)

        # cluster 3
        absent_weights = 2
        avg = 0.65 * 1 / (1 + absent_weights)
        np.testing.assert_allclose(scores[2], avg)

        ## test for labels
        np.testing.assert_array_equal(labels, [1, 1, 0])


    def test_avg(self):
        boxes_list = [
            [
                [0.10, 0.10, 0.50, 0.50], # cluster 2
                [0.11, 0.11, 0.51, 0.51], # cluster 2
                [0.60, 0.60, 0.80, 0.80], # cluster 1

            ],
            [
                [0.59, 0.59, 0.79, 0.79], # cluster 1
                [0.61, 0.61, 0.81, 0.81], # cluster 1
                [0.80, 0.80, 0.90, 0.90], # cluster 3
            ],
        ]

        scores_list = [[0.9, 0.8, 0.7], [0.85, 0.75, 0.65]]
        labels_list = [[1, 1, 1], [1, 1, 0]]
        weights = [2, 1]
        iou_thr = 0.5
        skip_box_thr = 0.0001

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type='avg',
            allows_overflow=True
        )

        print("avg")
        print(boxes)
        print(scores)

        ## test for bbox

        # cluster 2
        np.testing.assert_allclose(boxes[0][0], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[0][1], (0.1 * 0.9 * 2 + 0.11 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[0][2], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))
        np.testing.assert_allclose(boxes[0][3], (0.5 * 0.9 * 2 + 0.51 * 0.8 * 2) / (0.9 * 2 + 0.8 * 2))

        # cluster 1
        np.testing.assert_allclose(boxes[1][0],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[1][1],
                                   (0.60 * 0.7 * 2 + 0.59 * 0.85 * 1 + 0.61 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[1][2],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))
        np.testing.assert_allclose(boxes[1][3],
                                   (0.80 * 0.7 * 2 + 0.79 * 0.85 * 1 + 0.81 * 0.75 * 1) / (0.7 * 2 + 0.85 * 1 + 0.75 * 1))

        # cluster 3
        np.testing.assert_allclose(boxes[2][0], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][1], (0.8 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][2], (0.9 * 0.65 * 1) / (0.65 * 1))
        np.testing.assert_allclose(boxes[2][3], (0.9 * 0.65 * 1) / (0.65 * 1))

        ## test for scores

        # cluster 2
        avg = (0.9 * 2 + 0.8 * 2) / (2 + 1)
        np.testing.assert_allclose(scores[0], avg)

        # cluster 1
        avg = (0.7 * 2 + 0.85 * 1 + 0.75 * 1) / (2 + 1)
        np.testing.assert_allclose(scores[1], avg)

        # cluster 3
        avg = 0.65 * 1 / (2 + 1)
        np.testing.assert_allclose(scores[2], avg)

        ## test for labels
        np.testing.assert_array_equal(labels, [1, 1, 0])

    def test_avg_confidence_with_duplicate_boxes_from_the_heavier_model(self):
        for method, box in [
            (weighted_boxes_fusion, [0.1, 0.1, 0.3, 0.3]),
            (weighted_boxes_fusion_experimental, [0.1, 0.1, 0.3, 0.3]),
            (weighted_boxes_fusion_1d, [0.1, 0.3]),
            (weighted_boxes_fusion_3d, [0.1, 0.1, 0.1, 0.3, 0.3, 0.3]),
            (weighted_boxes_fusion_rotated, [0.3, 0.3, 0.2, 0.1, 0]),
            (weighted_boxes_fusion_quadrangle, [0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3]),
        ]:
            with self.subTest(method=method.__name__):
                boxes = [[box] * 6, [box] * 3]
                scores = [[0.99, 0.99, 0.9, 0.9, 0.6, 0.6], [0.99, 0.9, 0.6]]
                labels = [[0, 0, 1, 1, 2, 2], [0, 1, 2]]
                _, confidence, sorted_labels = method(boxes, scores, labels, weights=[3, 1])
                np.testing.assert_allclose(confidence, [1.0, 1.0, 0.7])
                np.testing.assert_array_equal(sorted_labels, [0, 1, 2])

                _, uncapped, _ = method(boxes, scores, labels, weights=[3, 1], allows_overflow=True)
                np.testing.assert_allclose(uncapped, [1.7325, 1.575, 1.05])

    def test_simple_case_for_all_methods(self):
        boxes_list = []
        scores_list = []
        labels_list = []
        weigths = []
        fixed_score = 0.8
        fixed_box = [0., 0., 0.1, 0.1]
        n_models = 5
        # All models have the same result with one box
        for _ in range(n_models):
            boxes_list.append([fixed_box])
            scores_list.append([fixed_score])
            labels_list.append([0])
            weigths.append(1 / n_models)

        for conf_type in ['avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg']:
            for allows_overflow in [True, False]:
                boxes, scores, labels = weighted_boxes_fusion(
                    boxes_list,
                    scores_list,
                    labels_list,
                    weights=weigths,
                    iou_thr=0.4,
                    skip_box_thr=0.,
                    conf_type=conf_type,
                    allows_overflow=allows_overflow
                )
                np.testing.assert_allclose(scores, [fixed_score])
                np.testing.assert_array_equal(labels, [0])
                np.testing.assert_allclose(boxes[0], fixed_box)

    def test_max_conf_type(self):
        boxes_list = [[
            [0.1, 0.1, 0.2, 0.2],
        ], [
            [0.1, 0.1, 0.2, 0.2],
        ]]
        scores_list = [[0.9], [0.8]]
        labels_list = [[0], [0]]
        weights = [1, 2]

        iou_thr = 0.5
        skip_box_thr = 0.0001

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type='max'
        )
        # 0.9 * 1 < 0.8 * 2, so the result is 0.8
        np.testing.assert_allclose(scores, [0.8])

    def test_max_conf_type_experimental(self):
        # one cluster with a box from each model, and one box that only the first model found
        boxes_list = [[[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]], [[0.1, 0.1, 0.5, 0.5]]]
        scores_list = [[0.9, 0.7], [0.8]]
        labels_list = [[0, 0], [0]]

        for weights in (None, [2, 1]):
            expected_boxes, expected_scores, expected_labels = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='max'
            )
            boxes, scores, labels = weighted_boxes_fusion_experimental(
                boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='max'
            )
            np.testing.assert_allclose(scores, expected_scores, rtol=1e-6)
            np.testing.assert_allclose(boxes, expected_boxes, atol=1e-6)
            np.testing.assert_array_equal(labels, expected_labels)

    def test_empty_boxes_nms(self):
        boxes_list = [
            [
            ],
            [
                [0.04, 0.56, 0.84, 0.92]
            ],
        ]
        scores_list = [
            [],
            [0.5]
        ]
        labels_list = [
            [],
            [1]
        ]
        weights = [2, 1]

        boxes, scores, labels = nms_method(
            boxes_list,
            scores_list,
            labels_list,
            method=3,
            weights=weights,
            iou_thr=0.5,
            sigma=0.5,
            thresh=0.001
        )

    def test_no_boxes_nms(self):
        # no model found anything on the image
        for method in [1, 2, 3]:
            boxes, scores, labels = nms_method(
                [[], []],
                [[], []],
                [[], []],
                method=method,
                weights=[2, 1],
            )
            self.assertEqual(boxes.shape, (0, 4))
            self.assertEqual(len(scores), 0)
            self.assertEqual(len(labels), 0)

        boxes, scores, labels = nms([[], []], [[], []], [[], []])
        self.assertEqual(boxes.shape, (0, 4))
        boxes, scores, labels = soft_nms([[], []], [[], []], [[], []])
        self.assertEqual(boxes.shape, (0, 4))

    def test_only_zero_area_boxes_nms(self):
        # the only box is a vertical line, it is removed before NMS
        boxes, scores, labels = nms([[[0.2, 0.2, 0.2, 0.5]]], [[0.9]], [[1]])
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(len(scores), 0)
        self.assertEqual(len(labels), 0)
        
    def test_nms_float16_predictions(self):
        boxes = np.array([[0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]], dtype=np.float16)
        scores = np.array([0.5, 0.75], dtype=np.float16)
        for box_type, score_type in [(np.float16, np.float32), (np.float32, np.float16), (np.float16, np.float16)]:
            with self.subTest(box_type=box_type, score_type=score_type):
                kept, confidence, labels = nms([boxes.astype(box_type)], [scores.astype(score_type)], [[1, 1]])
                np.testing.assert_array_equal(kept, boxes[1:])
                np.testing.assert_array_equal(confidence, [0.75])
                np.testing.assert_array_equal(labels, [1])

    def test_small_float16_boxes_keep_nonzero_area(self):
        # The sides fit in float16, but their product rounds to zero.
        box = np.array([[0, 0, 0.0001, 0.0001]], dtype=np.float16)
        for suppress in (nms, soft_nms):
            kept, confidence, labels = suppress([box], [[0.75]], [[1]])
            np.testing.assert_array_equal(kept, box)
            np.testing.assert_array_equal(confidence, [0.75])
            np.testing.assert_array_equal(labels, [1])

    def test_nms_weights_do_not_change_input_scores(self):
        boxes_list = [[[0.1, 0.1, 0.4, 0.4]], [[0.5, 0.5, 0.8, 0.8]]]
        scores_list = [[0.9], [0.8]]
        labels_list = [[1], [1]]
        weights = [1, 3]

        _, first_scores, _ = nms(boxes_list, scores_list, labels_list, weights=weights)
        _, second_scores, _ = nms(boxes_list, scores_list, labels_list, weights=weights)

        self.assertEqual(scores_list, [[0.9], [0.8]])
        np.testing.assert_allclose(first_scores, [0.6, 0.225])
        np.testing.assert_allclose(second_scores, first_scores)
        
    def test_nms_zero_weight_models_match_omitted_models(self):
        boxes = [
            [[0.6, 0.6, 0.8, 0.8]],
            [[0.1, 0.1, 0.5, 0.5]],
            [[0.12, 0.12, 0.52, 0.52]],
            [[0.7, 0.7, 0.9, 0.9]],
        ]
        scores = [[0.99], [0.8], [0.7], [0.98]]
        labels = [[2], [1], [1], [3]]
        for method in (1, 2, 3):
            with self.subTest(method=method):
                # With a permissive soft-NMS threshold, keeping a prediction
                # at zero confidence is not the same as omitting it.
                expected = nms_method(boxes[1:3], scores[1:3], labels[1:3],
                                      weights=[2, 1], method=method, thresh=-1)
                actual = nms_method(boxes, scores, labels,
                                    weights=[0, 2, 1, 0], method=method, thresh=-1)
                for result, reference in zip(actual, expected):
                    np.testing.assert_array_equal(result, reference)

    def test_nms_all_zero_weights_return_empty(self):
        boxes = [[[0.1, 0.1, 0.5, 0.5]], [[0.6, 0.6, 0.8, 0.8]]]
        scores = [[0.8], [0.7]]
        labels = [[1], [2]]
        for method in (1, 2, 3):
            with self.subTest(method=method), np.errstate(divide='raise', invalid='raise'):
                result = nms_method(boxes, scores, labels, weights=[0, 0], method=method)
                self.assertEqual(tuple(array.shape for array in result), ((0, 4), (0,), (0,)))

    def test_soft_nms_integer_scores_keep_fractional_decay(self):
        # Both predictions are initially certain. IoU = 3/4, so the second
        # confidence stays above the threshold for both decay methods.
        boxes = [[[0, 0, 1, 1], [0, 0, 0.75, 1]]]
        for method, expected in [(1, 0.25), (2, np.exp(-0.75 ** 2 / 0.5))]:
            with self.subTest(method=method):
                kept, scores, labels = soft_nms(boxes, [[1, 1]], [[2, 2]], method=method, thresh=0.1)
                np.testing.assert_allclose(scores, [1, expected])
                np.testing.assert_allclose(kept, boxes[0])
                np.testing.assert_array_equal(labels, [2, 2])

    def test_soft_nms_returns_decayed_scores(self):
        # IoU of the two boxes is 0.084 / 0.096 = 0.875
        boxes_list = [[[0.1, 0.1, 0.4, 0.4], [0.12, 0.1, 0.42, 0.4]]]
        scores_list = [[0.9, 0.8]]
        labels_list = [[1, 1]]
        iou = 0.875

        # linear: the lower box is multiplied by (1 - IoU) because IoU > iou_thr
        boxes, scores, labels = soft_nms(boxes_list, scores_list, labels_list, method=1, iou_thr=0.5)
        np.testing.assert_allclose(scores, [0.9, 0.8 * (1 - iou)])
        np.testing.assert_allclose(boxes, boxes_list[0])

        # gaussian: the lower box is multiplied by exp(-IoU^2 / sigma)
        boxes, scores, labels = soft_nms(boxes_list, scores_list, labels_list, method=2, sigma=0.5)
        np.testing.assert_allclose(scores, [0.9, 0.8 * np.exp(-iou * iou / 0.5)])
        np.testing.assert_allclose(boxes, boxes_list[0])

        # boxes that do not overlap keep their scores
        boxes, scores, labels = soft_nms(
            [[[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.8, 0.8]]], [[0.9, 0.8]], [[1, 1]], method=2, sigma=0.5
        )
        np.testing.assert_allclose(scores, [0.9, 0.8])

    def test_zero_weight_model_is_skipped(self):
        # the second model has weight 0 and two overlapping boxes that form their own cluster
        boxes_list = [[[0.1, 0.1, 0.5, 0.5]], [[0.6, 0.6, 0.9, 0.9], [0.61, 0.6, 0.9, 0.9]]]
        scores_list = [[0.9], [0.8, 0.7]]
        labels_list = [[0], [0, 0]]

        for method in (weighted_boxes_fusion, non_maximum_weighted):
            boxes, scores, labels = method(
                boxes_list, scores_list, labels_list, weights=[1, 0], iou_thr=0.5, skip_box_thr=0.01
            )
            self.assertFalse(np.isnan(boxes).any(), method.__name__)
            np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.5, 0.5]], err_msg=method.__name__)

        boxes, scores, labels = weighted_boxes_fusion_3d(
            [[[0.1, 0.1, 0.1, 0.5, 0.5, 0.5]], [[0.6, 0.6, 0.6, 0.9, 0.9, 0.9], [0.61, 0.6, 0.6, 0.9, 0.9, 0.9]]],
            scores_list, labels_list, weights=[1, 0], iou_thr=0.5, skip_box_thr=0.01
        )
        np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.1, 0.5, 0.5, 0.5]])

        boxes, scores, labels = weighted_boxes_fusion_1d(
            [[[0.1, 0.5]], [[0.6, 0.9], [0.61, 0.9]]],
            scores_list, labels_list, weights=[1, 0], iou_thr=0.5, skip_box_thr=0.01
        )
        np.testing.assert_allclose(boxes, [[0.1, 0.5]])

        boxes, scores, labels = weighted_boxes_fusion_experimental(
            boxes_list, scores_list, labels_list, weights=[1, 0], iou_thr=0.5
        )
        self.assertFalse(np.isnan(boxes).any())
        np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.5, 0.5]], atol=1e-6)

    def test_3d_max_confidence_matches_2d(self):
        # one cluster with a box from each model, and one box that only the first model found
        boxes_list = [[[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]], [[0.1, 0.1, 0.5, 0.5]]]
        boxes_list_3d = [[[x1, y1, 0.1, x2, y2, 0.5] for x1, y1, x2, y2 in boxes] for boxes in boxes_list]
        scores_list = [[0.9, 0.7], [0.8]]
        labels_list = [[0, 0], [0]]

        for weights in (None, [2, 1]):
            _, expected, _ = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='max'
            )
            _, scores, _ = weighted_boxes_fusion_3d(
                boxes_list_3d, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='max'
            )
            np.testing.assert_allclose(expected, [0.9, 0.7], rtol=1e-6)
            np.testing.assert_allclose(scores, expected, rtol=1e-6, err_msg=str(weights))

    def test_3d_avg_confidence_does_not_depend_on_weights_scale(self):
        # one cluster with a box from each model, and one box that only the first model found
        boxes_list = [[[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]], [[0.1, 0.1, 0.5, 0.5]]]
        boxes_list_3d = [[[x1, y1, 0.1, x2, y2, 0.5] for x1, y1, x2, y2 in boxes] for boxes in boxes_list]
        scores_list = [[0.9, 0.7], [0.8]]
        labels_list = [[0, 0], [0]]

        for weights in ([1, 1], [0.5, 0.5], [0.1, 0.1], [3, 3]):
            with self.subTest(weights=weights):
                _, expected, _ = weighted_boxes_fusion(
                    boxes_list, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='avg'
                )
                _, scores, _ = weighted_boxes_fusion_3d(
                    boxes_list_3d, scores_list, labels_list, weights=weights, iou_thr=0.5, conf_type='avg'
                )
                np.testing.assert_allclose(expected, [0.85, 0.35], rtol=1e-6)
                np.testing.assert_allclose(scores, expected, rtol=1e-6)

    def test_3d_avg_confidence_is_not_inflated_by_extra_boxes(self):
        # the first model found the same object twice, so the cluster has more boxes than there are models
        box = [0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
        _, scores, _ = weighted_boxes_fusion_3d(
            [[box, box], [box]], [[0.9, 0.9], [0.9]], [[0, 0], [0]], weights=[3, 3], iou_thr=0.5, conf_type='avg'
        )
        np.testing.assert_allclose(scores, [0.9], rtol=1e-6)

    def test_zero_weight_model_equals_dropping_it(self):
        # model 0 has two overlapping boxes, so its cluster is bigger than the number of non-zero models
        boxes_a = [[0.1, 0.1, 0.5, 0.5], [0.11, 0.1, 0.5, 0.5]]
        boxes_b = [[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]]
        for conf_type in ('avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg'):
            with_zero = weighted_boxes_fusion(
                [boxes_a, boxes_b], [[0.9, 0.6], [0.8, 0.7]], [[0, 0], [0, 0]],
                weights=[1, 0], iou_thr=0.5, conf_type=conf_type
            )
            dropped = weighted_boxes_fusion(
                [boxes_a], [[0.9, 0.6]], [[0, 0]], weights=[1], iou_thr=0.5, conf_type=conf_type
            )
            for got, expected in zip(with_zero, dropped):
                np.testing.assert_allclose(got, expected, err_msg=conf_type)
            self.assertLessEqual(with_zero[1].max(), 1.0, conf_type)

    def test_all_zero_weights_return_empty(self):
        boxes_list = [[[0.1, 0.1, 0.5, 0.5]], [[0.1, 0.1, 0.5, 0.5]]]
        scores_list = [[0.9], [0.8]]
        labels_list = [[0], [0]]
        for method in (weighted_boxes_fusion, non_maximum_weighted, weighted_boxes_fusion_experimental):
            boxes, scores, labels = method(boxes_list, scores_list, labels_list, weights=[0, 0])
            self.assertEqual(boxes.shape, (0, 4), method.__name__)
            self.assertEqual(len(scores), 0, method.__name__)

    def test_zero_scores_keep_box_coordinates(self):
        # two overlapping boxes and one far away, all with a score of zero
        a, b, c = [0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.5, 0.54], [0.6, 0.6, 0.9, 0.9]
        iou = 0.4 / 0.44
        average = [0.1, 0.1, 0.5, 0.52]
        iou_average = [0.1, 0.1, 0.5, (0.5 + 0.54 * iou) / (1 + iou)]
        iou_average_reversed = [0.1, 0.1, 0.5, (0.54 + 0.5 * iou) / (1 + iou)]
        for method, fused in (
            (weighted_boxes_fusion, [average]),
            (weighted_boxes_fusion_experimental, [average]),
            # weighted by the overlap with the first box, and equal scores have no fixed order
            (non_maximum_weighted, [iou_average, iou_average_reversed]),
        ):
            with self.subTest(method=method.__name__):
                boxes, scores, labels = method([[a, c], [b]], [[0., 0.], [0.]], [[0, 0], [0]], iou_thr=0.5)
                self.assertEqual(len(boxes), 2)
                boxes = boxes[boxes[:, 0].argsort()]
                self.assertTrue(any(np.allclose(boxes[0], f, atol=1e-6) for f in fused), boxes[0])
                np.testing.assert_allclose(boxes[1], c, atol=1e-6)
                np.testing.assert_array_equal(scores, [0, 0])

    def test_zero_scores_keep_box_coordinates_1d_3d(self):
        boxes, scores, _ = weighted_boxes_fusion_1d([[[0.1, 0.5]], [[0.1, 0.54]]], [[0.], [0.]], [[0], [0]], iou_thr=0.5)
        np.testing.assert_allclose(boxes, [[0.1, 0.52]], atol=1e-6)
        np.testing.assert_array_equal(scores, [0])

        boxes, scores, _ = weighted_boxes_fusion_3d(
            [[[0.1, 0.1, 0.1, 0.5, 0.5, 0.5]], [[0.1, 0.1, 0.1, 0.5, 0.5, 0.54]]], [[0.], [0.]], [[0], [0]], iou_thr=0.5
        )
        np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.1, 0.5, 0.5, 0.52]], atol=1e-6)
        np.testing.assert_array_equal(scores, [0])

    def test_experimental_class_with_all_boxes_filtered_out(self):
        boxes_list = [[[0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]]]
        for scores, thr in (([0.9, 0.1], 0.3), ([0.9, 0.8], 0.85)):
            boxes, _, labels = weighted_boxes_fusion_experimental(
                boxes_list, [scores], [[0, 1]], skip_box_thr=thr
            )
            np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.5, 0.5]], atol=1e-6)
            np.testing.assert_array_equal(labels, [0])

        boxes, scores, labels = weighted_boxes_fusion_experimental(
            boxes_list, [[0.1, 0.1]], [[0, 1]], skip_box_thr=0.3
        )
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(len(scores), 0)
        self.assertEqual(len(labels), 0)

    def test_experimental_model_without_boxes(self):
        boxes, scores, labels = weighted_boxes_fusion_experimental(
            [[[0.1, 0.1, 0.5, 0.5]], []], [[0.9], []], [[0], []]
        )
        np.testing.assert_allclose(boxes, [[0.1, 0.1, 0.5, 0.5]], atol=1e-6)
        np.testing.assert_allclose(scores, [0.45], rtol=1e-6)
        np.testing.assert_array_equal(labels, [0])

        boxes, _, _ = weighted_boxes_fusion_experimental([[], []], [[], []], [[], []])
        self.assertEqual(boxes.shape, (0, 4))

    def test_experimental_iou_thr_one_keeps_every_box(self):
        # IoU can't be greater than 1, so nothing is merged, not even equal boxes
        a, b = [0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]
        for conf_type in ('avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg'):
            with self.subTest(conf_type=conf_type):
                args = [[a, b], [a]], [[0.9, 0.8], [0.7]], [[0, 1], [0]]
                expected = weighted_boxes_fusion(*args, iou_thr=1.0, conf_type=conf_type)
                result = weighted_boxes_fusion_experimental(*args, iou_thr=1.0, conf_type=conf_type)
                self.assertEqual(len(result[0]), 3)
                for r, e in zip(result, expected):
                    np.testing.assert_allclose(r, e, atol=1e-6)

    def test_experimental_skip_checks_keeps_zero_area_boxes(self):
        a, line, point = [0.1, 0.1, 0.5, 0.5], [0.3, 0.3, 0.3, 0.5], [0.7, 0.7, 0.7, 0.7]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            boxes, scores, labels = weighted_boxes_fusion_experimental(
                [[a, line, point]], [[0.9, 0.8, 0.7]], [[0, 0, 1]], skip_checks=True
            )
        np.testing.assert_allclose(boxes, [a, line, point], atol=1e-6)
        np.testing.assert_allclose(scores, [0.9, 0.8, 0.7], rtol=1e-6)
        np.testing.assert_array_equal(labels, [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
