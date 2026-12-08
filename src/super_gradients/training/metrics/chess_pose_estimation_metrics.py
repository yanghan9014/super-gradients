import itertools
from typing import Dict, Union, List, Optional, Iterable, Any, Tuple

import numpy as np
import torch
from torch import Tensor
from torchmetrics import Metric

from super_gradients.common.abstractions.abstract_logger import get_logger
from super_gradients.common.environment.ddp_utils import is_distributed, get_world_size, get_local_rank
from super_gradients.common.object_names import Metrics
from super_gradients.common.registry.registry import register_metric
from super_gradients.module_interfaces import AbstractPoseEstimationPostPredictionCallback
from super_gradients.module_interfaces.pose_estimation_post_prediction_callback import ChessPoseEstimationPredictions
from super_gradients.training.metrics.board_homography_metrics import compute_board_homography_matching
from super_gradients.training.metrics.chess_piece_metrics import (
    PIECE_NAMES,
    annotated_board_homography,
    app_board_homography,
    board_rotated_180,
    board_rotation_turns,
    rotate_readings,
    square_piece_average_precision,
    rotate_readings_180,
    annotated_squares,
    app_square_readings,
    match_squares,
    piece_average_precision,
    square_readings,
    tune_piece_threshold,
)
from super_gradients.training.metrics.pose_estimation_utils import compute_img_keypoint_matching, compute_visible_bbox_xywh
from super_gradients.training.samples import PoseEstimationSample
from super_gradients.training.utils import convert_to_tensor
from super_gradients.training.utils.detection_utils import compute_detection_metrics_per_cls

logger = get_logger(__name__)

__all__ = ["ChessPoseEstimationMetrics"]


@register_metric(Metrics.CHESS_POSE_ESTIMATION_METRICS)
class ChessPoseEstimationMetrics(Metric):
    """
    Implementation of COCO Keypoint evaluation metric.
    When instantiated with default parameters, it will default to COCO params.
    By default, only AR and AP metrics are computed:

    >>> from super_gradients.training.metrics import ChessPoseEstimationMetrics
    >>> metric = ChessPoseEstimationMetrics(...)
    >>> metric.update(...)
    >>> metrics = metric.compute() # {"AP": 0.123, "AR": 0.456 }

    If you wish to get AR/AR at specific thresholds, you can specify them using `iou_thresholds_to_report` argument:

    >>> from super_gradients.training.metrics import ChessPoseEstimationMetrics
    >>> metric = ChessPoseEstimationMetrics(iou_thresholds_to_report=[0.5, 0.75], ...)
    >>> metric.update(...)
    >>> metrics = metric.compute() # {"AP": 0.123, "AP_0.5": 0.222, "AP_0.75: 0.111, "AR": 0.456, "AR_0.5":0.212, "AR_0.75": 0.443 }

    """

    def __init__(
        self,
        post_prediction_callback: AbstractPoseEstimationPostPredictionCallback,
        num_joints: int,
        max_objects_per_image: int = 20,
        oks_sigmas: Optional[Iterable] = None,
        iou_thresholds: Optional[Iterable] = None,
        recall_thresholds: Optional[Iterable] = None,
        iou_thresholds_to_report: Optional[Iterable] = None,
        board_class_id: Optional[int] = None,
        board_max_square_error: float = 0.25,
        board_keypoint_confidence_threshold: float = 0.7,
        piece_metrics: bool = False,
        piece_confidence_threshold: float = 0.05,
        piece_board_keypoint_threshold: float = 0.2,
        piece_image_size: Tuple[int, int] = (640, 480),
        piece_score_mode: str = "objectness",
        board_ranking_beta: float = 1.0,
    ):
        """
        Compute the AP & AR metrics for pose estimation. By default, this class returns only AP and AR values.
        If you need to get additional metrics (AP at specific threshold), pass these thresholds via `iou_thresholds_to_report` argument.

        :param post_prediction_callback:  A callback to decode model predictions to poses. This should be callable that takes input (model predictions)
                                          and returns a tuple of (poses, scores)

        :param num_joints:                Number of joints per pose

        :param max_objects_per_image:     Maximum number of predicted poses to include in evaluation (Top-K poses will be used).

        :param oks_sigmas:                OKS sigma factor for custom keypoint detection dataset.
                                          If None, then metric will use default OKS from COCO and expect num_joints to be equal 17

        :param recall_thresholds:         List of recall thresholds to compute AP.
                                          If None, then will use default 101 recall thresholds from COCO in range [0..1]

        :param iou_thresholds:            List of IoU thresholds to use. If None, then COCO version of IoU will be used (0.5 ... 0.95)

        :param: iou_thresholds_to_report: List of IoU thresholds to return in metric. By default, only AP/AR metrics are returned, but one
                                          may also request to return AP_0.5,AP_0.75,AR_0.5,AR_0.75 setting `iou_thresholds_to_report=[0.5, 0.75]`

        :param board_class_id:            Enables Board_AP/Board_AR using homography displacement in square units,
                                          and Board_Relaxed_AP/Board_Relaxed_AR allowing a whole-board 180-degree flip.
                                          Overall AP/AR keep the original OKS calculation for every class, including boards.
        :param board_max_square_error:    Maximum absolute displacement on EACH rectified axis at EVERY board reference
                                          point. 0.25 means a quarter square; it is not a Euclidean distance or an average.
                                          Board metrics use this one cutoff, independent of iou_thresholds/oks_sigmas.
        :param board_keypoint_confidence_threshold: Minimum predicted keypoint confidence used to fit the board homography.
                                          Defaults to 0.7, matching ChessVision inference. Missing annotation reference
                                          points are reconstructed from the annotation homography. Invalid homographies
                                          never match; unevaluable annotations remain in the board recall denominator.
        :param piece_metrics:             Enables Piece_mAP, 12 Piece_AP/<class> values, Piece_Color_Accuracy, and
                                          Piece_EndToEnd_Incorrect_Squares / Piece_EndToEnd_Threshold, and their
                                          Piece_EndToEnd_Relaxed_* versions, which accept a predicted board turned 180
                                          degrees as Board_Relaxed_AP does. AP/color use
                                          annotated board geometry, no confidence cutoff, and one winner per square.
                                          AP requires exact class + square and averages represented classes equally
                                          (-1 for classes with no targets). Color accuracy is pooled over occupied GT
                                          squares with a reading, ignoring type (-1 when none). End-to-end uses the
                                          predicted board, tuning only the piece threshold on validation square errors.
                                          Confusion/FP/FN retain the fixed app cutoff and predicted geometry.
                                          All use raw outputs, no NMS; overall and Board_* AP/AR are unchanged.
        :param piece_confidence_threshold: Fixed board cutoff for end-to-end; fixed board AND piece cutoff for
                                          confusion/FP/FN diagnostics. Not applied to recognition AP/color.
        :param piece_board_keypoint_threshold: The app's AppConfig.boardKeypointConfidenceThreshold.
        :param piece_image_size:          Model input (width, height); the app's homography works on keypoints
                                          normalized by it.
        :param piece_score_mode:          Piece winner/AP/threshold score: objectness, objectness_type, or
                                          objectness_type_color. Identity probabilities remain separate outputs.

        """
        super().__init__(dist_sync_on_step=False)
        self.num_joints = num_joints
        self.max_objects_per_image = max_objects_per_image
        self.stats_names = ["AP", "AR"]
        self.board_class_id = board_class_id
        from super_gradients.training.metrics.chess_piece_metrics import validate_board_ranking_beta

        self.board_ranking_beta = validate_board_ranking_beta(board_ranking_beta)
        if getattr(post_prediction_callback, "board_ranking_beta", 1.0) != self.board_ranking_beta:
            raise ValueError("Board and piece metric ranking policies must agree")
        if not np.isfinite(board_max_square_error) or board_max_square_error <= 0:
            raise ValueError("board_max_square_error must be a finite positive number of squares")
        if not np.isfinite(board_keypoint_confidence_threshold) or not 0 <= board_keypoint_confidence_threshold <= 1:
            raise ValueError("board_keypoint_confidence_threshold must be between 0 and 1")
        if board_class_id is not None and num_joints != 9:
            raise ValueError("Board homography metrics require the nine chess board reference points")
        self.board_max_square_error = board_max_square_error
        self.board_keypoint_confidence_threshold = board_keypoint_confidence_threshold

        if recall_thresholds is None:
            recall_thresholds = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True, dtype=np.float32)
        self.recall_thresholds = torch.tensor(recall_thresholds, dtype=torch.float32)

        if iou_thresholds is None:
            iou_thresholds = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True, dtype=np.float32)
        self.iou_thresholds = torch.tensor(iou_thresholds, dtype=torch.float32)

        if iou_thresholds_to_report is not None:
            self.iou_thresholds_to_report = np.array([float(t) for t in iou_thresholds_to_report], dtype=np.float32)

            if not np.isin(self.iou_thresholds_to_report, self.iou_thresholds).all():
                missing = ~np.isin(self.iou_thresholds_to_report, self.iou_thresholds)
                raise RuntimeError(
                    f"One or many IoU thresholds to report are not present in IoU thresholds. Missing thresholds: {self.iou_thresholds_to_report[missing]}"
                )

            self.stats_names += [f"AP_{t:.2f}" for t in self.iou_thresholds_to_report]
            self.stats_names += [f"AR_{t:.2f}" for t in self.iou_thresholds_to_report]
        else:
            self.iou_thresholds_to_report = None

        if board_class_id is not None:
            self.stats_names += ["Board_AP", "Board_AR", "Board_Relaxed_AP", "Board_Relaxed_AR", "Board_Four_Rotation_AP", "Board_Four_Rotation_AR"]
        self.piece_metrics = piece_metrics
        self.piece_confidence_threshold = piece_confidence_threshold
        self.piece_board_keypoint_threshold = piece_board_keypoint_threshold
        self.piece_image_size = tuple(piece_image_size)
        if piece_score_mode not in ("objectness", "objectness_type", "objectness_type_color"):
            raise ValueError(f"Unknown piece scoring mode: {piece_score_mode}")
        self.piece_score_mode = piece_score_mode
        if piece_metrics:
            if num_joints != 9:
                raise ValueError("Piece metrics require the nine chess board reference points")
            self.stats_names += ["Piece_mAP", "Piece_Color_Accuracy", "Piece_EndToEnd_Incorrect_Squares", "Piece_EndToEnd_Threshold"]
            self.stats_names += ["Piece_EndToEnd_Relaxed_Incorrect_Squares", "Piece_EndToEnd_Relaxed_Threshold"]
            self.stats_names += ["Piece_EndToEnd_Four_Rotation_Incorrect_Squares", "Piece_EndToEnd_Four_Rotation_Threshold", "Piece_EndToEnd_Four_Rotation_mAP"]
            self.stats_names += [f"Piece_AP/{name}" for name in PIECE_NAMES]
            self.stats_names += ["Piece_Type_Unclear_Count", "Piece_EndToEnd_FullIdentity_Incorrect_Squares", "Piece_EndToEnd_FullIdentity_Threshold", "Piece_EndToEnd_Relaxed_FullIdentity_Incorrect_Squares", "Piece_EndToEnd_Relaxed_FullIdentity_Threshold"]

        self.greater_component_is_better = dict((k, True) for k in self.stats_names)
        if piece_metrics:
            self.greater_component_is_better["Piece_EndToEnd_Incorrect_Squares"] = False
            # This is operating-point metadata, not a model-quality objective.
            self.greater_component_is_better["Piece_EndToEnd_Threshold"] = False
            self.greater_component_is_better["Piece_EndToEnd_Relaxed_Incorrect_Squares"] = False
            self.greater_component_is_better["Piece_EndToEnd_Relaxed_Threshold"] = False
            self.greater_component_is_better["Piece_EndToEnd_Four_Rotation_Incorrect_Squares"] = False
            self.greater_component_is_better["Piece_EndToEnd_Four_Rotation_Threshold"] = False
            for name in self.stats_names:
                if "FullIdentity" in name or name == "Piece_Type_Unclear_Count":
                    self.greater_component_is_better[name] = False

        if oks_sigmas is None:
            if num_joints == 17:
                oks_sigmas = np.array([0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089])
            else:
                oks_sigmas = np.array([0.1] * num_joints)
                logger.warning(
                    f"Using default OKS sigmas of `0.1` for a custom dataset with {num_joints} joints. "
                    f"To silence this warning, you may want to specify OKS sigmas explicitly as it has direct impact on the AP score."
                )

        if len(oks_sigmas) != num_joints:
            raise ValueError(f"Length of oks_sigmas ({len(oks_sigmas)}) should be equal to num_joints {num_joints}")

        self.oks_sigmas = torch.tensor(oks_sigmas).float()

        self.component_names = list(self.greater_component_is_better.keys())
        self.components = len(self.component_names)

        self.post_prediction_callback = post_prediction_callback
        self.is_distributed = is_distributed()
        self.world_size = None
        self.rank = None
        self.add_state("predictions", default=[], dist_reduce_fx=None)
        self.add_state("board_predictions", default=[], dist_reduce_fx=None)
        self.add_state("board_relaxed_predictions", default=[], dist_reduce_fx=None)
        self.add_state("board_four_rotation_predictions", default=[], dist_reduce_fx=None)
        self.add_state("piece_predictions", default=[], dist_reduce_fx=None)
        self.add_state("piece_confusions", default=[], dist_reduce_fx=None)
        self.add_state("piece_color_counts", default=[], dist_reduce_fx=None)
        self.add_state("piece_type_unclear_counts", default=[], dist_reduce_fx=None)
        self.add_state("piece_end_to_end_frames", default=[], dist_reduce_fx=None)
        self.add_state("piece_end_to_end_relaxed_frames", default=[], dist_reduce_fx=None)
        self.add_state("piece_end_to_end_four_rotation_frames", default=[], dist_reduce_fx=None)

    @torch.no_grad()
    def update(
        self,
        preds: Any,
        target: Any,
        gt_joints: List[np.ndarray] = None,
        gt_bboxes: List[np.ndarray] = None,
        gt_areas: List[np.ndarray] = None,
        gt_samples: List[PoseEstimationSample] = None,
    ):
        """
        Decode the predictions and update the metric.

        The signature of this method is a bit complicated, because we want to support both old-style form of
        passing groundtruth information (gt_joints, gt_bboxes, gt_areas) and a new style of passing
        groundtruth information as a list of PoseEstimationSample objects.

        Passing PoseEstimationSample objects is more convenient and default way to go with sample-centric datasets introduced in SuperGradients 3.3.
        Two options are mutually exclusive, so if you pass groundtruth_samples, all other arguments are ignored and vice versa.

        :param preds :      Raw output of the model
        :param target:      Targets for the model training (Not used for evaluation)
        :param gt_joints:   List of ground-truth joints for each image in the batch. Each element is a numpy array of shape (num_instances, num_joints, 3).
                            Note that augmentation/preprocessing transformations (Affine transforms specifically) must also be applied to gt_joints.
                            This is to ensure joint coordinates are transforms identically as image. This is differs form COCO evaluation,
                            where predictions rescaled back to original size of the image.
                            However, this makes code much more (unnecessary) complicated, so we do it differently and evaluate joints in the coordinate
                            system of the predicted image.

        :param gt_bboxes:   Bounding boxes of the groundtruth instances (XYWH).
                            This is COCO-specific and is used in OKS computation for instances w/o visible keypoints.
                            If not provided, the bounding box is computed as the minimum bounding box that contains all visible keypoints.

        :param gt_areas:    Area of the groundtruth area. in COCO this is the area of the corresponding segmentation mask and not the bounding box,
                            so it cannot be computed programmatically. It's value used in object-keypoint similarity metric (OKS) computation.
                            If not provided, the area is computed as the product of the width and height of the bounding box.
                            (For instance this is used in CrowdPose dataset)
        :param gt_samples:  List of ground-truth samples

        """
        self._app_board_policy = len(preds[0]) == 8
        if self.piece_metrics:
            if gt_samples is None:
                raise ValueError("Piece metrics need ground truth passed as gt_samples")
            self._update_pieces(preds, gt_samples)
        predictions: List[ChessPoseEstimationPredictions] = self.post_prediction_callback(preds)  # Decode raw predictions into poses

        if gt_samples is not None:
            self._update_with_samples(predictions, gt_samples)
        else:
            self._update_with_old_style_args(predictions, gt_joints, gt_bboxes, gt_areas)

    def _update_pieces(self, preds: Any, gt_samples: List[PoseEstimationSample]) -> None:
        """Evaluate recognition in GT geometry and cache app square winners for threshold tuning.

        Images whose annotation has no usable board cannot place their pieces, so they are left out.
        """
        class_scores, pose_coords, pose_scores = (x.detach().float().cpu().numpy() for x in preds[0][1:4])
        objectness = preds[0][4].detach().float().cpu().numpy() if len(preds[0]) in (7, 8) else None
        if self.piece_score_mode != "objectness":
            if objectness is None:
                raise ValueError("Piece score products require separate objectness/type/color outputs")
            # Weight before either annotated-geometry or predicted-geometry square selection.
            types = preds[0][5].detach().float().cpu().numpy()
            objectness = objectness * types.max(axis=-1, keepdims=True)
            if self.piece_score_mode == "objectness_type_color":
                colors = preds[0][6].detach().float().cpu().numpy()
                objectness = objectness * colors.max(axis=-1, keepdims=True)
        uncertainty = preds[0][7].detach().float().cpu().numpy() if len(preds[0]) == 8 else None
        for i, sample in enumerate(gt_samples):
            joints, labels = np.asarray(sample.joints), np.asarray(sample.labels).reshape(-1)
            homography = annotated_board_homography(joints, labels, self.piece_image_size)
            if homography is None:
                continue
            truth = annotated_squares(joints, labels, self.piece_image_size, homography=homography)
            readings = square_readings(class_scores[i], pose_coords[i], homography, self.piece_image_size,
                                       objectness=None if objectness is None else objectness[i])
            flags = getattr(sample, "type_unclear", None)
            unclear = set()
            if flags is not None and np.any(flags):
                unclear = set(annotated_squares(joints[np.asarray(flags, dtype=bool)], labels[np.asarray(flags, dtype=bool)], self.piece_image_size, homography=homography))
            self.piece_type_unclear_counts.append(len(unclear))
            per_class, _ = match_squares(readings, truth, unclear)
            for cls, (matched, scores, targets) in per_class.items():
                matched = torch.from_numpy(matched).view(-1, 1)
                self.piece_predictions.append((cls, matched, torch.zeros_like(matched), torch.from_numpy(scores), targets))
            occupied = truth.keys() & readings.keys()
            self.piece_color_counts.append((sum(truth[s] // 6 == readings[s][0] // 6 for s in occupied), len(occupied)))

            app_readings = app_square_readings(
                class_scores[i],
                pose_coords[i],
                pose_scores[i],
                self.piece_image_size,
                confidence_threshold=self.piece_confidence_threshold,
                board_keypoint_threshold=self.piece_board_keypoint_threshold,
                piece_confidence_threshold=0.0,
                objectness=None if objectness is None else objectness[i],
                board_log_uncertainty=None if uncertainty is None else uncertainty[i],
                board_ranking_beta=self.board_ranking_beta,
            )
            self.piece_end_to_end_frames.append((app_readings, truth, unclear))
            # Relaxed: a board read turned 180 degrees, judged by its geometry, has its squares turned back.
            predicted = app_board_homography(
                class_scores[i], pose_coords[i], pose_scores[i], self.piece_image_size, self.piece_confidence_threshold, self.piece_board_keypoint_threshold,
                None if uncertainty is None else uncertainty[i],
                self.board_ranking_beta,
            )
            relaxed = rotate_readings_180(app_readings) if board_rotated_180(predicted, homography) else app_readings
            self.piece_end_to_end_relaxed_frames.append((relaxed, truth, unclear))
            four = rotate_readings(app_readings, board_rotation_turns(predicted, homography))
            self.piece_end_to_end_four_rotation_frames.append((four, truth, unclear))
            fixed_readings = {s: reading for s, reading in app_readings.items() if reading[1] >= self.piece_confidence_threshold}
            _, confusion = match_squares(fixed_readings, truth, unclear)
            self.piece_confusions.append(confusion)

    def piece_confusion_matrix(self) -> np.ndarray:
        """Summed 13x13 confusion over the evaluated images: rows annotated, columns read; index 12 is an empty square."""
        if not self.piece_confusions:
            return np.zeros((13, 13), dtype=np.int64)
        return np.sum(self.piece_confusions, axis=0)

    def _update_with_samples(self, predictions: List[ChessPoseEstimationPredictions], gt_samples: List[PoseEstimationSample]) -> None:
        """
        Update internal state of metric class with a batch of predictions and groundtruth samples.

        :param predictions: Decoded list of pose predictions
        :param gt_samples:  Corresponding list of groundtruth samples
        """
        for i in range(len(predictions)):
            self.update_single_image(
                predicted_poses=predictions[i].poses,
                predicted_class_scores=predictions[i].scores,
                gt_joints=gt_samples[i].joints,
                gt_bboxes=gt_samples[i].bboxes_xywh,
                gt_areas=gt_samples[i].areas,
                gt_labels=gt_samples[i].labels,
                predicted_pose_scores=predictions[i].pose_scores,
            )

    def _update_with_old_style_args(
        self,
        predictions: List[Any],
        gt_joints: List[np.ndarray],
        gt_bboxes: Optional[List[np.ndarray]],
        gt_areas: Optional[List[np.ndarray]],
        gt_labels: Optional[List[np.ndarray]] = None,
    ) -> None:
        """
        This method is here for backward compatibility with old-style datasets that do not use PoseEstimationSample objects.
        The now deprecated way of passing groundtruth information was through a dictionary with 'gt_joints', 'gt_bboxes', 'gt_areas' keys
        which is not convenient and error-prone.

        It is still supported, but we recommend to use PoseEstimationSample objects instead.
        :param predictions: Decoded pose predictions
        :param gt_joints: List of ground-truth joints for each image in the batch. Each element is a numpy array of shape (num_instances, num_joints, 3).
        :param gt_bboxes: List of ground-truth bounding boxes for each image in the batch.
                          Each element of list is a numpy array of shape (num_instances, 4) and boxes are in XYWH format.
                          Can be None, in which case bounding boxes are computed as minimum bounding box that contains all visible keypoints.
        :param gt_areas:  List of ground-truth areas for each image in the batch.
                          Can be None, in which case areas are computed as the product of the width and height of the bounding box.
        """
        for i in range(len(predictions)):
            self.update_single_image(
                predicted_poses=predictions[i].poses,
                predicted_class_scores=getattr(predictions[i], "class_scores", getattr(predictions[i], "scores", None)),
                gt_joints=gt_joints[i],
                gt_bboxes=gt_bboxes[i] if gt_bboxes is not None else None,
                gt_areas=gt_areas[i] if gt_areas is not None else None,
                gt_labels=gt_labels[i] if gt_labels is not None else None,
                predicted_pose_scores=getattr(predictions[i], "pose_scores", None),
            )

    def update_single_image(
        self,
        predicted_poses: Union[Tensor, np.ndarray],
        predicted_class_scores: Union[Tensor, np.ndarray],
        gt_joints: np.ndarray,
        gt_bboxes: Optional[np.ndarray],
        gt_areas: Optional[np.ndarray],
        gt_labels: Optional[np.ndarray],
        predicted_pose_scores: Optional[Union[Tensor, np.ndarray]] = None,
    ) -> None:
        """
        Update internal state of metric class with a single image predictions & corresponding groundtruth.
        Method compute OKS for predicted poses, match them to groundtruth poses and update internal state of the metric.
        :param predicted_poses:  Predicted poses of shape (num_instances, num_joints, 3)
        :param predicted_class_scores: Predicted class scores of shape (num_instances, num_classes)
        :param gt_joints:        Groundtruth joints of shape (num_instances, num_joints, 3)
        :param gt_bboxes:        Groundtruth bounding boxes of shape (num_instances, 4) in XYWH format
        :param gt_areas:         Groundtruth areas of shape (num_instances,)
        :param gt_labels:        Groundtruth labels of shape (num_instances,)
        :param predicted_pose_scores: Optional keypoint confidences of shape (num_instances, num_joints), used only for board homography fitting.
        """
        if len(predicted_poses) == 0 and len(gt_joints) == 0:
            return
        if predicted_class_scores is None:
            raise ValueError("Predicted class scores must be provided for chess pose estimation metrics")

        predicted_poses = convert_to_tensor(predicted_poses, dtype=torch.float32, device="cpu")
        predicted_class_scores = convert_to_tensor(predicted_class_scores, dtype=torch.float32, device="cpu")
        if predicted_pose_scores is not None:
            predicted_pose_scores = convert_to_tensor(predicted_pose_scores, dtype=torch.float32, device="cpu")
            if predicted_pose_scores.shape != predicted_poses.shape[:2]:
                raise ValueError("Predicted keypoint confidences must match the first two pose dimensions")

        if predicted_class_scores.ndim == 1:
            predicted_class_scores = predicted_class_scores.unsqueeze(-1)

        if len(predicted_poses) != predicted_class_scores.shape[0]:
            raise ValueError(
                "Length of predicted poses and class scores should be equal. Got {} and {}".format(len(predicted_poses), predicted_class_scores.shape[0])
            )

        if predicted_class_scores.shape[0] == 0:
            predicted_scores = torch.tensor([], dtype=torch.float32, device="cpu")
            predicted_labels = torch.tensor([], dtype=torch.long, device="cpu")
        else:
            predicted_scores, predicted_labels = torch.max(predicted_class_scores, dim=1)

        if gt_bboxes is None:
            gt_bboxes = compute_visible_bbox_xywh(torch.tensor(gt_joints[:, :, 0:2]), torch.tensor(gt_joints[:, :, 2]))

        if gt_areas is None:
            gt_areas = gt_bboxes[:, 2] * gt_bboxes[:, 3]

        gt_keypoints = convert_to_tensor(gt_joints, dtype=torch.float32, device="cpu")
        gt_areas = convert_to_tensor(gt_areas, dtype=torch.float32, device="cpu")
        gt_bboxes = convert_to_tensor(gt_bboxes, dtype=torch.float32, device="cpu")
        gt_labels_tensor = convert_to_tensor(gt_labels if gt_labels is not None else [], dtype=torch.long, device="cpu")
        if gt_labels_tensor.ndim > 1:
            gt_labels_tensor = gt_labels_tensor.view(-1)
        if gt_labels_tensor.numel() == 0 and len(gt_joints):
            gt_labels_tensor = torch.zeros(len(gt_joints), dtype=torch.long, device="cpu")
        if len(gt_labels_tensor) and len(gt_labels_tensor) != len(gt_joints):
            raise ValueError(f"Length of ground truth labels ({len(gt_labels_tensor)}) should match number of joints entries {len(gt_joints)}")

        gt_keypoints_xy = gt_keypoints[:, :, 0:2]
        gt_keypoints_visibility = gt_keypoints[:, :, 2]
        gt_all_kpts_invisible = gt_keypoints_visibility.eq(0).all(dim=1)
        gt_is_ignore = gt_all_kpts_invisible
        if len(predicted_scores) == 0 and len(gt_labels_tensor) == 0:
            return

        classes_tensors = []
        if len(predicted_labels):
            classes_tensors.append(predicted_labels)
        if len(gt_labels_tensor):
            classes_tensors.append(gt_labels_tensor)
        classes = torch.unique(torch.cat(classes_tensors)) if len(classes_tensors) else torch.tensor([], dtype=torch.long)

        for class_id in classes:
            cls_pred_mask = predicted_labels == class_id
            cls_gt_mask = gt_labels_tensor == class_id

            cls_targets_mask = torch.logical_and(~gt_is_ignore, cls_gt_mask)

            if len(gt_joints):
                targets = gt_keypoints_xy[cls_targets_mask]
                targets_visibilities = gt_keypoints_visibility[cls_targets_mask]
                targets_areas = gt_areas[cls_targets_mask]
                targets_bboxes = gt_bboxes[cls_targets_mask]
            else:
                targets = torch.zeros((0, self.num_joints, 2), dtype=torch.float32, device="cpu")
                targets_visibilities = torch.zeros((0, self.num_joints), dtype=torch.float32, device="cpu")
                targets_areas = torch.zeros((0,), dtype=torch.float32, device="cpu")
                targets_bboxes = torch.zeros((0, 4), dtype=torch.float32, device="cpu")

            targets_ignored = torch.zeros(targets.shape[0], dtype=torch.bool, device="cpu")

            empty_crowd_targets = torch.zeros((0, self.num_joints, 2), dtype=torch.float32, device="cpu")
            empty_crowd_visibilities = torch.zeros((0, self.num_joints), dtype=torch.float32, device="cpu")
            empty_crowd_targets_areas = torch.zeros((0,), dtype=torch.float32, device="cpu")
            empty_crowd_targets_bboxes = torch.zeros((0, 4), dtype=torch.float32, device="cpu")

            mr = compute_img_keypoint_matching(
                predicted_poses[cls_pred_mask],
                predicted_scores[cls_pred_mask],
                #
                targets=targets,
                targets_visibilities=targets_visibilities,
                targets_areas=targets_areas,
                targets_bboxes=targets_bboxes,
                targets_ignored=targets_ignored,
                #
                crowd_targets=empty_crowd_targets,
                crowd_visibilities=empty_crowd_visibilities,
                crowd_targets_areas=empty_crowd_targets_areas,
                crowd_targets_bboxes=empty_crowd_targets_bboxes,
                #
                iou_thresholds=self.iou_thresholds.to("cpu"),
                sigmas=self.oks_sigmas.to("cpu"),
                top_k=self.max_objects_per_image,
            )

            self.predictions.append((int(class_id), mr.preds_matched.cpu(), mr.preds_to_ignore.cpu(), mr.preds_scores.cpu(), int(mr.num_targets)))

            # Keep the original OKS records above for overall AP/AR. Board-only
            # metrics have their own matches at one geometric tolerance.
            if self.board_class_id is not None and int(class_id) == self.board_class_id:
                board_mr, relaxed_mr, four_rotation_mr = compute_board_homography_matching(
                    predicted_poses[cls_pred_mask],
                    predicted_scores[cls_pred_mask],
                    targets=targets,
                    targets_visibilities=targets_visibilities,
                    tolerance=self.board_max_square_error,
                    top_k=self.max_objects_per_image,
                    predicted_pose_scores=predicted_pose_scores[cls_pred_mask] if predicted_pose_scores is not None else None,
                    keypoint_confidence_threshold=0.2 if getattr(self, "_app_board_policy", False) else self.board_keypoint_confidence_threshold,
                    app_image_size=self.piece_image_size if getattr(self, "_app_board_policy", False) else None,
                    include_four_rotations=True,
                )
                for state, result in ((self.board_predictions, board_mr), (self.board_relaxed_predictions, relaxed_mr), (self.board_four_rotation_predictions, four_rotation_mr)):
                    state.append((int(class_id), result.preds_matched, result.preds_to_ignore, result.preds_scores, int(result.num_targets)))

    def _sync_dist(self, dist_sync_fn=None, process_group=None):
        """
        When in distributed mode, stats are aggregated after each forward pass to the metric state. Since these have all
        different sizes we override the synchronization function since it works only for tensors (and use
        all_gather_object)
        :param dist_sync_fn:
        :return:
        """
        if self.world_size is None:
            self.world_size = get_world_size() if self.is_distributed else -1
        if self.rank is None:
            self.rank = get_local_rank() if self.is_distributed else -1

        if self.is_distributed:
            for state_name in (
                "predictions",
                "board_predictions",
                "board_relaxed_predictions",
                "board_four_rotation_predictions",
                "piece_predictions",
                "piece_confusions",
                "piece_color_counts",
                "piece_type_unclear_counts",
                "piece_end_to_end_frames",
                "piece_end_to_end_relaxed_frames",
                "piece_end_to_end_four_rotation_frames",
            ):
                gathered_state_dicts = [None] * self.world_size
                torch.distributed.all_gather_object(gathered_state_dicts, getattr(self, state_name))
                setattr(self, state_name, list(itertools.chain(*gathered_state_dicts)))

    def _aggregate(self, predictions, num_thresholds: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Reduce accumulated per-image matches into per-class precision and recall.

        :param predictions: List of (class_id, preds_matched, preds_to_ignore, preds_scores, num_targets)
        :param num_thresholds: Number of match thresholds; defaults to the OKS thresholds, or 1 for board geometry.
        :return:            (precision, recall, classes), the arrays being [num_thresholds, num_classes]
                            with -1 in columns that had no targets.
        """
        T = len(self.iou_thresholds) if num_thresholds is None else num_thresholds
        classes = sorted({x[0] for x in predictions}) if len(predictions) else []
        K = max(1, len(classes))

        precision = -np.ones((T, K))
        recall = -np.ones((T, K))

        if len(predictions) > 0:
            for cls_idx, cls_value in enumerate(classes):
                cls_entries = [x for x in predictions if x[0] == cls_value]
                if len(cls_entries) == 0:
                    continue

                preds_matched_list = [x[1].cpu() for x in cls_entries]
                preds_to_ignore_list = [x[2].cpu() for x in cls_entries]
                preds_scores_list = [x[3].cpu() for x in cls_entries]

                preds_matched = torch.cat(preds_matched_list, dim=0) if len(preds_matched_list) else torch.zeros((0, T), dtype=torch.bool)
                preds_to_ignore = torch.cat(preds_to_ignore_list, dim=0) if len(preds_to_ignore_list) else torch.zeros((0, T), dtype=torch.bool)
                preds_scores = torch.cat(preds_scores_list, dim=0) if len(preds_scores_list) else torch.tensor([], dtype=torch.float32)
                n_targets = sum([x[4] for x in cls_entries])

                if n_targets == 0:
                    continue

                cls_precision, _, cls_recall, _, _ = compute_detection_metrics_per_cls(
                    preds_matched=preds_matched,
                    preds_to_ignore=preds_to_ignore,
                    preds_scores=preds_scores,
                    n_targets=n_targets,
                    recall_thresholds=self.recall_thresholds.cpu(),
                    score_threshold=0,
                    device="cpu",
                )

                precision[:, cls_idx] = cls_precision.cpu().numpy()
                recall[:, cls_idx] = cls_recall.cpu().numpy()

        return precision, recall, classes

    def compute(self) -> Dict[str, Union[float, torch.Tensor]]:
        """Compute the metrics for all the accumulated results.
        :return: Metrics of interest
        """
        precision, recall, _ = self._aggregate(self.predictions)

        def summarize(s):
            if len(s[s > -1]) == 0:
                mean_s = -1
            else:
                mean_s = np.mean(s[s > -1])

            return mean_s

        metrics = {"AP": summarize(precision), "AR": summarize(recall)}

        if self.iou_thresholds_to_report is not None and len(self.iou_thresholds_to_report):
            for t in self.iou_thresholds_to_report:
                mask = np.where(t == self.iou_thresholds)[0]
                metrics[f"AP_{t:.2f}"] = summarize(precision[mask])
                metrics[f"AR_{t:.2f}"] = summarize(recall[mask])

        if self.board_class_id is not None:
            board_precision, board_recall, _ = self._aggregate(self.board_predictions, num_thresholds=1)
            metrics["Board_AP"] = summarize(board_precision)
            metrics["Board_AR"] = summarize(board_recall)
            relaxed_precision, relaxed_recall, _ = self._aggregate(self.board_relaxed_predictions, num_thresholds=1)
            metrics["Board_Relaxed_AP"] = summarize(relaxed_precision)
            metrics["Board_Relaxed_AR"] = summarize(relaxed_recall)
            four_precision, four_recall, _ = self._aggregate(self.board_four_rotation_predictions, num_thresholds=1)
            metrics["Board_Four_Rotation_AP"] = summarize(four_precision)
            metrics["Board_Four_Rotation_AR"] = summarize(four_recall)

        if self.piece_metrics:
            aps = []
            for cls, name in enumerate(PIECE_NAMES):
                entries = [entry for entry in self.piece_predictions if entry[0] == cls]
                matched = np.concatenate([entry[1].cpu().numpy().reshape(-1) for entry in entries]) if entries else np.zeros(0, dtype=bool)
                scores = np.concatenate([entry[3].cpu().numpy() for entry in entries]) if entries else np.zeros(0)
                ap = piece_average_precision(matched, scores, sum(entry[4] for entry in entries), self.recall_thresholds.cpu().numpy())
                metrics[f"Piece_AP/{name}"] = ap
                aps.append(ap)
            metrics["Piece_mAP"] = summarize(np.asarray(aps))
            color_total = sum(total for _, total in self.piece_color_counts)
            metrics["Piece_Color_Accuracy"] = sum(correct for correct, _ in self.piece_color_counts) / color_total if color_total else -1.0
            errors, threshold = tune_piece_threshold(self.piece_end_to_end_frames)
            metrics["Piece_EndToEnd_Incorrect_Squares"] = errors
            metrics["Piece_EndToEnd_Threshold"] = threshold
            errors, threshold = tune_piece_threshold(self.piece_end_to_end_relaxed_frames)
            metrics["Piece_EndToEnd_Relaxed_Incorrect_Squares"] = errors
            metrics["Piece_EndToEnd_Relaxed_Threshold"] = threshold
            errors, threshold = tune_piece_threshold(self.piece_end_to_end_four_rotation_frames)
            metrics["Piece_EndToEnd_Four_Rotation_Incorrect_Squares"] = errors
            metrics["Piece_EndToEnd_Four_Rotation_Threshold"] = threshold
            metrics["Piece_EndToEnd_Four_Rotation_mAP"] = square_piece_average_precision(self.piece_end_to_end_four_rotation_frames, self.recall_thresholds.cpu().numpy())[0]
            metrics["Piece_Type_Unclear_Count"] = sum(self.piece_type_unclear_counts)
            for label, frames in (("", self.piece_end_to_end_frames), ("Relaxed_", self.piece_end_to_end_relaxed_frames)):
                full_errors, full_threshold = tune_piece_threshold([frame[:2] for frame in frames])
                metrics[f"Piece_EndToEnd_{label}FullIdentity_Incorrect_Squares"] = full_errors
                metrics[f"Piece_EndToEnd_{label}FullIdentity_Threshold"] = full_threshold

        # Trainer zips computed values with component_names; insertion order must agree.
        return {name: metrics[name] for name in self.component_names}
