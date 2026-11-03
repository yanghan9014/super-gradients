"""Continuous zoom, point/margin preservation, and resampling regressions."""

import random
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from super_gradients.training.transforms.keypoints import KeypointsBoardFramedCrop, KeypointsBoardSafeGeometry
from tests.unit_tests.keypoints_board_framed_crop_test import sample


def crop(**kwargs):
    return KeypointsBoardFramedCrop(randomize=True, margin_squares_range=(1, 2),
                                    preserve_out_of_frame_board_annotations=True, defer_crop=True, **kwargs)


def test_native_size_can_zoom_and_samples_wide_sizes_and_noncentral_positions():
    source = sample(640, 480, (240, 160, 400, 320), pieces=[(410, 240)])
    random.seed(123)
    draws = np.array([crop().window(source) for _ in range(1000)])
    assert draws[:, 2].min() < 350  # Source is already 640x480; it can still enlarge.
    assert draws[:, 2].max() > 630
    assert (draws[:, 2] > 550).mean() > 0.15
    centres = draws[:, :2] + draws[:, 2:] * np.array([0.5, 0.375])
    assert np.std(centres[:, 0]) > 10 and np.std(centres[:, 1]) > 10
    assert len(np.unique(draws[:, 2].round(2))) > 900


@pytest.mark.parametrize("size,box,pieces", [
    ((640, 480), (240, 160, 400, 320), [(410, 240)]),
    ((960, 720), (430, 310, 510, 390), [(530, 330)]),
    ((720, 960), (100, 100, 620, 860), [(10, 500)]),
    ((640, 480), (0, 10, 500, 450), [(630, 240)]),
])
def test_all_known_in_frame_points_and_sampled_margin_survive_final_geometry(size, box, pieces):
    random.seed(42)
    for _ in range(40):
        source = sample(*size, box, pieces=pieces)
        source.joints[-1, 0, 2] = 1  # Known but occluded still counts.
        framed = crop().apply_to_sample(source)
        guard = framed.geometry_guard_points.copy()
        geometry = KeypointsBoardSafeGeometry(interpolation_mode=cv2.INTER_CUBIC)
        chosen = []
        original = geometry._get_sample_matrix
        def capture(*args):
            choice = original(*args)
            chosen.append(choice[0])
            return choice
        with patch.object(geometry, "_get_sample_matrix", side_effect=capture):
            result = geometry.apply_to_sample(framed)
        transformed_guard = cv2.perspectiveTransform(guard[None], chosen[0])[0]
        assert (transformed_guard >= -1e-4).all()
        assert (transformed_guard <= [640 + 1e-4, 480 + 1e-4]).all()
        known = result.joints[..., 2] > 0
        assert known.sum() == 9 + len(pieces)
        xy = result.joints[..., :2][known]
        assert (xy >= 0).all() and (xy < [640, 480]).all()
        assert result.image.shape == (480, 640, 3)
        assert result.pending_crop is None


def test_geometry_rejects_candidate_that_keeps_point_but_cuts_its_margin():
    source = sample(640, 480, (240, 160, 400, 320), pieces=[(430, 240)])
    transform = KeypointsBoardFramedCrop(margin_squares_range=(2, 2), defer_crop=True)
    framed = transform.apply_to_sample(source)
    guard = framed.geometry_guard_points.copy()
    geometry = KeypointsBoardSafeGeometry(max_attempts=2)
    move = np.eye(3)
    move[0, 2] = 10  # The tight limiting axis has no spare margin boundary space.
    move[1, 2] = 10
    with patch.object(geometry, "_sample_matrix", side_effect=[move, np.eye(3)]) as draws:
        result = geometry.apply_to_sample(framed)
    assert draws.call_count == 2
    assert (guard >= -1e-4).all() and (guard <= [640 + 1e-4, 480 + 1e-4]).all()
    assert (result.joints[..., 2] > 0).sum() == 10


def test_frontoparallel_margin_is_measured_in_board_squares_around_pieces_too():
    source = sample(640, 480, (200, 160, 360, 320), pieces=[(440, 240)])
    transform = KeypointsBoardFramedCrop(margin_squares_range=(1, 2))
    support, measured = transform._margin_support(source, 1.5)
    assert measured
    # Board has 20-pixel squares; even the piece beyond the board gets 30px padding.
    np.testing.assert_allclose(support.min(axis=0), [170, 130], atol=1e-4)
    np.testing.assert_allclose(support.max(axis=0), [470, 350], atol=1e-4)


def test_missing_and_preexisting_off_frame_points_do_not_force_zoom_out():
    source = sample(640, 480, (-80, 160, 240, 400))
    source.joints[0, 4] = [10000, 10000, 0]
    transform = crop()
    random.seed(5)
    framed = transform.apply_to_sample(source)
    assert framed.joints[0, 4, 2] == 0
    assert framed.joints[0, 5, 2] == 1
    assert np.isfinite(framed.geometry_guard_points).all()


def test_source_without_measurable_board_keeps_full_context():
    source = sample(640, 480, (240, 160, 400, 320), pieces=[(20, 240)])
    source.joints[0, 3:, 2] = 0
    left, top, width = crop().window(source)
    assert (left, top, width) == pytest.approx((0, 0, 640))


def test_source_lacking_margin_keeps_full_view_and_pads_instead_of_zooming():
    source = sample(640, 480, (0, 80, 320, 400), pieces=[(639.5, 240)])
    random.seed(7)
    left, top, width = crop().window(source)
    assert width >= 640 and left <= 0 and top <= 0
    assert left + width >= 640 and top + width * 0.75 >= 480


def test_zoom_does_not_expand_full_photo_and_uses_one_cubic_warp():
    source = sample(640, 480, (300, 220, 340, 260))
    # Mark the pawn's source point to test image/annotation alignment after magnification.
    source.image[237:244, 317:324] = [20, 30, 40]
    transform = KeypointsBoardFramedCrop(margin_squares_range=(1, 1), defer_crop=True)
    framed = transform.apply_to_sample(source)
    assert framed.image.shape == (480, 640, 3)  # Never resize the whole image 8x.
    assert framed.pending_crop_scale[0] > 1
    geometry = KeypointsBoardSafeGeometry(interpolation_mode=cv2.INTER_CUBIC)
    with patch.object(geometry, "_sample_matrix", return_value=np.eye(3)):
        with patch("cv2.warpPerspective", wraps=cv2.warpPerspective) as warps:
            result = geometry.apply_to_sample(framed)
    assert warps.call_args_list[0].kwargs["flags"] == cv2.INTER_CUBIC
    np.testing.assert_array_equal(result.image[240, 320], [20, 30, 40])


def test_downscale_uses_area_before_cubic_warp():
    source = sample(1920, 1080, (400, 200, 1400, 900))
    with patch("cv2.resize", wraps=cv2.resize) as resize:
        crop().apply_to_sample(source)
    assert resize.call_args_list[0].kwargs["interpolation"] == cv2.INTER_AREA


@pytest.mark.parametrize("margins", [(0, 1), (2, 1), (1,), (1, float("nan")), (1, float("inf"))])
def test_invalid_margin_range(margins):
    with pytest.raises(ValueError):
        KeypointsBoardFramedCrop(margin_squares_range=margins)
