# Chess augmentation order

The chess pose recipe uses:

1. Random framing of a 4:3 window that preserves every initially in-frame annotated
   board and piece point with a sampled one-to-two-square margin. Downscale a large
   source by area averaging; the window itself is cut in step 3. Zoom-in does not
   enlarge the source image first.
2. Brightness, contrast and HSV (blur, noise and JPEG compression are currently disabled).
3. Combined rotation, shear, and optional perspective distortion, warped together with the
   framing cut in one cubic resample to 640 x 480 with black padding.
4. Normalization and removal of empty/small instances.

Downscaling uses one area shrink and one near-1x cubic warp; enlargement uses the
final cubic warp directly. Previously a half-size JPEG decode, an area shrink and two bilinear warps made
training images about 2.7x softer (Laplacian variance) than this.

Framing before geometry prevents rotation from clipping a board against the original
portrait or panoramic image boundaries before the eventual 4:3 canvas is available.
It does not guarantee that every rotation fits in 640 x 480.

`KeypointsBoardSafeGeometry` samples rotation up to 90 degrees in either direction,
shear up to 5 degrees on each axis, and inward corner perspective distortion up to
15% with probability 0.5. It composes the matrices and checks the final coordinates
before rendering one image warp. There is no extra random scaling or translation.

New recipes set `margin_squares_range: [1, 2]`. Sample the margin uniformly and
project a square neighborhood around every initially in-frame annotated point
through the board homography, including pieces outside the board and known occluded
pieces. Near a projection horizon, use the average projected square size instead.
Crop width is uniform from the tightest safe enclosing 4:3 window to the full-context
width, `max(source_width, source_height * 4/3)`, or the tight width if that is larger.
Sample crop position uniformly over the feasible intervals, preferring positions
inside the source when possible. This one continuous distribution includes close
and wide views without separate crop modes. Points at source edges can prevent
zoom-in: retain full context and pad for margin the source lacks. Without usable
board geometry, retain the full source view instead of inventing square units.

The entire projected margin boundary must remain inside the output after geometry,
so all initially in-frame known points remain inside as well. Missing points stay
missing, and pre-existing off-image board annotations do not constrain framing.
Frozen crops without `margin_squares_range` keep the legacy floor at the largest
inscribed 4:3 window and the geometry rule retaining at least 75% of each board's
initially in-frame points (and at least four where present).

Candidates that violate the point/margin guard are resampled, up to 20 attempts. If all
fail, geometry is the identity. This intentionally makes the accepted angle and
perspective distributions depend on the framing; it does not shrink the board to
fit a rejected angle. The limits and attempt count are recipe parameters.

Validation uses `KeypointsBoardFocusLetterbox`: resize the entire image proportionally
(area averaging for shrink, bilinear for enlargement) to fit 640 x 480, then center with black padding on only one axis (or
none for a 4:3 image). Opposite padding widths differ by at most one pixel.

The exception is a board the app would refuse as too small: its a1-a8-h8-h1 outline
covering less than 0.12 of the letterboxed frame (`AppConfig.minBoardFrameFraction`).
Then the photo is first cropped to the board plus two squares on every side, measured
through the annotation homography, widened to 4:3 around the board and slid back inside
the photo. No padding is added for margin the photo lacks; an axis the crop cannot fit
keeps the whole photo. Pieces outside the crop are dropped. The crop follows only from
the annotations, so validation frames are identical on every run. Inference has no
annotations and uses the plain whole-image letterbox. The SightCheck evaluator imports
the same window function.

Both dataset recipes enable `preserve_out_of_frame_board_annotations`. Known finite
board coordinates retain their annotation flags through source sanitization, framing,
geometry and validation, even beyond the final input canvas. Coordinates are transformed
with the image but never clamped to its edges. Missing annotations (v=0) stay missing.
Piece boundary masking and box clipping are unchanged. This policy is opt-in; generic
pose datasets keep their existing behavior. Unlike the earlier implementation of this
flag, the final canvas check no longer clears known board flags.

The chess loss recipe also enables `ignore_unannotated_board_keypoints`: board
confidence loss is averaged over known landmarks only, matching coordinate regression.
A board with no known landmarks contributes zero to both pose terms. Known board
landmarks are positive confidence targets regardless of physical visibility or image
boundaries; confidence is therefore not a physical-visibility label. Missing board
landmarks produce no coordinate or confidence gradient. Direct loss callers
default to the old confidence policy unless they enable the new option.

The existing head already predicts unrestricted coordinate offsets; only confidence
uses a sigmoid. Negative coordinates and coordinates beyond width/height require no
architecture change. Their accuracy still depends on image context and annotation quality.

Use a new run with the updated code and resolved recipe for this supervision change.
Reproducing an older run requires its original SuperGradients revision as well as its
saved configuration; the earlier preservation flag had different final-canvas semantics.

## Conditional orientation and board weighting

The current recipe sets `board_localization_loss_multiplier: 2.0`. This multiplies
only board box IoU, box DFL and keypoint regression, leaving the underlying scalar
weights, detection classification, pose confidence and piece losses unchanged.

`rotation_invariant_start_epoch: 0` and `rotation_invariant_max_pieces: 6` accept
either complete 180-degree board labelling from the first epoch, only when the
original annotation has at most six on-board pieces. The count is computed in
annotation coordinates using the board homography, before augmentation. Off-board
pieces do not count. Missing/degenerate or inconsistent geometry gives an unknown
count and strict orientation. Cropping/filtering preserves the original count.
The collator carries it in an optional fourth target tensor; it does not change
the canonical `gt_samples` used by validation metrics.

Assignment OKS and pose regression use the same masked-MSE whole-board orientation
choice for eligible targets. Coordinates and known-point masks are permuted together;
ties retain the annotated orientation. More than six pieces always remain strict.
Missing count metadata is an error when conditional rotation is enabled. The threshold
is configurable; `None` retains the legacy unconditional eligibility rule.

`log_pose_diagnostics: True` adds board/piece contributions for all five loss terms.
Each pair sums to its existing aggregate term after weights and normalization.
`rotation_eligible_fraction` is the per-batch fraction of GT boards eligible for
relaxation; `rotation_flipped_assigned_fraction` is the fraction of eligible matched
board anchors that chose the flipped labelling. These are loss diagnostics, not new
validation metrics. Checkpoints are retained at 300 and every 100 epochs from 500
through 1000. Model initialization is seeded before constructing its random heads.

For constrained GPU memory, `normalize_accumulated_gradients: True` averages each
accumulation window and flushes a partial final window at the epoch boundary.
The default generic recipe keeps legacy summed accumulation; the chess recipe opts
into averaging (identical when `batch_accumulate: 1`). A smaller physical batch still
changes batch-normalization statistics and is not exactly equivalent to a large batch.
An optional top-level `cuda_memory_fraction` caps the process's PyTorch CUDA allocator;
other CUDA allocations and other processes still need separate free-memory monitoring.

Every configured image padding/fill value is zero. Random square masking is removed.
Appearance effects run before the geometry warp adds padding, so they cannot brighten it.
The image-only wrapper leaves annotations untouched and rejects geometric transforms.
Changing this recipe affects future runs; it does not alter an existing run's
resolved configuration.

The new crop can enlarge naturally small boards, including in native 640 x 480
sources. Appearance runs on the area-shrunk source for downscaling, or the original
source for enlargement; the final cubic warp performs the zoom. Pixel-sized blur/noise
remains disabled. YOLO and RF-DETR share these exact transforms. RF-DETR's new
`input_resize: shared` adapter keeps their 640 x 480 result; legacy frozen RF configs
retain their extra 576 x 576 bilinear resize.

Piece boxes are rebuilt at load: each becomes the image extent of one board square
centred on the piece, using the homography from the board's annotated landmarks. The
annotated boxes are a fixed 64 source pixels, which ranged from 0.7x to 2.9x a square
across photo resolutions; boxes decide anchor assignment and the piece OKS scale.
