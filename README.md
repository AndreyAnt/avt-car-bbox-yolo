# AVT Car Bounding Box YOLO API

FastAPI service for detecting the main vehicle bounding box in photos of cars,
vans and trucks, with defaults tuned for raw exterior 360-degree panoramas.
The service uses YOLO for vehicle detection, ranks candidates by visible area
with bounded vertical-position and operator-direction priorities, and includes a
roll-verification pass for cars split across the left/right edge of an
equirectangular projection. Version 0.1.24 adds a closer vehicle-detection pass
on a region of 2:1 panoramas when an operator direction is available.

For the changes, migration notes and capture validation results in Russian,
see [the 0.1.24 handoff](docs/crop-refinement-ru.md).

## What It Returns

The main response field is:

```json
{
  "bbox_xyxy": [5503.612548828125, 1325.8834228515625, 850.34619140625, 2058.998291015625],
  "wraps_x": true
}
```

`bbox_xyxy` is always `[xMin, yMin, xMax, yMax]` in input-image pixel
coordinates.

If `wraps_x` is `false`, then `xMin <= xMax`.

If `wraps_x` is `true`, the car crosses the horizontal panorama seam and
`xMax` may be smaller than `xMin`. In that case the bbox is interpreted as two
visible segments:

- right segment: `xMin .. image_width`
- left segment: `0 .. xMax`

This keeps coordinates in the original image geometry instead of returning a
modified/rolled image coordinate system.

## Project Layout

```text
app.py                    FastAPI app, YOLO loading, API schemas, endpoints
car_detection_logic.py    Pure bbox ranking and roll-verification logic
findCar.sh                Runpod helper script for one image
tests/                    Pure detection logic and API regression tests
scripts/                  Cached replay and real-model capture validation
docs/                     Release and migration notes
requirements.txt          Runtime dependencies
requirements-test.txt     Lightweight test dependencies
requirements-dev.txt      Runtime plus test dependencies
Dockerfile                CPU-only distributable container
Dockerfile.gpu            NVIDIA CUDA container for GPU hosts
```

Local sample images and generated YOLO outputs live under `examples/`, which is
ignored by git.

## Python Environment

The repo is pinned to Python `3.10.8` for both `asdf` and `pyenv`:

```text
.tool-versions
.python-version
```

With `asdf`:

```bash
asdf install
python3 -m venv .venv
source .venv/bin/activate
```

With `pyenv`:

```bash
pyenv install 3.10.8
pyenv local 3.10.8
python -m venv .venv
source .venv/bin/activate
```

## Running Tests

Install the lightweight test dependencies (no Torch, Ultralytics, or model weights
are needed). API tests use fixed YOLO outputs to exercise both endpoints:

```bash
python -m pip install -r requirements-test.txt
python -m pytest
```

Coverage report:

```bash
python -m pytest --cov=car_detection_logic --cov-report=term-missing
```

The tests embed selected real Runpod/YOLO outputs from:

```text
examples/runpod_outputs/b_pack_v2
examples/runpod_outputs/c_pack_v2
```

The intentionally excluded cases are `b06`, `b07`, and `c06`, because those
images represent ambiguous or unusual placement cases that should not anchor the
older Runpod edge-case expectations. The new capture fixture independently
includes **every** frame in its four captures, including unresolved failures.

Replay the recorded model outputs without photographs or model dependencies:

```bash
python scripts/replay_capture_validation.py
```

The tracked fixture contains 128 exterior cases and 38 explicit `other` cases.
The API contract test freezes v0.1.23 parameter defaults and response schemas;
documentation and version examples are excluded from that comparison.

## Running Locally

Install full runtime dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the API:

```bash
python app.py
```

The service listens on `0.0.0.0:8000` by default. Override with:

```bash
PORT=8080 python app.py
```

Health check:

```bash
curl http://localhost:8000/health
```

Readiness check:

```bash
curl http://localhost:8000/ping
```

## API Docs

FastAPI generates OpenAPI docs automatically:

```text
http://localhost:8000/docs
http://localhost:8000/redoc
http://localhost:8000/openapi.json
```

Export the OpenAPI schema:

```bash
curl http://localhost:8000/openapi.json > openapi.json
```

The API schemas and examples are defined in `app.py` with Pydantic models.

## Endpoints

### `GET /ping`

Returns `200` when the model has warmed up:

```json
{
  "status": "healthy"
}
```

Returns `503` while the worker is still warming:

```json
{
  "detail": "Model warming up"
}
```

### `GET /health`

Returns model and container metadata:

```json
{
  "ok": true,
  "model_ready": true,
  "app_version": "0.1.24",
  "model": "yolov8n.pt",
  "vehicle_class_ids": [2, 5, 7],
  "car_class_ids": [2, 5, 7]
}
```

### `POST /detect`

Detect the main vehicle in one uploaded image.

Example:

```bash
curl -X POST "http://localhost:8000/detect?shot_type=b&roll_verify=true&draw_output=false" \
  -F "file=@examples/a01.jpg"
```

Useful query parameters:

```text
conf                    YOLO confidence threshold, default 0.25
imgsz                   Vehicle inference image size, default 1920
max_det                 Max raw detections, default 300
candidate_limit         Max suggestion boxes to draw, default 10
draw_output             Include base64 JPEG with selected bbox, default false
draw_suggestions        Draw candidate boxes when draw_output=true, default false
roll_verify             Enable panorama seam verification, default true
vertical_center_weight  Vertical-center bonus strength, default 1.0, range 0..4
horizontal_center_weight  Optional center/seam X bonus, default 0.0, range 0..4
vertical_center_sigma   Gaussian Y prior width, default 0.035, range 0.01..0.5
operator_prior          Enable operator-direction bonus, default true
shot_type               a, b, c, d, other; default b
```

Response:

```json
{
  "filename": "b04.jpg",
  "image_size": {
    "w": 6080,
    "h": 3040
  },
  "app_version": "0.1.24",
  "bbox_xyxy": [
    5503.612548828125,
    1325.8834228515625,
    850.34619140625,
    2058.998291015625
  ],
  "confidence": 0.8547395467758179,
  "wraps_x": true,
  "status": "selected",
  "operator_prior_applied": true
}
```

If `draw_output=true` and the shot is not skipped, the response also includes:

```json
{
  "output_image_mime_type": "image/jpeg",
  "output_image_base64": "/9j/4AAQSkZJRgABAQAAAQABAAD..."
}
```

### `POST /detect-batch`

Detect the main vehicle in multiple uploaded images.

Example:

```bash
curl -X POST "http://localhost:8000/detect-batch?roll_verify=true&chunk_size=1" \
  -F "files=@examples/b01.jpg" \
  -F "files=@examples/b02.jpg"
```

Additional query parameter:

```text
chunk_size         Number of images per YOLO batch call, default 8
```

All detection query options also apply to the batch. A shared `shot_type` query
parameter supplies the type for every file. For mixed shot types, send one
multipart `shot_types` value per file, in the same order:

```bash
curl -X POST "http://localhost:8000/detect-batch?chunk_size=1" \
  -F "files=@examples/high-view.jpg" \
  -F "files=@examples/interior.jpg" \
  -F "shot_types=a" \
  -F "shot_types=other"
```

When present, `shot_types` overrides the shared query value and must contain
exactly one valid type per file; a count mismatch or invalid type returns HTTP
422 before inference. Results retain upload order. Entries explicitly marked
`other` are skipped; invalid exterior files return per-file errors while other files continue
through detection.

## Supported Vehicles

Vehicle detection is always enabled for every supported model category; clients
need no opt-in flag. The bundled `yolov8n.pt` model uses COCO categories:

- `car` (2)
- `bus` (5)
- `truck` (7)

COCO has no separate `van` category. Vans are eligible when detected in one of
these categories. An explicit `van` label is also accepted if a future model
provides it; class IDs are resolved from the model's names rather than assumed.
Vehicle recognition still depends on the model; accepting these categories does
not guarantee a detection for every van or truck.

All categories use the same area and position ranking in original inference,
the panorama seam pass and batch requests. Model warm-up also includes all
supported categories. This keeps SUVs that YOLO classifies as trucks or buses
when doors or tailgates are open.
People are detected separately only to estimate the operator's direction; they
can never become vehicle candidates. Motorcycles, bicycles and other categories
remain excluded from vehicle selection.

`/health` reports `vehicle_class_ids`. The existing `car_class_ids` field remains
as a compatibility alias with the same expanded list. Vehicle bbox coordinates
retain the same meaning for every supported category.

## Main-Car Priority

Vehicle bbox area is the base of the score. A bounded vertical multiplier uses
the semantic shot type, and an optional operator-direction multiplier prefers
vehicles on the opposite side of the camera from the operator. Confidence only
breaks equal-score ties. All positions are measured in the original panorama,
including circular X coordinates for boxes crossing its seam.

### Shot Type and Vertical Position

Pass the normalized shot type from the capture application using ASCII values.
Camera levels are normalized upstream. The service does not infer the type from
filenames or classify interiors/details from pixels.

| `shot_type` | Meaning | Expected bbox center Y / image height |
|---|---|---:|
| `a` | Exterior, high camera position | 0.65 |
| `b` | Exterior, normal camera position; default | 0.56 |
| `c` | Exterior, low camera position | 0.49 |
| `d` | Exterior with open doors, hood, or trunk | 0.535 |
| `other` | Excluded shot, such as interior or detail | Skip |

`d` is an independent profile, including in per-file `shot_types`; it is never
converted to `b`. The difference is the expected Y center: 0.535 for `d` versus
0.56 for `b`. The Gaussian width (0.035), floor (0.35), area exponent (1), soft Y
weight (1), and operator weight (4) are shared unchanged.

Use `d` for exterior open-panel views and `other` for excluded details or
interiors, based on capture metadata. Unknown values, including the retired
names `high`, `standard`, `low`, `open`, `interior`, and `detail`, return HTTP
422. A filename starting with `d`, `in`, or any other prefix never determines
whether the image is processed or skipped; additional/detail frame indices are
not hardcoded.

For visible bbox area `A`, normalized center `cy/H`, profile center `target_y`,
and `vertical_center_weight = w`, the score starts with:

```text
dy = cy / H - target_y
soft_y = 1 + w * clamp(1 - 2 * abs(dy), 0, 1)
gaussian_y = 0.35 + 0.65 * exp(-0.5 * (dy / vertical_center_sigma) ** 2)
score = A * soft_y * gaussian_y
```

The default `w=1` makes `soft_y` range from 1 to 2. The Gaussian multiplier
ranges from 0.35 to 1: a displaced but large vehicle is no longer suppressed
almost to zero. `vertical_center_sigma=0.035` controls the width of this bounded
preference. There is no vehicle bbox-height bonus.

### Operator Direction

With `operator_prior=true`, the service detects people in the original image
and a half-width rolled image at a separate inference size of 1280 and confidence
threshold 0.25. Person class IDs are resolved from model metadata. The detected
person with the tallest bbox is used as the operator candidate.

The opposite direction is computed on circular X. To retain the calibrated
center/seam capture convention, its nearest anchor (0 or 0.5 of panorama width)
is shifted 25% toward that opposite direction. Vehicle scores receive:

```text
distance = circular_distance(vehicle_center_x / W, inferred_target_x)
operator_multiplier = 1 + 4 * exp(-0.5 * (distance / 0.125) ** 2)
score *= operator_multiplier
```

This multiplier is bounded between 1 and 5. **If no valid person is detected,
it is exactly 1:** selection continues with the same area and shot-type Y
profile, without an operator bonus. A model without a `person` category also
uses this fallback. `operator_prior=false` disables the bonus and skips both
person-detection passes. It does not restore the old Y scoring.

`operator_prior_applied` reports whether an operator direction was available and
used in vehicle scoring. The rule assumes the operator usually stands opposite
the photographed vehicle. The tallest detected person may be a bystander, so the
rule is an orientation cue rather than proof of operator identity.

The earlier symmetric center/seam X bonus remains available through
`horizontal_center_weight`, but defaults to **0**. It is separate from the
operator bonus and was disabled in the validated operator configuration. A
nonzero value applies `1 + horizontal_center_weight * clamp(1 - 4 * dx, 0, 1)`,
where `dx` is circular distance to the nearest center/seam anchor.

Rescoring the same recorded detections with the current crop pipeline selected
the correct vehicle in **99/100 RAW frames with weight 0**, versus **98/100 with
weight 1**. On Santa Fe `b8`, weight 1 promotes a wrong seam detection. Setting
this weight to 0 leaves the separate operator-direction bonus enabled. These
are results on the available captures, not a guarantee for unseen panoramas.

### Additional Vehicle Detection on a Crop (0.1.24)

After the original and optional verified seam passes, a panorama with a valid
operator direction gets one additional vehicle pass on a half-width,
half-height region. X is centered on that direction; Y uses the same shot
profile. A region crossing the seam concatenates the right and left segments.
Vehicle inference uses the request's existing `imgsz`, `conf`, `max_det` and
vehicle classes, so the vehicle occupies more of the model input.

Crop detections are mapped to **original-image pixel coordinates before
scoring**. They compete with the existing winner using the same area, Y and
operator score. The original winner, including a verified seam car, stays in
the pool; exact score/confidence ties keep it. No crop coordinates or internal
scores are added to the response.

The additional pass requires a 2:1 image (one-pixel rounding tolerance) and an
available operator direction. This aspect ratio is an input convention, not a
projection classifier. No person, disabled `operator_prior`, or a different
aspect ratio means no crop. If the first vehicle pass finds nothing, the
existing pipeline does not detect people and therefore cannot try a crop.
An empty or failed crop inference retains the original result; inference
failures are logged. `roll_verify` controls only the vehicle seam pass.

### Migration from 0.1.23

Deploy 0.1.24 with the same weights. No endpoint, multipart field, query
parameter, default, or response schema changes are needed. `status`,
`operator_prior_applied`, and `skip_reason` already exist in 0.1.23 and keep the
same meaning. Only `app_version` and the selected bbox/confidence may change.
`skip_reason` stays absent for exterior results; `image_size` is null only for
an explicit `other` skip. The additional pass is automatic for eligible inputs.

Fresh production inference on all 166 available files reproduced the audited
references exactly. RAW vehicle identity: BMW **48/48**, Santa Fe **28/28**,
Challenger **23/24** (previously **21/24**). Challenger `b06` and `d12` are
recovered; `d06` still has no usable target detection. All 38 `other` files skip
inference. Non-2:1 previews retain their previous boxes (24/28 identities).
Correct identity does not guarantee full coverage of open doors or panels;
see the handoff for the remaining bbox limitations and reproduction commands.

### Skipped and Empty Results

Shots explicitly marked `other` are skipped before image decoding or any YOLO
inference. They return no overlay, even when `draw_output=true`:

```json
{
  "filename": "interior.jpg",
  "image_size": null,
  "app_version": "0.1.24",
  "status": "skipped",
  "skip_reason": "other",
  "bbox_xyxy": null,
  "confidence": null,
  "wraps_x": false,
  "operator_prior_applied": false
}
```

For an exterior with no vehicle detection, `status` is `not_detected`, the bbox
and confidence are null, and the decoded `image_size` remains available. A
selected vehicle has `status=selected`. Existing invalid-file errors are
unchanged for exterior shots.

### Migration from 0.1.20–0.1.22

The paths `/detect` and `/detect-batch`, multipart file fields, and bbox
coordinate convention are unchanged. Before switching a caller:

1. Send `shot_type` values `a`, `b`, `c`, `d`, or `other`. Omission means `b`;
   it does not automatically choose a profile. Use per-file `shot_types` for
   mixed batches. For callers using the former semantic names, migrate `high`
   to `a`, `standard` to `b`, `low` to `c`, `open` to `d`, and
   `interior`/`detail` to `other`; the old names now return HTTP 422.
   Remove any v0.1.22 caller-side conversion of `d` to `b`: open-panel exteriors
   must retain `d` to use the restored Y=0.535 profile. Details remain `other`.
2. Remove old overrides or send `imgsz=1920`,
   `horizontal_center_weight=0`, `vertical_center_sigma=0.035`, and
   `operator_prior=true`. The old explicit `imgsz=1280` or X weight of 1 prevents
   the request from using the validated configuration.
3. Handle `status=skipped` without expecting image dimensions or an overlay.
   Continue to handle `not_detected` and per-file errors. No-person images remain
   eligible for detection and receive no direction bonus.
4. After deployment, verify `/health` reports `app_version: "0.1.24"`.

An exterior request with a known high camera position is:

```bash
curl -X POST "http://localhost:8000/detect?shot_type=a" \
  -F "file=@panorama.jpg"
```

Vehicle inference now defaults to **1920**, while operator inference uses 1280.
A default exterior request can perform up to five inference passes: original
and seam verification for vehicles, original and half-roll for people, and
the additional vehicle crop introduced in 0.1.24.
For 120-megapixel panoramas, use `chunk_size=1` to limit decoded-image memory;
measure latency and memory on the deployment host before sizing capacity.
Returned coordinates always use the uploaded image's pixel dimensions.

Fresh v0.1.23 inference through `app.detect` on raw BMW `963-Pano-58` and
Santa Fe `1085-Pano-43` reproduced all 76 manually reviewed vehicle selections:
**48/48 BMW and 28/28 Santa Fe**, with 25 interior/detail frames skipped as
`other` before inference. The restored `d` profile recovers BMW `d11`, which
regressed when v0.1.22 mapped `d` to `b`. These captures were used to calibrate
the scoring parameters, so the counts are not independent generalization tests.

Fresh v0.1.23 inference also processed all 34 files in
`NArNMYE2yV/previews_desktop`, preserving `b` and `d` as distinct types.
The target was selected in **24/28 full-vehicle views** (14/14 `b`, 10/14 `d`);
remaining misses are `d5`, `d7`, `d9`, and `d14`. In the remaining six previews,
the whole target is absent or only a detail is visible. They were processed
without filename-based exclusions; explicit `other` metadata skips them.

Those files are 1484x636 cropped perspective previews, not full 360-degree
panoramas. Opposite-X and seam assumptions cannot be established from these
previews. One detected "person" was printed on a dealership poster; successful
selection there does not validate operator identification.

At 1280, four BMW frames lacked a usable target detection, which ranking changes
alone could not recover. The two historical captures were used for parameter
selection, not held out as independent tests. Correct vehicle identity does not
guarantee a bbox enclosing every open door, hood, or tailgate. Additional
captures, vans/trucks, no-person scenes, and different bystander arrangements
still require validation.

## Roll Verification Logic

The detection flow is:

1. Skip shots explicitly marked `other` in metadata; keep `d` as its own profile.
2. Run vehicle YOLO on the original exterior image. If enabled, detect people
   in the original and half-rolled panorama to estimate operator direction.
3. Rank vehicle candidates by area, the shot-type Y profile, and the available
   operator bonus. Confidence only breaks exact score ties.
4. If a meaningful vehicle candidate touches a panorama edge and `roll_verify`
   is enabled, detect vehicles in a half-width rolled image.
5. Map rolled vehicle detections back to the original coordinate system.
6. Keep mapped detections only if they become `wraps_x=true` and overlap a
   first-pass edge candidate strongly enough.
7. Compare verified cars with the first-pass winner using the same original
   operator direction, Y profile, and score. A seam car does not automatically
   replace the main car; exact score/confidence ties retain the first selection.
8. For eligible 2:1 panoramas, detect vehicles in the operator-directed crop,
   map its boxes back to the original image, and compare them with that winner.

Operator half-roll detection is independent of `roll_verify`, which controls
vehicle seam verification. This prevents the seam location from splitting the
operator candidate when vehicle verification is disabled.

## Runpod Helper

`findCar.sh` sends one image to a Runpod endpoint, waits for `/ping`, saves the
drawn output image when available, and saves the response JSON. Skipped shots
are reported without treating the absent overlay as an error.

Create `.env` locally:

```bash
RUNPOD_API_KEY=your_token
RUNPOD_BASE_URL=https://your-runpod-endpoint
RUNPOD_CANDIDATE_LIMIT=10
RUNPOD_DRAW_SUGGESTIONS=false
RUNPOD_MAX_DET=300
RUNPOD_IMGSZ=1920
RUNPOD_ROLL_VERIFY=true
RUNPOD_VERTICAL_CENTER_WEIGHT=1.0
RUNPOD_HORIZONTAL_CENTER_WEIGHT=0.0
RUNPOD_VERTICAL_CENTER_SIGMA=0.035
RUNPOD_OPERATOR_PRIOR=true
RUNPOD_SHOT_TYPE=b
RUNPOD_WARMUP_TIMEOUT_SECONDS=180
RUNPOD_POLL_INTERVAL_SECONDS=2
RUNPOD_PING_MAX_TIME_SECONDS=10
```

Run:

```bash
zsh findCar.sh /path/to/image.jpg
```

The helper uses the raw defaults above when the corresponding environment
variables are unset or empty. Explicit environment values override them, so
update any existing `.env` values that still select the old settings. The API's
matching defaults require version 0.1.23; check `/health` to verify the deployed
version. Set `RUNPOD_SHOT_TYPE` to the actual type for each image (`a`, `b`, `c`,
`d`, or `other`). The helper preserves `d` in the request.
Earlier servers may use different defaults or ignore unsupported query parameters.

Or choose an output image path:

```bash
zsh findCar.sh /path/to/image.jpg /path/to/output.jpg
```

The script writes response JSON next to the current working directory by
default. Override with:

```bash
RUNPOD_JSON_OUTPUT_PATH=/path/to/response.json zsh findCar.sh /path/to/image.jpg
```

## Docker

The repo now ships with two container targets:

- `Dockerfile`: CPU-only image for local and team use. Smaller and easier to run anywhere, but inference is CPU-only.
- `Dockerfile.gpu`: NVIDIA/CUDA image for GPU hosts such as Runpod.

Build the default CPU image:

```bash
docker build -t antropov/avt-car-bbox-yolo:local .
```

Run the CPU image:

```bash
docker run --rm -p 8000:8000 antropov/avt-car-bbox-yolo:local
```

The CPU image installs the official PyTorch CPU wheels, which avoids pulling the
Linux CUDA runtime packages into a team-distributable container.

Build the GPU image:

```bash
docker build -f Dockerfile.gpu -t antropov/avt-car-bbox-yolo:gpu-local .
```

Run the GPU image on an NVIDIA host:

```bash
docker run --rm --gpus all -p 8000:8000 antropov/avt-car-bbox-yolo:gpu-local
```

Build a release tag for the default CPU image:

```bash
docker build -t antropov/avt-car-bbox-yolo:0.1.24 .
```

Push:

```bash
docker push antropov/avt-car-bbox-yolo:0.1.24
docker tag antropov/avt-car-bbox-yolo:0.1.24 antropov/avt-car-bbox-yolo:latest
docker push antropov/avt-car-bbox-yolo:latest
```

Both Dockerfiles expose HTTP port `8000`.

## Versioning

The API reports its app version in both `/health` and detection responses:

```json
{
  "app_version": "0.1.24"
}
```

Update `APP_VERSION` in `app.py` when changing API behavior or deployment logic.
