# AVT Car Bounding Box YOLO API

FastAPI service for detecting the main vehicle bounding box in photos of cars,
vans and trucks, with defaults tuned for raw exterior 360-degree panoramas.
The service uses YOLO for vehicle detection, ranks candidates by visible area
with vertical-center and horizontal center/seam priorities, and includes a
roll-verification pass for cars split across the left/right edge of an
equirectangular projection.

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
normal edge-case expectations.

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
  "app_version": "0.1.20",
  "model": "yolov8n.pt",
  "vehicle_class_ids": [2, 5, 7],
  "car_class_ids": [2, 5, 7]
}
```

### `POST /detect`

Detect the main vehicle in one uploaded image.

Example:

```bash
curl -X POST "http://localhost:8000/detect?roll_verify=true&draw_output=false" \
  -F "file=@examples/a01.jpg"
```

Useful query parameters:

```text
conf                    YOLO confidence threshold, default 0.25
imgsz                   YOLO inference image size, default 1280
max_det                 Max raw detections, default 300
candidate_limit         Max suggestion boxes to draw, default 10
draw_output             Include base64 JPEG with selected bbox, default false
draw_suggestions        Draw candidate boxes when draw_output=true, default false
roll_verify             Enable panorama seam verification, default true
vertical_center_weight  Vertical-center bonus strength, default 1.0, range 0..4
horizontal_center_weight  Center/seam X bonus, default 1.0, range 0..4
vertical_center_sigma   Gaussian Y prior width, default 0.035, range 0.01..0.5
```

Response:

```json
{
  "filename": "b04.jpg",
  "image_size": {
    "w": 6080,
    "h": 3040
  },
  "app_version": "0.1.20",
  "bbox_xyxy": [
    5503.612548828125,
    1325.8834228515625,
    850.34619140625,
    2058.998291015625
  ],
  "confidence": 0.8547395467758179,
  "wraps_x": true
}
```

If `draw_output=true`, the response also includes:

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

Invalid files return per-file error items while valid files continue through
detection.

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
People, motorcycles, bicycles and other categories remain excluded.

`/health` reports `vehicle_class_ids`. The existing `car_class_ids` field remains
as a compatibility alias with the same expanded list. Detection response fields
and coordinates are unchanged.

## Main-Car Priority

By default, candidates are ranked using visible bbox area, preference for the
vertical midpoint, and a bonus near the horizontal midpoint or panorama seam.
These defaults target raw exterior panoramas whose subject is expected near
those positions. All passes use the same settings.

For image height `H`, clamped bbox center `cy`, visible bbox area `A`, and
`vertical_center_weight = w`, the base score is:

```text
vertical_center_bonus = 1 - abs(2 * cy / H - 1)
score = A * (1 + w * vertical_center_bonus)
```

The bonus ranges from 0 at the top/bottom to 1 at half the image height. At the
default weight of `1`, this base-score multiplier ranges from 1x to 2x. The
additional position multipliers below can change the resulting ranking further.
Confidence only breaks equal-score ties.

For example, a centered car with an area of 100,000 pixels has a base score of
200,000. A larger foreground car with an area of 120,000 pixels and
`cy = 0.75 * H` scores 180,000 before the additional position multipliers are applied.

Both `/detect` and `/detect-batch` accept `vertical_center_weight` (0 through 4).
Set it to `0` to disable this base-score bonus, or raise it to strengthen the
preference for mid-height cars. The horizontal and Gaussian vertical priorities
are controlled separately. This parameter applies equally to original and
verified seam detections.

This is a geometric heuristic, not identification of a particular vehicle.
The default weight is a starting point; tune it against labeled crowded-parking
photos, especially when the camera is tilted. The embedded Runpod fixtures
verify seam geometry, but contain only selected bboxes, not competing detections;
they do not measure selection accuracy on crowded parking lots.

### Raw-Panorama Defaults

Version 0.1.20 enables the raw-panorama settings by default on both detection
endpoints: `imgsz=1280`, `horizontal_center_weight=1`, and
`vertical_center_sigma=0.035`. These controls were introduced as opt-in settings
in version 0.1.19. Callers no longer need to send these three query parameters;
explicit query values still override the defaults.

- `horizontal_center_weight` adds a bounded bonus near the image midpoint and
  the horizontal seam. Its default of `1` gives up to a 2x multiplier. Set it to
  `0` to disable horizontal-position weighting.
- `vertical_center_sigma` adds a Gaussian preference around half the image
  height. Its default of `0.035` is a fraction of image height. Smaller values
  penalize vertical offsets more strongly than the original bounded bonus.
  Omitting the parameter uses `0.035`; it does not disable the Gaussian prior.

The complete score uses the original score above and the circular bbox center
`cx` (including wrapped boxes):

```text
u = (cx / W) % 1
dx = min(u, abs(u - 0.5), 1 - u)
x_bonus = clamp(1 - 4 * dx, 0, 1)
score *= 1 + horizontal_center_weight * x_bonus
score *= exp(-0.5 * ((cy / H - 0.5) / vertical_center_sigma) ** 2)
```

Both original and verified seam candidates use these same controls. Verified
seam candidates are scored after mapping back to original image coordinates.
There is no bbox-height bonus. X weighting preserves half-turn symmetry, but
does not preserve arbitrary horizontal rotation. It cannot distinguish a target
at the seam from a competing vehicle exactly at the midpoint by position alone.

The default request for a raw exterior panorama is:

```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@panorama.jpg"
```

Check `/health` for `app_version: "0.1.20"` after deployment. Existing clients
that explicitly send the old values must update or remove those overrides to
use the new defaults. The routes, multipart file fields and response coordinates
are unchanged; `imgsz` controls inference resolution, while returned bboxes
remain in the uploaded image's pixel coordinates.

On the Santa Fe capture `1085-Pano-43`, these settings selected the intended
vehicle in all 28 exterior views, compared with 12/28 using the previous defaults
(`imgsz=640`, no X bonus or Gaussian Y prior). The capture includes 43 raw
15520x7760 images: 28 exterior views, six detail views,
and nine interiors. All 43 were exercised; the accuracy count covers exterior
target selection only. Open tailgates/panels can still extend outside the bbox.
At `imgsz=640`, four exterior images had no usable target detection, which a
ranking change alone cannot recover. The X bonus alone reduced selection to
11/28; the combined Y prior and higher inference size were necessary.

These parameters were calibrated and checked on this one raw capture, not on
an independent validation set. Their accuracy on additional raw captures,
including actual vans and trucks, remains to be measured. They regressed two
previously correct Santa Fe desktop-preview selections and are not calibrated
for previews, tilted panoramas, interiors or detail views. For the 120-megapixel
inputs, use `chunk_size=1` on `/detect-batch` to limit decoded-image memory usage;
single and batch calls use the same scoring.

## Roll Verification Logic

The detection flow is:

1. Run YOLO on the original image.
2. Rank car candidates by area with the vertical and horizontal position
   priorities. Confidence only breaks exact score ties.
3. If a meaningful candidate touches the left or right panorama edge, roll the
   image horizontally by half its width.
4. Run YOLO on the rolled image.
5. Map rolled detections back into the original coordinate system.
6. Keep mapped detections only if they become `wraps_x=true` and overlap a
   first-pass edge candidate strongly enough.
7. Compare verified cars with the first-pass winner using the same priority
   score and confidence tie-breaker. A seam car does not automatically replace
   the main car; exact score/confidence ties retain the first-pass selection.

This handles cases where YOLO sees only one side of a car at the panorama seam,
then sees the full car after the half-roll.

## Runpod Helper

`findCar.sh` sends one image to a Runpod endpoint, waits for `/ping`, saves the
drawn output image, and saves the response JSON.

Create `.env` locally:

```bash
RUNPOD_API_KEY=your_token
RUNPOD_BASE_URL=https://your-runpod-endpoint
RUNPOD_CANDIDATE_LIMIT=10
RUNPOD_DRAW_SUGGESTIONS=false
RUNPOD_MAX_DET=300
RUNPOD_IMGSZ=1280
RUNPOD_ROLL_VERIFY=true
RUNPOD_VERTICAL_CENTER_WEIGHT=1.0
RUNPOD_HORIZONTAL_CENTER_WEIGHT=1.0
RUNPOD_VERTICAL_CENTER_SIGMA=0.035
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
matching defaults require version 0.1.20; check `/health` to verify the deployed
version. Earlier servers may use different defaults or ignore unsupported query
parameters.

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
docker build -t antropov/avt-car-bbox-yolo:0.1.20 .
```

Push:

```bash
docker push antropov/avt-car-bbox-yolo:0.1.20
docker tag antropov/avt-car-bbox-yolo:0.1.20 antropov/avt-car-bbox-yolo:latest
docker push antropov/avt-car-bbox-yolo:latest
```

Both Dockerfiles expose HTTP port `8000`.

## Versioning

The API reports its app version in both `/health` and detection responses:

```json
{
  "app_version": "0.1.20"
}
```

Update `APP_VERSION` in `app.py` when changing API behavior or deployment logic.
