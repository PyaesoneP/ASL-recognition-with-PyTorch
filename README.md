# Fingerspelling reader

Hold up a letter of the American Sign Language alphabet and the page writes it down. Your browser finds the hand, a small PyTorch-trained network names the letter, and letters you hold steady are added to a sentence.

![The web app: camera panel, a large recognised letter H, an A to Z strip and the sentence HELLO H](docs/images/app.webp)

<sub>Layout shown with a sample letter; no camera was connected.</sub>

It reads single letters from one hand. J and Z are signed with movement, so a system that looks at one picture at a time cannot read them properly. It is not a sign language translator.

## Run it

The repo stores model weights with Git LFS, so run `git lfs pull` after cloning.

**Web app**, with Docker:

```bash
docker compose up -d            # http://localhost
docker compose down
```

**Desktop viewer**, with a webcam and Python:

```bash
pip install -r requirements.txt
python src/inference/__init__.py            # add --simple to skip hand detection
```

| Key | Web app | Desktop viewer |
| --- | --- | --- |
| Space | Add a space | Add a space |
| Backspace | Delete the last letter | Delete the last letter |
| C | Clear | Clear |
| S, R, Q | | Screenshot, reset, quit |

## How well does it work?

The model in the app is MobileNetV2, 2.26M parameters. It scores **99.54%** on 1,739 test images, and **that figure is too optimistic**. The images are frames from the same recordings used for training, so most test images have a near twin the model has already seen.

The training script now keeps recordings' neighbouring frames apart, but the model has not been retrained with it, so there is no fairer number yet. Expect a lower one, and lower still for hands, rooms and lighting it has never seen. [RESULTS.md](RESULTS.md) has the full account, a comparison of four networks, and latency.

## How it works

```
camera → find the hand → crop → name the letter → steady it over a few frames → sentence
└────────── browser ─────────┘ └──────────────────── server ─────────────────────────┘
```

MediaPipe finds the hand in the browser, and only the cropped hand is sent to the server. ONNX Runtime names the letter. The same crop is used in training, so the model sees what it was trained on.

Locally, Docker Compose runs nginx in front of the API. On Render (`render.yaml`) one container serves both.

## Train it

```bash
# Once: the hand detector used for cropping
mkdir -p outputs/mp && curl -sSL -o outputs/mp/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python src/scripts/capture_asl_images.py    # optional: add your own hands
python crop_dataset.py                      # crop to the hand
python train_and_export.py                  # train and export to ONNX
python benchmark.py                         # measure it
```

The best improvement would be a test set of people who are not in the training images.

## Settings

All of these are environment variables. Defaults live in `src/config/settings.py` and `api/`.

| Variable | Default | |
| --- | --- | --- |
| `CONFIDENCE_THRESHOLD` | 0.5 | How sure it must be to write a letter |
| `STABILITY_FRAMES` | 6 | Frames a letter must be held |
| `SMOOTHING_WINDOW` | 3 | Frames in each majority vote |
| `MODEL_TYPE` | `mobilenet_v2` | Also `resnet50`, `efficientnet_b0` or the custom CNN, once trained |
| `MODEL_PATH` | `outputs/models/best_mobilenet_v2.onnx` | The model the API loads |
| `ALLOWED_ORIGINS` | `*` | Comma-separated list of sites allowed to call the API |
| `MAX_SESSIONS` | 512 | Sentences kept in memory at once |
| `MAX_IMAGE_BYTES` | 6 MB | Largest image accepted |
| `MAX_IMAGE_PIXELS` | 4096² | Largest dimensions accepted |

## More

- Tests: `pytest`
- `generate_models.py` writes untrained, random weights for testing Docker. Do not run it over the real model.
- [API endpoints](docs/AGENTS.md)
- Design notes: [goals](docs/architectural_characteristics.md), [components](docs/logical_components.md), [decisions](docs/architectural_decisions.md), [style](docs/architectural_style.md)
- [The training notebook](notebooks/) and [LICENSE](LICENSE) (MIT)
