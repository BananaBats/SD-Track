# Inference

Use a short constant-frame-rate video. SD-Track indexes decoded frames from zero and uses the clip's reported FPS for sampling. If the source has variable timing, convert it to a constant frame rate before running inference. The resulting frame IDs refer to the converted clip.

## Python API

After [installation](../README.md#installation), the Python API and the `sdtrack` command use the same [entry point](../sdtrack/live.py).

```python
from sdtrack import track

result = track(
    "examples/ridge/ridge.mp4",
    "Which dog runs in front of the other one?",
    checkpoint="checkpoints/sam3.pt",
    output="outputs/run",
    html=True,
)
print(result["answer"])
for target in result["tracks"]:
    for frame, box in zip(target["frame_ids"], target["bounding_boxes"]):
        print(target["id"], frame, box)
```

Pass `project=` to override `GOOGLE_CLOUD_PROJECT`. The default model is `gemini-3.7-flash` at the global Vertex AI endpoint. Use `model=` or `--model` for another compatible Gemini model. The account needs permission to call the model. See Google's [Application Default Credentials guide](https://cloud.google.com/docs/authentication/provide-credentials-adc).

To compare trackers without repeating model calls, run `from sdtrack import observe` and save `obs = observe(video, question)`. Pass `observations=obs` to `track` in place of the question. You can also pass a path to a saved `observations.json`.

## SAM 2.1

The smaller tracker uses SAM 2.1 Hiera Small. Run the [environment installation](../README.md#installation) through `pip install -r requirements-live.txt` first. You can skip the SAM3 checkpoint. The optional CUDA extension is disabled. SAM 2.1 receives the same anchor prompts and source frames as SAM3.

```bash
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation \
  'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
mkdir -p checkpoints
curl -fL -o checkpoints/sam2.1_hiera_small.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

Replay the shipped plan with fresh GPU tracking. This command skips the language model.

```bash
sdtrack examples/ridge/ridge.mp4 \
  --observations examples/ridge/observations.json \
  --tracker sam2 --checkpoint checkpoints/sam2.1_hiera_small.pt \
  --output outputs/sam2 --render --html
```

## Local inference with Qwen3-VL

For an entirely local run, follow the [SAM 2.1 steps](#sam-21), then install the local backend and download [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) once (about 17 GB). We tested this configuration on a 24 GB RTX 4090. Once the weights are present you can disconnect from the network. Google credentials are unnecessary.

```bash
python -m pip install -e '.[local]'
hf download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir checkpoints/Qwen3-VL-8B-Instruct
sdtrack examples/snowfield/pass.mp4 \
  --question "Which dog runs to the left of the one in blue?" \
  --local-vlm checkpoints/Qwen3-VL-8B-Instruct \
  --tracker sam2 --checkpoint checkpoints/sam2.1_hiera_small.pt \
  --output outputs/local --html --render
```

To use this backend in Python, pass `local_vlm="checkpoints/Qwen3-VL-8B-Instruct"` to `track`. Set `tracker="sam2"` for SAM 2.1 and point `checkpoint` at the corresponding file. Both language models use the same planning stages, frame schedule and fusion. The adapter converts Qwen's native XYXY coordinates to the internal YXYX convention. Predictions may vary across model versions and hardware.

## Split inference between machines

On a machine with Vertex AI access, `python -m pip install -e .` installs the dependencies for planning and sparse localization. This stage needs no GPU.

```bash
sdtrack examples/ridge/ridge.mp4 --question "Which dog runs in front of the other one?" \
  --observe-only --output outputs/plan
```

Copy the unchanged input video and `outputs/plan/observations.json` to the GPU machine. The cached file contains the question and model outputs. It has no credentials or source images.

```bash
sdtrack examples/ridge/ridge.mp4 --observations outputs/plan/observations.json \
  --checkpoint checkpoints/sam3.pt --output outputs/sam3 --render
```

The cache includes a SHA-256 digest of the video. Changing the clip invalidates the cache. To ask a new question, run with `--question` and a separate output directory. The same split also works with a local model.

## Reading the result

In [the example output](../examples/ridge/expected_tracks.json), `frame_ids[i]` and `bounding_boxes[i]` refer to one source frame. Multiply the first and third coordinates by the image width, and the second and fourth by its height. An ID refers to a physical instance within one query. Frame IDs can skip a gap. A question with no identified target has an empty `tracks` list.

The intermediate files use integer-like string keys for IDs and frame indices. Boxes there are `[ymin, xmin, ymax, xmax]` on a 0–1000 scale. Both coordinates and axis order change when exporting the final tracks.

| File | Contents |
| --- | --- |
| `observations.json` | Source digest, frame metadata, model name, answer phrase, target descriptions, visibility intervals, anchors and sparse boxes |
| `dense.json` | Sampled tracker boxes after per-ID visibility gating |
| `tracks.json` | Question, answer, model, tracker, frame metadata and normalized XYXY trajectories |
| `demo.html` | Self-contained comparison viewer with the original video embedded. Treat it as a copy of the input. |
| `overlay.mp4` | Silent H.264 rendering at the reported source FPS |

## Frame selection

A uniformly sampled preview carries up to 192 labels of the form `orig_frame=N`. Its long side is at most 512 pixels. The proxy plays at 6 fps and the planner samples it at 4 fps. A contact sheet shows up to 12 candidate frames with their source indices. Anchor boxes use exact source images.

| Stage | Source sampling |
| --- | --- |
| Anchor candidates | 3 Hz, up to three selected frames |
| Sparse localization | 1 Hz plus selected anchors, at most three images per call |
| Dense tracking | 10 Hz plus sparse samples and all frames within 0.5 s of each visibility boundary |

The planner keeps the smallest subset of proposed anchor frames that covers every target. For ties it favors frames farthest from visibility boundaries. All grids include the first and last frames. At low source rates they use each frame at most once. The dense tracker propagates in both directions. A target's dense boxes are retained inside its visibility intervals with a half-second margin. The sparse branch can still infer the target during occlusion.

GPU and host memory use grow with clip length, resolution and the number of targets. For a long recording, extract the relevant continuous shot first. The planner can confuse similar instances or miss a short appearance. Inspect `observations.json` and compare the two branches in the viewer when a track looks wrong.

## Anchor check

A correct answer can still start a track on the wrong object. The planner and the sparse branch each locate the target at the anchor. When their boxes have IoU below 0.30, live inference can run SAM once more using the sparse box on that same frame. It skips the retry if there are no other observations to check, all of them already match, or the replacement duplicates another target's prompt.

For each affected ID, the pipeline counts how many sparse boxes overlap each candidate track at IoU ≥ 0.30. All anchor frames are excluded from the count. The retry wins only if it matches more observations. Both passes use the same frame schedule and model outputs. The check makes no extra language model requests.

`observations.json` keeps the original prompts. `dense.json` stores the selected tracker predictions. This live inference check does not change the archived experiments or the fusion rule.
