# SD-Track

**Sparse-to-Dense Amodal Fusion for Question-Guided Tracking**<br>
Minseon Park, Changwoo Jeon, Jian Kim, Inhong Paek, Jaeyun Shin, Jong Chul Ye

<a href="https://arxiv.org/abs/2611.40386"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/arxiv-white.svg"><img src="assets/arxiv.svg" height="17" align="absmiddle" alt=""></picture> arXiv</a> · [Project page](https://bananabats.github.io/SD-Track/) · [Demo](#try-the-demo) · [Installation](#installation) · [Inference](#inference) · [Reproduction](#reproduce-the-paper)

Ask *“Which dog runs to the left of the one in blue?”* and SD-Track follows the dog in red. Ask for both dogs and it returns two tracks, each with an ID and a box for every tracked frame.

[![Two dogs run through the snow, then two runners cross a hillside. The tracking boxes change when the question changes.](assets/sd-track.webp)](assets/sd-track-hd.mp4)

[HD video](assets/sd-track-hd.mp4) · [Clips and predictions](examples/README.md) · Synthetic footage tracked with Qwen3-VL and SAM3

## Try the demo

The offline demo recomputes tracks from saved model observations. It runs on a CPU with Python 3.8 or later and the standard library.

```bash
git clone --depth 1 https://github.com/BananaBats/SD-Track.git
cd SD-Track
python3 demo.py
```

Open **`outputs/demo.html`** in a browser. Pause with **Space**, then switch between the first two questions. The frame stays fixed while the selected dogs change. Choose **Compare boxes** and press **←** or **→** to step between sparse observations. Press **F** for full screen in supported browsers. The HTML file includes the videos and works offline.

To open just one example, run `python3 demo.py --example remote_control` and open `outputs/remote_control/demo.html`.

## Installation

For new videos, use Linux x86-64, Python 3.12, Git and an NVIDIA GPU with bfloat16 support and a CUDA 12.8-compatible driver. Install FFmpeg with libx264 for `--render`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-live.txt
```

The default tracker uses Meta's [SAM3 checkpoint](https://huggingface.co/facebook/sam3). Request access there and save the original `sam3.pt` in `checkpoints/`. The smaller [SAM 2.1 checkpoint](docs/inference.md#sam-21) is available for direct download.

Gemini inference sends a labeled video preview and selected source images to Vertex AI and incurs API charges. Use a project with the Vertex AI API enabled and access to [Gemini 3.7 Flash](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-3-7-flash). To keep frames on your machine, see [local inference with Qwen3-VL](docs/inference.md#local-inference-with-qwen3-vl).

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-project-id"
```

## Inference

Run a new question with Gemini and SAM3.

```bash
sdtrack examples/trail/crossing.mp4 \
  --question "Who is running in front?" \
  --checkpoint checkpoints/sam3.pt \
  --output outputs/run --render --html
```

Replace the video and question together to run your own clip. People, body parts and objects use the same planner and [frame schedule](sdtrack/sampling.py). You can also [run both models locally](docs/inference.md#local-inference-with-qwen3-vl) or [replay a saved plan on a GPU](docs/inference.md#sam-21).

- `tracks.json` gives the answer, instance IDs and normalized `[xmin, ymin, xmax, ymax]` boxes. Each box pairs with the zero-based source index at the same position in `frame_ids`.
- `overlay.mp4` and `demo.html` are optional previews. Use an H.264 MP4 for the browser viewer.
- `observations.json` holds the shared plan and sparse predictions. Reuse it with `--observations` to skip the language model. `dense.json` holds the tracker's sampled boxes.

[Python API, two-machine inference and output format](docs/inference.md)

## How it works

The [planner](sdtrack/planning.py) checks the answer against the clip and selects visible anchors for each instance. Once per second and at the anchors, the [language model](sdtrack/sparse.py) estimates the target's full extent, including parts hidden behind other objects. [SAM](sdtrack/tracking.py) follows each target forward and backward. Live inference [checks conflicting anchor boxes](docs/inference.md#anchor-check) against observations from other frames.

[Fusion](sdtrack/fusion.py) uses pairs with matching IDs and IoU ≥ 0.30 to estimate corner offsets. It interpolates the offsets along each dense track and keeps sparse observations where a dense box is missing. A gap stays empty if its endpoints overlap too little.

<details>
<summary>What changes when a hand covers the remote control?</summary>

In frame 315 of this Perception Test clip, SAM3 returns a 42-pixel-wide box around the visible buttons. The nearest sparse boxes come from frames 300 and 330. Interpolating the two corrections extends the box under the fingers to about 99 pixels. The dashed blue boxes mark annotated frames.

![Sparse Gemini, dense SAM3 and fused SD-Track boxes on five frames of a partly hidden remote control.](examples/remote_control/preview.jpg)

</details>

## Reproduce the paper

The [reproduction package](reproduction/PROTOCOL.md) preserves the original benchmark prompts, frame schedules and evaluators. Live inference has one [time-based schedule](sdtrack/sampling.py) for all inputs. The scores below use the archived predictions.

```bash
python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r reproduction/benchmarks/requirements-core.txt
.venv-eval/bin/python -m reproduction.replay --output-dir outputs/val200
```

| Perception Test development subset | HOTA |
| --- | ---: |
| Dense SAM3 | 66.861 |
| Sparse Gemini with linear interpolation | 65.611 |
| SD-Track | **71.802** |
| SD-Track without positive box-size correction | 69.170 |
| Direct Gemini | 72.550 |

The CPU replay checks 183,035 fused boxes from [200 questions](reproduction/data/perception_val200.tsv) across 190 videos. It also checks the threshold sweep and the held-out-frame analysis.

## Citation

```bibtex
@article{park2026sdtrack,
  title   = {{SD-Track}: Sparse-to-Dense Amodal Fusion for Question-Guided Tracking},
  author  = {Park, Minseon and Jeon, Changwoo and Kim, Jian and Paek, Inhong and Shin, Jaeyun and Ye, Jong Chul},
  journal = {arXiv preprint arXiv:2611.40386},
  year    = {2026}
}
```

The Perception Test clip, question and validation annotations are © 2022 DeepMind Technologies Limited, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Attribution and modifications](examples/README.md)
