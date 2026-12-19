# Example clips

Run `python3 demo.py` at the repository root and open `outputs/demo.html`. To replay one question, add its name, for example `python3 demo.py --example left`. All saved examples use SAM3 for dense tracking.

| Example | Input | Question |
| --- | --- | --- |
| [`pair`](snowfield/pair/observations.json) | [Snowfield](snowfield/pass.mp4) | Which two dogs are running side by side? |
| [`left`](snowfield/left/observations.json) | [Snowfield](snowfield/pass.mp4) | Which dog runs to the left of the one in blue? |
| [`leader`](trail/leader/observations.json) | [Trail](trail/crossing.mp4) | Who is running in front? |
| [`follower`](trail/follower/observations.json) | [Trail](trail/crossing.mp4) | Who is following the runner in orange? |
| [`race`](race/observations.json) | [Velodrome](race/race.mp4) | Which rider comes into view after the cyclist in blue? |
| [`ridge`](ridge/observations.json) | [Ridge](ridge/ridge.mp4) | Which dog runs in front of the other one? |
| [`remote_control`](remote_control/plan.json) | [Perception Test](remote_control/video_2099.mp4) | Track the launched object or objects. |

## Reading the overlays

Pause the snowfield clip and switch between `pair` and `left`. The second question mentions the white dog to identify the other one. The model returns just the dog in red. IDs start at zero for each question.

In `race`, watch the left edge as the rider in orange enters. The track starts at frame 36 on the handlebar, before the helmet appears. This is an example of an early start when the rider is mostly outside the frame.

In **Compare boxes**, the solid lime outline is the fused result. Long blue dashes mark the dense tracker and short orange dashes mark the sparse estimate. On an accepted sparse frame, the lime and orange boxes coincide. **Video only** hides all predictions.

The standalone examples store the language model's plan and sparse boxes in `observations.json`, sampled tracker boxes in `dense.json` and reference predictions in `expected_tracks.json`. The demo recomputes fusion and checks every box against the reference. [Run the models again](../docs/inference.md) to test a different question or tracker.

## Synthetic footage

We generated four clips with [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) at guidance scale 5. Each started with 121 frames at 24 fps. We upscaled the clips with [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) and removed the first five frames of Snowfield before inference. The [two-dog demo](https://bananabats.github.io/SD-Track/?question=pair#questions) uses the same 116 frames and predictions as `pair`. For the single-dog questions, the site shows frames 5–120 of the [original run](https://github.com/BananaBats/SD-Track/tree/982fa05a28b0d7abc804b686e9f7efcde8d293b9/examples/snowfield). The local `left` example uses the shorter clip, so its predictions can differ.

| Clip | Generated | Input | Seed | Steps |
| --- | --- | --- | ---: | ---: |
| Snowfield | 1024 × 576 | 1920 × 1080 | 43712 | 40 |
| Trail | 1024 × 576 | 1920 × 1080 | 1223 | 40 |
| Velodrome | 1024 × 576 | 1920 × 1080 | 3442 | 44 |
| Ridge | 960 × 544 | 1920 × 1088 | 841503 | 40 |

We used the [SeedVR2 3B weights](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) with the [video upscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tree/f7362118d67db1045f4374428a0f5c814c7d0b7a) in 17-frame batches with five frames of overlap, seed 42 and LAB color correction. We removed the four prepended frames and kept the original frame rate. Super-resolution can introduce synthetic detail.

[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) answered the questions, selected anchors and predicted sparse boxes. We ran it and [SAM3](https://github.com/facebookresearch/sam3/tree/f1647e8d0c1d280991f4d1b7d974c2704537fe66) on an RTX 4090. The [README video](../assets/sd-track-hd.mp4) pauses at frame 55 of Snowfield and frame 60 of Trail to show how the selected objects change with the question. The synthetic examples have no ground-truth annotations.

## Perception Test

The remote control example is validation clip `video_2099`, grounded question 5, from Pătrăucean et al., [Perception Test](https://github.com/google-deepmind/perception_test) (2023). The video, question and validation annotations are © 2022 DeepMind Technologies Limited, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [preview](remote_control/preview.jpg) crops frames and overlays predictions and annotations. The viewer draws predictions over the original clip. The [validation cache](../reproduction/data/val200.json.gz) contains selected annotation fields and model outputs. This example retains the archived Gemini 3.7 Flash and SAM3 data format and frame schedule. Use the [reproduction protocol](../reproduction/PROTOCOL.md) for the reported results.
