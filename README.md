# SD-Track project page

[Website](https://bananabats.github.io/SD-Track/) · <a href="https://arxiv.org/abs/2611.40386"><picture><source media="(prefers-color-scheme: dark)" srcset="media/arxiv-white.svg"><img src="media/arxiv.svg" height="17" align="absmiddle" alt=""></picture> arXiv</a> · [Inference and reproduction](https://github.com/BananaBats/SD-Track/tree/main)

GitHub Pages serves the root of this branch. Open `index.html` locally to preview the page. The viewer runs entirely in the browser and reads saved predictions. To process a new video, follow the [inference instructions](https://github.com/BananaBats/SD-Track#inference).

## Film

[Download the 1080p film](media/sd-track.mp4) and its [tracking boxes](data/tracks.json). The film runs at 24 fps. Frame indices start at zero. For each frame, `question` selects an entry in the scene’s `questions` array and `boxes` maps each instance ID to `[xmin, ymin, xmax, ymax]` in 1920 × 1080 pixels. Scale both axes by 2/3 for the 720p copy. IDs start over with each question.

`source_frame` refers to the frame in the displayed source clip. For Snowfield, add `question_inputs[question].start` to recover the frame in the corresponding model input. The single-dog run used the original clip, and the two-dog run used the 116-frame excerpt. The edit pauses at selected frames while the question changes. The boxes include the crop and zoom transforms used in the film. The focus effect uses SAM3 masks on the held frames. The dots in the surfing shot mark earlier box centers. The [credits](https://bananabats.github.io/SD-Track/#credits) link to the original footage.

## Interactive figures

- [Question-guided tracking](data/questions.js) stores the Qwen3-VL-8B-Instruct and SAM3 predictions in playback order. Add `question.input.start` when present, or the clip’s `start` otherwise, to recover the corresponding input index. The snowfield and trail videos are synthetic.
- [Tracking through occlusion](data/figures.js) uses the [released validation predictions](https://github.com/BananaBats/SD-Track/blob/main/reproduction/data/val200.json.gz) for Perception Test clips 10871 and 2099. A null entry means there is no prediction or annotation at that frame. The first example shows predicted instance 2 and annotated cup 4.
- Both viewers use normalized XYXY coordinates. The comparison uses coordinates relative to the crop recorded as `[x, y, width, height]` in source pixels.

The Perception Test footage and annotations are © 2022 DeepMind Technologies Limited, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figures show cropped frames with additional overlays. [Google Sans](fonts/googlesans-OFL.txt) and [Noto Sans](fonts/notosans-OFL.txt) use the SIL Open Font License.

The title block and chapter navigation take inspiration from [VGGT](https://vgg-t.github.io/) and [D4RT](https://d4rt-paper.github.io/).
