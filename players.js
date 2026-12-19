"use strict";

const byId = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const svgNS = "http://www.w3.org/2000/svg";

function remember(section, values) {
  if (location.protocol === "file:") return;
  for (const [key, value] of Object.entries(values)) params.set(key, value);
  history.replaceState(null, "", "?" + params + "#" + section);
}

function selectButton(group, selected) {
  for (const button of group.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === selected));
  }
}

function outline(view, coords, color, thickness, dash = "") {
  if (!coords) return;
  const { width, height } = view.viewBox.baseVal;
  const [x, y, r, b] = coords;
  const rect = document.createElementNS(svgNS, "rect");
  const attrs = {
    x: x * width, y: y * height, width: (r - x) * width, height: (b - y) * height,
    stroke: color, fill: "none", "stroke-width": thickness, "stroke-linejoin": "round"
  };
  if (dash) attrs["stroke-dasharray"] = dash;
  for (const [name, value] of Object.entries(attrs)) rect.setAttribute(name, value);
  view.append(rect);
}

function stamp(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

class Player {
  constructor(id, onFrame) {
    this.root = byId(id);
    const find = sel => this.root.querySelector(sel);
    this.video = find("video");
    this.playButton = find(".play");
    this.fullButton = find(".expand");
    this.range = find("input");
    this.label = find(".clock");
    this.error = find(".error");
    this.onFrame = onFrame;
    this.scrubbing = false;
    this.resume = false;
    this.index = 0;
    this.video.controls = false;
    find(".controls").hidden = false;
    this.playButton.onclick = () => this.toggle();
    this.video.onclick = () => {
      this.root.focus({ preventScroll: true });
      this.toggle();
    };
    this.root.tabIndex = -1;
    this.fullButton.onclick = () => this.fullScreen();
    this.root.onkeydown = e => this.key(e);
    this.root.querySelectorAll("[data-step]").forEach(btn => {
      btn.onclick = () => this.step(Number(btn.dataset.step));
    });
    this.range.addEventListener("pointerdown", () => {
      this.scrubbing = true;
      this.resume = !this.video.paused;
      this.video.pause();
    });
    const finish = () => {
      if (!this.scrubbing) return;
      this.scrubbing = false;
      if (this.resume) this.play();
    };
    window.addEventListener("pointerup", finish);
    window.addEventListener("pointercancel", finish);
    this.range.onchange = finish;
    this.range.oninput = () => {
      const n = this.range.valueAsNumber;
      this.seek(this.clip ? (n + 0.08) / this.clip.fps : n);
    };
    this.video.onplay = () => {
      if (this.video.paused) return;
      document.querySelectorAll(".player video").forEach(v => {
        if (v !== this.video) v.pause();
      });
      this.updateButton();
      this.tick();
    };
    this.video.onpause = () => {
      if (!this.video.paused) return;
      this.cancelFrame();
      this.updateButton();
      this.refresh(this.video.currentTime);
    };
    this.video.onended = () => {
      this.updateButton();
      this.refresh(this.video.duration);
    };
    this.video.onloadedmetadata = () => {
      if (this.queuedTime != null) {
        const t = this.queuedTime;
        this.queuedTime = null;
        this.seek(t);
      } else {
        this.refresh(this.video.currentTime);
      }
    };
    this.video.onseeked = () => this.refresh(this.video.currentTime);
    this.video.onerror = () => { this.error.hidden = false; };
    document.addEventListener("fullscreenchange", () => this.updateButton());
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.video.pause();
    });
  }

  updateButton() {
    const icon = (button, key, label, shortcut) => {
      button.querySelector("use").setAttribute("href", "#i-" + key);
      button.setAttribute("aria-label", label);
      button.title = label + " (" + shortcut + ")";
    };
    if (this.video.ended) icon(this.playButton, "replay", "Replay", "Space");
    else if (this.video.paused) icon(this.playButton, "play", "Play", "Space");
    else icon(this.playButton, "pause", "Pause", "Space");
    const expanded = document.fullscreenElement === this.root || this.root.classList.contains("expanded");
    icon(this.fullButton, expanded ? "exit" : "full", expanded ? "Exit full screen" : "Enter full screen", "F");
  }

  async fullScreen() {
    if (this.root.classList.contains("expanded")) {
      this.root.classList.remove("expanded");
      this.fullButton.focus({ preventScroll: true });
    } else if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      try {
        await this.root.requestFullscreen();
      } catch {
        // iPhone's native video mode cannot carry an SVG overlay.
        this.root.classList.add("expanded");
        this.fullButton.focus({ preventScroll: true });
      }
    }
    this.updateButton();
  }

  async play() {
    try {
      await this.video.play();
    } catch (error) {
      if (error.name !== "AbortError") this.updateButton();
    }
  }

  toggle() {
    if (this.video.paused) this.play();
    else this.video.pause();
  }

  key(event) {
    if (event.metaKey || event.altKey || event.ctrlKey) return;
    const k = event.key;
    if (k === " " && !event.target.closest("button")) this.toggle();
    else if (k.toLowerCase() === "f") this.fullScreen();
    else if (k === "Escape" && this.root.classList.contains("expanded")) this.fullScreen();
    else if (k === "ArrowLeft" || k === "ArrowRight") {
      const direction = k === "ArrowRight" ? 1 : -1;
      if (this.clip) this.step(direction);
      else this.seek(this.video.currentTime + direction * 2);
    } else return;
    event.preventDefault();
  }

  step(direction) {
    const from = this.index;
    this.video.pause();
    const frame = Math.min(this.clip.count - 1, Math.max(0, from + direction));
    this.seek((frame + 0.08) / this.clip.fps);
  }

  seek(time) {
    const video = this.video;
    if (!video.readyState) {
      this.queuedTime = time;
      if (!video.networkState || video.preload === "none") {
        video.preload = "auto";
        video.load();
      }
      return;
    }
    const t = Math.max(0, Math.min(video.duration, time));
    this.cancelFrame();
    video.currentTime = t;
    this.tick();
    this.refresh(t);
  }

  cancelFrame() {
    if (!this.pending) return;
    if (this.video.cancelVideoFrameCallback) this.video.cancelVideoFrameCallback(this.frameToken);
    else cancelAnimationFrame(this.frameToken);
    this.pending = false;
  }

  tick() {
    const v = this.video;
    if (this.pending || v.paused) return;
    this.pending = true;
    const draw = (_, meta) => {
      this.pending = false;
      if (v.paused) return;
      if (!v.seeking) {
        // A frame queued before a seek can arrive after the new time has committed.
        const recent = meta && Math.abs(meta.mediaTime - v.currentTime) < 0.1;
        this.refresh(this.clip && recent ? meta.mediaTime : v.currentTime);
      }
      this.tick();
    };
    if (v.requestVideoFrameCallback) this.frameToken = v.requestVideoFrameCallback(draw);
    else this.frameToken = requestAnimationFrame(draw);
  }

  refresh(t) {
    let current, last, label;
    if (this.clip) {
      current = Math.floor(t * this.clip.fps + 0.001);
      last = this.clip.count - 1;
      this.index = Math.min(last, Math.max(0, current));
      current = this.index;
      label = "Frame " + (this.clip.start + current);
    } else {
      current = t;
      last = this.video.duration || Number(this.range.max);
      label = stamp(t) + " / " + stamp(last);
    }
    if (!this.scrubbing) {
      this.range.max = last;
      this.range.value = current;
    }
    this.range.style.setProperty("--progress", (100 * current / last) + "%");
    if (this.label.textContent !== label) {
      this.label.textContent = label;
      this.range.setAttribute("aria-valuetext", label);
    }
    this.onFrame(current);
  }
}

const chapters = Array.from(byId("chapters").querySelectorAll("button"));
let currentScene;
const reel = new Player("reel", t => {
  const next = chapters.filter(btn => Number(btn.dataset.time) <= t + 0.001).pop() || chapters[0];
  if (next !== currentScene) {
    currentScene = next;
    selectButton(byId("chapters"), next);
  }
});
function jump(btn, play) {
  // Aim inside the first 24 fps frame to avoid media-timescale rounding at a cut.
  reel.seek(Number(btn.dataset.time) + 0.012);
  if (play) reel.play();
}
for (const btn of chapters) {
  btn.onclick = () => {
    jump(btn, true);
    remember("demo", {scene: btn.dataset.key});
  };
}
const startScene = chapters.find(btn => btn.dataset.key === params.get("scene"));
const saveData = navigator.connection?.saveData;
const playOnLoad = !reduceMotion.matches && !saveData && (!location.hash || ["#top", "#demo"].includes(location.hash));
reel.video.muted = true;
if (startScene) jump(startScene, playOnLoad);
else if (playOnLoad) reel.play();
else reel.video.preload = "metadata";

const view = byId("example").querySelector("svg.boxes");
const picture = view.parentElement;
const answer = byId("answer");
const prompts = byId("prompts");
const previewIndex = clip => (clip.previewFrame ?? 60) - clip.start;
let currentQuestion;
const clipPlayer = new Player("example", frame => {
  if (frame !== previewIndex(clipPlayer.clip) && picture.style.background) {
    picture.style.removeProperty("background");
  }
  view.replaceChildren();
  currentQuestion?.tracks.forEach((track, i) => {
    const coordinates = track.boxes[frame];
    outline(view, coordinates, "#14191eca", 11);
    outline(view, coordinates, i ? "#f7f9ff" : "#ffc13e", 6);
  });
});

function chooseQuestion(question, button) {
  currentQuestion = question;
  selectButton(prompts, button);
  const response = question.answer;
  answer.textContent = response.charAt(0).toUpperCase() + response.slice(1) + ".";
  clipPlayer.onFrame(clipPlayer.index);
}

function chooseClip(clip, requested) {
  const group = byId("clip-switch");
  const selected = Array.from(group.children).find(btn => btn.dataset.key === clip.slug);
  selectButton(group, selected);
  const v = clipPlayer.video;
  const playing = !v.paused;
  v.pause();
  clipPlayer.cancelFrame();
  clipPlayer.clip = clip;
  clipPlayer.index = previewIndex(clip);
  const time = (clipPlayer.index + 0.08) / clip.fps;
  clipPlayer.queuedTime = time;
  clipPlayer.error.hidden = true;
  v.poster = "media/" + clip.slug + ".webp";
  // WebKit can clear the poster before the first decoded frame reaches the screen.
  // Keep the same source frame behind the video until the playhead moves.
  picture.style.background = `url("${v.poster}") center / contain no-repeat`;
  v.src = "media/" + clip.slug + ".mp4";
  clipPlayer.error.querySelector("a").href = v.getAttribute("src");
  prompts.replaceChildren();
  const choice = clip.questions.find(q => q.key === requested) || clip.questions[0];
  clip.questions.forEach(q => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = q.question;
    b.onclick = () => {
      chooseQuestion(q, b);
      remember("questions", {question: q.key});
    };
    prompts.append(b);
    if (choice === q) chooseQuestion(q, b);
    else b.setAttribute("aria-pressed", "false");
  });
  clipPlayer.refresh(time);
  if (playing) clipPlayer.play();
  else if (v.preload !== "none") v.load();
}
const initialQuestion = params.get("question");
chooseClip(questions.find(c => c.questions.some(q => q.key === initialQuestion)) || questions.find(c => c.slug === "trail"), initialQuestion);
for (const button of byId("clip-switch").children) {
  button.onclick = () => {
    const next = questions.find(c => c.slug === button.dataset.key);
    if (next === clipPlayer.clip) return;
    chooseClip(next);
    remember("questions", {question: currentQuestion.key});
  };
}
if ("IntersectionObserver" in window) {
  const prefetch = new IntersectionObserver(entries => {
    if (!entries[0].isIntersecting) return;
    prefetch.disconnect();
    if (saveData) return;
    for (const clip of questions) {
      if (clip !== clipPlayer.clip) new Image().src = "media/" + clip.slug + ".webp";
    }
    if (clipPlayer.video.readyState === 0) {
      clipPlayer.video.preload = "auto";
      clipPlayer.video.load();
    }
  }, {rootMargin: "250px"});
  prefetch.observe(clipPlayer.root);
  const visibility = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (!e.isIntersecting && !e.target.paused && !document.fullscreenElement) e.target.pause();
    });
  });
  visibility.observe(reel.video);
  visibility.observe(clipPlayer.video);
}
