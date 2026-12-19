"use strict";

const caseGroup = byId("case-switch");
const frameGroup = byId("frame-switch");
const comparison = {
  cups: {
    heading: "Follow the cup that starts on the right as the hands shuffle the cups.",
    labels: ["Start", "Crossing", "Occlusion", "After mixing"],
    descriptions: [
      "All three methods locate the rightmost cup. The dashed outline marks its annotated position.",
      "The hands cross. Gemini picks the lower cup, so its box has no overlap with the tracker’s box. SD-Track skips that correction.",
      "A hand covers most of the middle cup. SAM3’s box narrows to 58 pixels. The two boxes have an IoU of 0.46, so SD-Track accepts the correction and widens the box to 119 pixels.",
      "The original rightmost cup is now in the middle. Gemini selects the cup on the right. SD-Track keeps the original identity."
    ],
    alt: [
      "Three cups sit upside down on a wooden table.",
      "Two cups cross paths, one above the other.",
      "A hand covers most of the middle cup.",
      "The tracked cup has moved from the right to the middle."
    ]
  },
  remote: {
    heading: "Watch the remote control as fingers cover one end. Gemini sees only frames 300 and 330 in this interval.",
    descriptions: [
      "Gemini estimates the full width of the remote at 106 pixels. SAM3 sees 48 pixels. Their IoU of 0.39 clears the threshold for a correction.",
      "Gemini skips this frame. The hand moves with the remote, and SD-Track interpolates the corner corrections from frames 300 and 330.",
      "Gemini skips this frame. Halfway between the two observations, the correction extends the box from 42 to 99 pixels beneath the fingers.",
      "The remote slides under the fingers. The correction now draws more heavily on the next observation, at frame 330.",
      "Gemini supplies a new estimate. Its box and SAM3’s have an IoU of 0.36, above the 0.30 threshold for accepting a correction."
    ]
  }
};

function displayFrame(scene, index) {
  const entry = scene.frames[index];
  const copy = comparison[scene.name];
  const alt = copy.alt?.[index] || "Fingers cover one end of the remote control.";
  selectButton(frameGroup, frameGroup.children[index]);
  for (const panel of document.querySelectorAll(".panel")) {
    const image = panel.querySelector("img");
    const view = panel.querySelector("svg");
    const coords = entry[panel.dataset.model];
    image.src = "media/" + scene.name + "-" + entry.frame + ".webp";
    image.alt = alt + (coords ? "" : " No model query on this frame.");
    view.replaceChildren();
    outline(view, coords, "#3b2705bb", 10);
    outline(view, coords, "#ffb01e", 6);
    outline(view, entry.truth, "#f7faff", 7, "12 9");
    outline(view, entry.truth, "#194fce", 4, "12 9");
  }
  byId("truth-label").hidden = !entry.truth;
  byId("finding").textContent = copy.descriptions[index];
}

function displayCase(scene, requestedFrame) {
  const copy = comparison[scene.name];
  selectButton(caseGroup, Array.from(caseGroup.children).find(b => b.dataset.key === scene.name));
  byId("case-note").textContent = copy.heading;
  frameGroup.replaceChildren();
  for (const [idx, frame] of scene.frames.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = copy.labels?.[idx] || "Frame";
    const tick = document.createElement("span");
    tick.textContent = scene.name === "cups" ? frame.frame / 30 + " s" : String(frame.frame);
    button.append(tick);
    button.onclick = () => {
      displayFrame(scene, idx);
      remember("occlusion", {figure: scene.name, frame: frame.frame});
    };
    frameGroup.append(button);
  }
  const idx = scene.frames.findIndex(f => String(f.frame) === requestedFrame);
  displayFrame(scene, idx === -1 ? 2 : idx);
}

for (const [i, btn] of Array.from(caseGroup.children).entries()) {
  btn.onclick = () => {
    if (btn.getAttribute("aria-pressed") === "true") return;
    const scene = figures[i];
    displayCase(scene);
    remember("occlusion", {figure: scene.name, frame: scene.frames[2].frame});
  };
}
displayCase(figures.find(f => f.name === params.get("figure")) || figures[0], params.get("frame"));

const resultsSwitch = byId("results-switch");
const dataset = byId("dataset");
function displayResults(tab) {
  selectButton(resultsSwitch, tab);
  for (const block of document.querySelectorAll("[data-results]")) {
    block.hidden = block.dataset.results !== tab.dataset.key;
  }
}
function setSplit() {
  for (const table of document.querySelectorAll("[data-split]")) {
    table.hidden = table.dataset.split !== dataset.value;
  }
}
for (const button of resultsSwitch.children) {
  button.onclick = () => {
    displayResults(button);
    remember("results", {results: button.dataset.key});
  };
  if (button.dataset.key === params.get("results")) displayResults(button);
}
if (["0", "1", "2"].includes(params.get("split"))) dataset.value = params.get("split");
setSplit();
dataset.onchange = () => {
  setSplit();
  remember("results", {results: "stvg", split: dataset.value});
};

let resetCopy;
byId("copy").onclick = async () => {
  const code = byId("bib");
  const state = byId("copy").querySelector("span");
  try {
    await navigator.clipboard.writeText(code.textContent + "\n");
    state.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    state.textContent = "Selected for copying";
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => { state.textContent = "Copy BibTeX"; }, 2500);
};

function showCredits() {
  if (location.hash === "#credits") byId("credits").open = true;
}
window.addEventListener("hashchange", showCredits);
document.querySelector('a[href="#credits"]').addEventListener("click", () => {
  byId("credits").open = true;
});
showCredits();
