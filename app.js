// Live recognizer: runs entirely in the browser. No video leaves the computer.
// Must match normalize.py exactly: wrist at origin, scaled by wrist-to-middle-knuckle distance.
import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const TASKS_VERSION = "0.10.14";
const UNSURE_BELOW = 0.9;

const $ = (id) => document.getElementById(id);
const video = $("cam");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const startBtn = $("start");
const statusEl = $("status");
const labelEl = $("label");
const confEl = $("conf");
const barsEl = $("bars");
const unsureBox = $("unsure");

const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
               [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

let landmarker = null;
let labels = [];
let layers = [];
let barRows = {};
let lastTs = -1;

function setStatus(text) { statusEl.textContent = text; }

async function loadWeights() {
  const res = await fetch("weights.json");
  if (!res.ok) throw new Error("weights.json not found. Run export_weights.py first.");
  const data = await res.json();
  labels = data.labels;
  layers = data.layers;
}

function linear(x, W, b) {
  return W.map((row, i) => {
    let s = b[i];
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    return s;
  });
}

// Same architecture as train.py: Linear, ReLU, Linear, ReLU, Linear, then softmax
function forward(x) {
  let h = x;
  layers.forEach((layer, k) => {
    h = linear(h, layer.W, layer.b);
    if (k < layers.length - 1) h = h.map((v) => Math.max(0, v));
  });
  const m = Math.max(...h);
  const e = h.map((v) => Math.exp(v - m));
  const total = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / total);
}

// Same as normalize.py
function normalize(pts) {
  const x0 = pts[0].x, y0 = pts[0].y;
  const xm = pts[9].x, ym = pts[9].y;
  const scale = Math.hypot(xm - x0, ym - y0) || 1.0;
  const out = [];
  for (const p of pts) out.push((p.x - x0) / scale, (p.y - y0) / scale);
  return out;
}

function buildBars() {
  barsEl.innerHTML = "";
  labels.forEach((name) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const n = document.createElement("span");
    n.className = "bar-name";
    n.textContent = name;
    const track = document.createElement("span");
    track.className = "bar-track";
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    track.appendChild(fill);
    const pct = document.createElement("span");
    pct.className = "bar-pct";
    pct.textContent = "0%";
    row.append(n, track, pct);
    barsEl.appendChild(row);
    barRows[name] = { fill, pct };
  });
}

function showBars(probs) {
  labels.forEach((name, i) => {
    barRows[name].fill.style.width = (probs[i] * 100).toFixed(1) + "%";
    barRows[name].pct.textContent = Math.round(probs[i] * 100) + "%";
  });
}

function drawHand(pts) {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#0F6B66";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  for (const [a, b] of BONES) {
    ctx.beginPath();
    ctx.moveTo(pts[a].x * w, pts[a].y * h);
    ctx.lineTo(pts[b].x * w, pts[b].y * h);
    ctx.stroke();
  }
  ctx.fillStyle = "#1B2A2F";
  for (const p of pts) {
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function frame() {
  if (!landmarker || video.readyState < 2) {
    requestAnimationFrame(frame);
    return;
  }
  if (canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  let ts = performance.now();
  if (ts <= lastTs) ts = lastTs + 1;
  lastTs = ts;

  const result = landmarker.detectForVideo(video, ts);
  if (result.landmarks && result.landmarks.length > 0) {
    const pts = result.landmarks[0];
    drawHand(pts);
    const probs = forward(normalize(pts));
    let best = 0;
    probs.forEach((p, i) => { if (p > probs[best]) best = i; });
    const conf = probs[best];
    const shown = unsureBox.checked && conf < UNSURE_BELOW ? "unsure" : labels[best];
    labelEl.textContent = shown;
    confEl.textContent = Math.round(conf * 100) + "% confidence";
    showBars(probs);
  } else {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    labelEl.textContent = "no hand";
    confEl.textContent = "";
  }
  requestAnimationFrame(frame);
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    setStatus("Loading model…");
    await loadWeights();
    buildBars();

    const vision = await FilesetResolver.forVisionTasks(
      `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/wasm`
    );
    landmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 1,
    });

    setStatus("Starting camera…");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    setStatus("Running. Hold a sign in front of the camera.");
    requestAnimationFrame(frame);
  } catch (err) {
    setStatus("Could not start: " + err.message);
    startBtn.disabled = false;
  }
});