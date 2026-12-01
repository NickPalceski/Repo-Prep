// Repo Prep – interviewer audio visualizer prototype.
//
// `Visualizer` is the reusable part: it draws a centred circle ringed by radial bars on a canvas and
// reads levels from whatever Web Audio AnalyserNode it is attached to. It owns no audio itself, so the
// React app can attach the analyser for Kokoro playback or for the microphone (Strategy-friendly:
// it is one implementation of the planned `InterviewerVisual` interface).
// Everything below the class is demo wiring for this page only.

const TAU = Math.PI * 2;

export class Visualizer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} [opts]
   */
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.opts = {
      barCount: 84,          // total bars around the circle (64–96 looks best)
      minHz: 90,             // speech band mapped onto the bars
      maxHz: 5000,
      radiusRatio: 0.3,      // inner circle radius as a fraction of the canvas size
      barMaxRatio: 0.15,     // longest bar as a fraction of the canvas size
      attack: 0.55,          // envelope: how fast bars rise (0–1 per 60 fps frame)
      release: 0.09,         // envelope: how fast bars fall
      colors: {
        voice: ["#8b7bff", "#38d6f5"],
        mic: ["#5fe0b0", "#5fe0b0"],
      },
      onRadius: null,        // callback(radiusPx) so the page can size the text box
      ...opts,
    };
    this.analyser = null;
    this.mode = "idle";       // "voice" | "mic" | "idle"
    this.modeMix = 0;         // 0 = voice colours, 1 = mic colours (animated)
    this.level = 0;           // smoothed overall loudness 0–1
    this.activity = 0;        // smoothed "is there sound" 0–1, blends idle breathing out
    this.bars = new Float32Array(this.opts.barCount);
    this.freq = null;
    this.binMap = null;
    this.reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    this._raf = 0;
    this._last = 0;
    this._t = 0;
    this._resize = this._resize.bind(this);
    this._frame = this._frame.bind(this);
    this._ro = new ResizeObserver(this._resize);
    this._ro.observe(canvas);
    this._resize();
  }

  /** Read levels from this analyser. mode: "voice" (interviewer) or "mic" (user). */
  attach(analyser, mode = "voice") {
    this.analyser = analyser;
    this.mode = mode;
    analyser.smoothingTimeConstant = 0.72;
    this.freq = new Uint8Array(analyser.frequencyBinCount);
    this.binMap = this._buildBinMap(analyser);
  }

  /** Stop reading audio; bars ease back into the idle breathing animation. */
  detach() {
    this.analyser = null;
    this.mode = "idle";
  }

  start() {
    if (!this._raf) {
      this._last = performance.now();
      this._raf = requestAnimationFrame(this._frame);
    }
  }

  stop() {
    cancelAnimationFrame(this._raf);
    this._raf = 0;
  }

  destroy() {
    this.stop();
    this._ro.disconnect();
  }

  // ---------------------------------------------------------------- internals

  /** Map half the bars to log-spaced frequency ranges; the other half mirrors them. */
  _buildBinMap(analyser) {
    const half = Math.ceil(this.opts.barCount / 2);
    const nyquist = analyser.context.sampleRate / 2;
    const bins = analyser.frequencyBinCount;
    const toBin = (hz) => Math.min(bins - 1, Math.max(1, Math.round((hz / nyquist) * bins)));
    const map = [];
    const lo = Math.log(this.opts.minHz);
    const hi = Math.log(this.opts.maxHz);
    for (let i = 0; i < half; i++) {
      const a = toBin(Math.exp(lo + ((hi - lo) * i) / half));
      const b = Math.max(a + 1, toBin(Math.exp(lo + ((hi - lo) * (i + 1)) / half)));
      map.push([a, b]);
    }
    return map;
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { width, height } = this.canvas.getBoundingClientRect();
    this.size = Math.min(width, height);
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.cx = width / 2;
    this.cy = height / 2;
    this.radius = this.size * this.opts.radiusRatio;
    this.opts.onRadius?.(this.radius);
    if (!this._raf) this._draw(0);
  }

  _frame(now) {
    const dt = Math.min(0.1, (now - this._last) / 1000);
    this._last = now;
    this._t += dt;
    this._update(dt);
    this._draw(dt);
    this._raf = requestAnimationFrame(this._frame);
  }

  _update(dt) {
    const n = this.opts.barCount;
    const half = Math.ceil(n / 2);
    const k = dt * 60; // normalise per-frame rates to 60 fps
    const attack = 1 - Math.pow(1 - this.opts.attack, k);
    const release = 1 - Math.pow(1 - this.opts.release, k);

    let sum = 0;
    const targets = new Float32Array(half);
    if (this.analyser) {
      this.analyser.getByteFrequencyData(this.freq);
      for (let i = 0; i < half; i++) {
        const [a, b] = this.binMap[i];
        let peak = 0;
        for (let j = a; j < b; j++) peak = Math.max(peak, this.freq[j]);
        // Gentle tilt so higher bands (naturally quieter in speech) still move.
        const tilt = 0.85 + 0.5 * (i / half);
        const v = Math.min(1, Math.pow((peak / 255) * tilt, 1.6) * 1.15);
        targets[i] = v;
        sum += v;
      }
    }
    const loud = this.analyser ? sum / half : 0;
    this.level += (loud - this.level) * (loud > this.level ? attack : release * 0.6);
    const active = loud > 0.02 ? 1 : 0;
    this.activity += (active - this.activity) * (active ? 0.12 : 0.03) * k;
    this.activity = Math.min(1, Math.max(0, this.activity));

    const wantMic = this.mode === "mic" ? 1 : this.mode === "voice" ? 0 : this.modeMix;
    this.modeMix += (wantMic - this.modeMix) * Math.min(1, 0.08 * k);

    // Idle breathing: slow wave travelling around the ring, faded out while there is sound.
    const breathe = this.reducedMotion.matches ? 0 : 0.5 + 0.5 * Math.sin((this._t * TAU) / 4.2);
    for (let i = 0; i < n; i++) {
      const src = i < half ? i : n - 1 - i; // mirror: low frequencies at the top, symmetric sides
      const idle = (0.05 + 0.05 * breathe * (0.6 + 0.4 * Math.sin(i * 0.45 + this._t * 1.3))) * (1 - this.activity);
      const target = Math.max(targets[src] || 0, idle);
      const cur = this.bars[i];
      this.bars[i] = cur + (target - cur) * (target > cur ? attack : release);
    }
  }

  _mix(a, b, t) {
    const pa = parseInt(a.slice(1), 16);
    const pb = parseInt(b.slice(1), 16);
    const ch = (s) => [(s >> 16) & 255, (s >> 8) & 255, s & 255];
    const [r1, g1, b1] = ch(pa);
    const [r2, g2, b2] = ch(pb);
    return `rgb(${Math.round(r1 + (r2 - r1) * t)}, ${Math.round(g1 + (g2 - g1) * t)}, ${Math.round(b1 + (b2 - b1) * t)})`;
  }

  _draw() {
    const { ctx, cx, cy, size } = this;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.restore();
    if (!size) return;

    const { voice, mic } = this.opts.colors;
    const m = this.modeMix;
    const colA = this._mix(voice[0], mic[0], m);
    const colB = this._mix(voice[1], mic[1], m);
    const breathe = this.reducedMotion.matches ? 0 : (0.5 + 0.5 * Math.sin((this._t * TAU) / 4.2)) * (1 - this.activity);
    const r = this.radius * (1 + 0.012 * breathe + 0.025 * this.level);

    // Soft glow behind everything, stronger with loudness.
    const glow = ctx.createRadialGradient(cx, cy, r * 0.6, cx, cy, r * 2.1);
    glow.addColorStop(0, this._alpha(colA, 0.10 + 0.22 * this.level));
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, cx * 2, cy * 2);

    if (this.reducedMotion.matches) {
      // Reduced motion: one ring whose thickness and opacity follow the level. No bars, no breathing.
      ctx.beginPath();
      ctx.arc(cx, cy, r + 10, 0, TAU);
      ctx.strokeStyle = this._alpha(colB, 0.35 + 0.6 * this.level);
      ctx.lineWidth = 2 + 10 * this.level;
      ctx.stroke();
    } else {
      // Radial bars.
      const n = this.opts.barCount;
      const gap = size * 0.018;
      const maxLen = size * this.opts.barMaxRatio * (1 - 0.3 * m); // calmer, shorter bars for the user's mic
      const barW = Math.max(2, ((TAU * (r + gap)) / n) * 0.46);
      const grad = ctx.createLinearGradient(cx, cy - r - maxLen, cx, cy + r + maxLen);
      grad.addColorStop(0, colA);
      grad.addColorStop(1, colB);
      ctx.strokeStyle = grad;
      ctx.lineCap = "round";
      ctx.lineWidth = barW;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (i / n) * TAU;
        const len = 3 + this.bars[i] * maxLen;
        const cos = Math.cos(ang);
        const sin = Math.sin(ang);
        const r0 = r + gap;
        ctx.moveTo(cx + cos * r0, cy + sin * r0);
        ctx.lineTo(cx + cos * (r0 + len), cy + sin * (r0 + len));
      }
      ctx.stroke();
    }

    // Inner circle: dark glassy disc with a thin rim that brightens with loudness.
    const disc = ctx.createRadialGradient(cx, cy - r * 0.35, r * 0.1, cx, cy, r);
    disc.addColorStop(0, "#1a1f38");
    disc.addColorStop(1, "#0b0e1c");
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, TAU);
    ctx.fillStyle = disc;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = this._alpha(colB, 0.25 + 0.5 * this.level);
    ctx.stroke();
  }

  _alpha(rgb, a) {
    return rgb.replace("rgb(", "rgba(").replace(")", `, ${a.toFixed(3)})`);
  }
}

// ======================================================================= demo page wiring

// Built-in Kokoro British voices, generated by make_british_samples.py with per-word timings.
const MANIFEST_URL = "samples/british/manifest.json";
let manifest = null;    // { question, defaults: {male, female, speed}, samples: [{voice, gender, speed, file, duration, words}] }

const FAKE_ANSWER =
  "So the main reason was decoupling. The consumer reads from Kafka and calls the write service over " +
  "gRPC, which gave us a typed contract and backpressure. At ten times the load I would batch the " +
  "writes and partition the topic by customer.";

const $ = (id) => document.getElementById(id);
const stage = document.querySelector(".stage");
const textBox = $("circleText");
const status = $("status");
const btnMale = $("playMale");
const btnFemale = $("playFemale");
const btnMic = $("mic");
const btnStop = $("stop");
const voiceSelect = $("voiceSelect");
const btnPlaySelected = $("playSelected");

const viz = new Visualizer($("viz"), {
  onRadius: (r) => stage.style.setProperty("--r", `${r}px`),
});
viz.start();

let audioCtx = null;
let analyser = null;
let source = null;      // AudioBufferSourceNode while a sample plays
let micStream = null;
let micSource = null;
let captionTimer = 0;
let wordTimer = 0;
const buffers = {};

function ensureAudio() {
  if (!audioCtx) {
    audioCtx = new AudioContext();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

async function loadManifest() {
  const res = await fetch(MANIFEST_URL);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${MANIFEST_URL}`);
  manifest = await res.json();
  const name = (v) => v.slice(3).replace(/^./, (c) => c.toUpperCase());
  voiceSelect.innerHTML = manifest.samples
    .map((s, i) => {
      const isDefault = s.voice === manifest.defaults[s.gender] && s.speed === manifest.defaults.speed;
      return `<option value="${i}">${name(s.voice)} · ${s.gender} · ${s.speed.toFixed(2)}×${isDefault ? " (default)" : ""}</option>`;
    })
    .join("");
  voiceSelect.value = String(manifest.samples.indexOf(defaultSample("female")));
  voiceSelect.disabled = false;
  btnPlaySelected.disabled = false;
}

function defaultSample(gender) {
  return manifest.samples.find((s) => s.voice === manifest.defaults[gender] && s.speed === manifest.defaults.speed);
}

async function loadSample(sample) {
  if (!buffers[sample.file]) {
    const res = await fetch(sample.file);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${sample.file}`);
    buffers[sample.file] = await audioCtx.decodeAudioData(await res.arrayBuffer());
  }
  return buffers[sample.file];
}

/** Shrink the font until the text fits inside the circle's text box. */
function fitText() {
  const p = textBox.querySelector("p");
  if (!p) return;
  let fs = 22;
  textBox.style.setProperty("--fs", `${fs}px`);
  while (fs > 12 && (p.scrollHeight > textBox.clientHeight || p.scrollWidth > textBox.clientWidth)) {
    fs -= 1;
    textBox.style.setProperty("--fs", `${fs}px`);
  }
}

function setCircle(html, cls = "") {
  textBox.className = `circle-text ${cls}`;
  textBox.innerHTML = html;
  fitText();
}

function showQuestion(sample, label) {
  const words = sample.words.map((w) => `<span class="w">${w.text}</span>`).join(" ");
  setCircle(`<p><span class="who">${label}</span>${words}</p>`, "voice");
}

/** Highlight each word when Kokoro's own timestamp for it is reached. */
function trackWords(startTime, sample) {
  const spans = [...textBox.querySelectorAll(".w")];
  const tick = () => {
    const t = audioCtx.currentTime - startTime;
    sample.words.forEach((w, i) => spans[i]?.classList.toggle("on", t >= w.start));
    if (t < sample.duration && source) wordTimer = requestAnimationFrame(tick);
  };
  tick();
}

function stopVoice() {
  cancelAnimationFrame(wordTimer);
  if (source) {
    source.onended = null;
    try { source.stop(); } catch { /* already stopped */ }
    source.disconnect();
    source = null;
  }
  btnMale.classList.remove("active");
  btnFemale.classList.remove("active");
  btnPlaySelected.classList.remove("active");
}

/** Play a manifest sample. `btn` is the button to mark active. */
async function playSample(sample, btn) {
  stopMic();
  stopVoice();
  ensureAudio();
  try {
    status.textContent = "Loading voice…";
    const buf = await loadSample(sample);
    source = audioCtx.createBufferSource();
    source.buffer = buf;
    source.connect(analyser);
    analyser.connect(audioCtx.destination);
    viz.attach(analyser, "voice");
    const name = sample.voice.slice(3).replace(/^./, (c) => c.toUpperCase());
    showQuestion(sample, `Interviewer · ${name} · ${sample.speed.toFixed(2)}×`);
    btn?.classList.add("active");
    btnStop.disabled = false;
    status.textContent = "Interviewer is speaking";
    const t0 = audioCtx.currentTime + 0.02;
    source.start(t0);
    trackWords(t0, sample);
    source.onended = () => {
      stopVoice();
      try { analyser.disconnect(audioCtx.destination); } catch { /* not connected */ }
      viz.detach();
      btnStop.disabled = true;
      status.textContent = "Your turn. Press Mic to answer.";
      textBox.querySelectorAll(".w").forEach((s) => s.classList.add("on"));
    };
  } catch (err) {
    console.error(err);
    status.textContent =
      location.protocol === "file:"
        ? "Couldn't load audio from file://. Serve this folder (see README)."
        : `Couldn't load audio: ${err.message}`;
  }
}

/** Simulated live caption: types the canned answer, only advancing while the mic hears speech. */
function startCaption() {
  const words = FAKE_ANSWER.split(" ");
  let i = 0;
  setCircle(`<p><span class="who">You · live caption</span><span class="caption"></span><span class="cursor"></span></p>`, "mic");
  const cap = textBox.querySelector(".caption");
  const step = () => {
    if (!micStream) return;
    if (viz.level > 0.06 && i < words.length) {
      cap.textContent += (i ? " " : "") + words[i++];
      fitText();
    }
    captionTimer = setTimeout(step, 230);
  };
  step();
}

async function startMic() {
  stopVoice();
  ensureAudio();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    console.error(err);
    status.textContent = "Microphone permission was denied or no mic was found.";
    return;
  }
  try { analyser.disconnect(audioCtx.destination); } catch { /* not connected */ }
  micSource = audioCtx.createMediaStreamSource(micStream); // not routed to the speakers
  micSource.connect(analyser);
  viz.attach(analyser, "mic");
  btnMic.setAttribute("aria-pressed", "true");
  btnMic.querySelector(".label").textContent = "Mic on";
  btnStop.disabled = false;
  status.textContent = "Listening… (caption is simulated)";
  startCaption();
}

function stopMic() {
  clearTimeout(captionTimer);
  if (micSource) { micSource.disconnect(); micSource = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  if (btnMic.getAttribute("aria-pressed") === "true") {
    btnMic.setAttribute("aria-pressed", "false");
    btnMic.querySelector(".label").textContent = "Mic";
    viz.detach();
    btnStop.disabled = true;
    status.textContent = "Idle";
    textBox.querySelector(".cursor")?.remove();
  }
}

btnMale.addEventListener("click", () => manifest && playSample(defaultSample("male"), btnMale));
btnFemale.addEventListener("click", () => manifest && playSample(defaultSample("female"), btnFemale));
btnPlaySelected.addEventListener("click", () => playSample(manifest.samples[+voiceSelect.value], btnPlaySelected));
voiceSelect.addEventListener("change", () => playSample(manifest.samples[+voiceSelect.value], btnPlaySelected));
loadManifest().catch((err) => {
  console.error(err);
  status.textContent =
    location.protocol === "file:"
      ? "Couldn't load the voice list from file://. Serve this folder (see README)."
      : `Couldn't load the voice list: ${err.message}`;
});
btnMic.addEventListener("click", () => (micStream ? stopMic() : startMic()));
btnStop.addEventListener("click", () => {
  stopMic();
  stopVoice();
  if (analyser) { try { analyser.disconnect(audioCtx.destination); } catch { /* not connected */ } }
  viz.detach();
  btnStop.disabled = true;
  status.textContent = "Idle";
});
window.addEventListener("resize", fitText);
