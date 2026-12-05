/* Anapneo — ONNX Runtime Web demo UI. No audio leaves this page. */
(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));
  const state = {
    meta: null,
    extractor: null,
    ensemble: null,
    modelsReady: false,
    audioBuffer: null,
    mono4k: null,
    duration: 0,
    analysisDuration: 0,
    label: "",
    sample: null,
    windows: [],
    windowStarts: [],
    perModel: null,
    probs: null,
    stats: null,
    selectedModel: "ensemble",
    tta: true,
    threshold: 0.5,
    selectedIndex: 0,
    busy: false,
    recording: null,
    recordCtx: null,
    recordStream: null,
    recordChunks: null,
    recordStart: 0,
    recordTimer: null,
    playCtx: null,
    playSource: null,
    objectUrl: null,
    lastSampleName: null,
  };

  const SAMPLES = {
    normal: {
      file: "audio/normal_5min.wav",
      title: "Normal breathing",
      sub: "quiet APSAA excerpt · no annotated apnea events",
      truth: 0,
    },
    apnea: {
      file: "audio/apnea_5min.wav",
      title: "Apnea excerpt",
      sub: "real APSAA excerpt · 6 annotated apnea events",
      truth: 6,
    },
  };

  const SEVERITY = {
    normal: { label: "Normal range", cls: "normal" },
    mild: { label: "Mild", cls: "mild" },
    moderate: { label: "Moderate", cls: "moderate" },
    severe: { label: "Severe", cls: "severe" },
  };

  const $status = () => $("#statusBanner");
  const $progress = () => $("#progressPanel");
  const $error = () => $("#errorBox");

  function fmtTime(sec) {
    if (!isFinite(sec)) return "–";
    const s = Math.max(0, Math.round(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) +
      ":" + String(r).padStart(2, "0");
  }

  function fmtProb(p) {
    return (p * 100).toFixed(1) + "%";
  }

  function setProgress(msg, frac) {
    const panel = $progress();
    if (!panel) return;
    panel.classList.remove("hidden");
    $("#progressMsg").textContent = msg;
    const pct = Math.max(0, Math.min(1, frac || 0));
    $("#progressBar").style.width = (pct * 100).toFixed(1) + "%";
    $("#progressPct").textContent = Math.round(pct * 100) + "%";
  }

  function hideProgress() {
    $progress().classList.add("hidden");
  }

  function showError(message) {
    const box = $error();
    box.textContent = message;
    box.classList.remove("hidden");
  }

  function clearError() {
    $error().classList.add("hidden");
    $error().textContent = "";
  }

  function setBusy(busy) {
    state.busy = busy;
    $$("button, input, select").forEach((el) => {
      if (el.id === "recordBtn") return;
      el.disabled = busy;
    });
    document.body.classList.toggle("is-busy", busy);
  }

  function yieldToUI() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Could not load " + url + " (" + res.status + ")");
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) return res.arrayBuffer();
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (onProgress) onProgress(received / total);
    }
    const out = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out.buffer;
  }

  /* --------------------------------------------------------------- models -- */
  async function ensureModels() {
    if (state.modelsReady) return;
    if (!window.ort) throw new Error(
      "ONNX Runtime Web did not load. Check docs/vendor/ort/ and reload.");
    const ort = window.ort;
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
    ort.env.wasm.numThreads = 1;       // GitHub Pages has no COOP/COEP headers
    ort.env.wasm.proxy = false;
    ort.env.logLevel = "error";

    const names = Object.keys(state.meta.models);
    for (let i = 0; i < names.length; i++) {
      const name = names[i];
      const info = state.meta.models[name];
      setProgress("Downloading " + name.toUpperCase() + " model (one time)…",
                  0.45 + (i / names.length) * 0.1);
      const bytes = await fetchWithProgress(
        "models/" + info.file,
        (f) => setProgress("Downloading " + name.toUpperCase() + " model… " +
                           Math.round(f * 100) + "%", 0.45 + (i / names.length) * 0.1));
      setProgress("Starting " + name.toUpperCase() + " in ONNX Runtime Web…",
                  0.55 + (i / names.length) * 0.1);
      state.ensemble.sessions[name] = await ort.InferenceSession.create(
        new Uint8Array(bytes),
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
    state.modelsReady = true;
  }

  /* ---------------------------------------------------------------- audio -- */
  function resetResults() {
    state.windows = [];
    state.windowStarts = [];
    state.perModel = null;
    state.probs = null;
    state.stats = null;
    state.selectedIndex = 0;
    $("#resultsPanel").classList.add("hidden");
    $("#emptyPanel").classList.remove("hidden");
    $("#statusBanner").classList.add("hidden");
  }

  async function useAudio(buffer, opts) {
    state.audioBuffer = buffer;
    state.duration = buffer.duration;
    state.analysisDuration = Math.min(buffer.duration, state.meta.demo_max_sec);
    state.label = opts.label;
    state.sample = opts.sample || null;
    state.lastSampleName = opts.sampleName || null;
    if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
    const audio = $("#audioPlayer");
    if (opts.url) {
      audio.src = opts.url;
    } else {
      state.objectUrl = URL.createObjectURL(opts.file);
      audio.src = state.objectUrl;
    }
    audio.classList.remove("hidden");

    $("#audioMeta").innerHTML =
      "<b>" + escapeHtml(opts.label) + "</b><span>" +
      fmtTime(buffer.duration) + " · " + (buffer.sampleRate / 1000).toFixed(1) +
      " kHz model input · " + buffer.numberOfChannels + " ch</span>";
    $("#audioMeta").classList.remove("hidden");
    $("#sampleNote").classList.add("hidden");

    clearError();
    resetResults();
    setBusy(true);
    try {
      setProgress("Resampling to the model's 4 kHz input…", 0.12);
      await yieldToUI();
      const full = await Anapneo.resampleBuffer(buffer, state.meta.sample_rate);
      const maxSamples = state.meta.demo_max_sec * state.meta.sample_rate;
      state.mono4k = full.length > maxSamples ? full.subarray(0, maxSamples) : full;

      if (opts.sample && state.sample) {
        $("#sampleNote").textContent =
          "Sample ground truth: " + state.sample.truth +
          " annotated apnea event" + (state.sample.truth === 1 ? "" : "s") +
          " in this 5-minute excerpt.";
        $("#sampleNote").classList.remove("hidden");
      }
      await analyzeCurrent();
    } catch (err) {
      console.error(err);
      showError(err && err.message ? err.message : String(err));
      setBusy(false);
      hideProgress();
    } finally {
      setBusy(false);
    }
  }

  async function analyzeCurrent() {
    if (!state.mono4k || state.mono4k.length === 0) {
      throw new Error("No audio loaded.");
    }
    const meta = state.meta;
    const sr = meta.sample_rate;
    const win = Math.round(meta.win_sec * sr);
    const hop = Math.round(meta.hop_sec * sr);
    const samples = state.mono4k;

    const starts = [];
    for (let t = 0; t + win <= samples.length; t += hop) starts.push(t);
    if (!starts.length) starts.push(0);
    state.windowStarts = starts.map((s) => s / sr);

    setProgress("Extracting log-mel spectrograms…", 0.2);
    await yieldToUI();
    const windows = [];
    for (let i = 0; i < starts.length; i++) {
      const a = starts[i];
      const b = Math.min(a + win, samples.length);
      windows.push(state.extractor.logMel(samples.subarray(a, b)));
      if (i % 4 === 0) {
        setProgress("Extracting log-mel spectrograms… " + (i + 1) + "/" +
                    starts.length, 0.2 + (i / starts.length) * 0.25);
        await yieldToUI();
      }
    }
    state.windows = windows;

    setProgress("Starting ONNX Runtime Web…", 0.45);
    await yieldToUI();
    await ensureModels();

    const perModel = await state.ensemble.analyze(windows,
      (name, off, frac) => {
        const label = name.toUpperCase() +
          (off === 0 ? " · centre" : " · TTA " + (off > 0 ? "+" : "") + off);
        setProgress("Running " + label + " (" +
                    Math.round(frac * 100) + "%)", 0.55 + frac * 0.4);
      });
    state.perModel = perModel;
    state.threshold = state.ensemble.thresholdFor(state.selectedModel);
    syncThresholdControl();
    renderResults();
    hideProgress();
  }

  /* ------------------------------------------------------------------ UI -- */
  function buildModelSelect() {
    const select = $("#modelSelect");
    const names = Object.keys(state.meta.models);
    select.innerHTML = "";
    if (names.length > 1) {
      const opt = document.createElement("option");
      opt.value = "ensemble";
      opt.textContent = "Ensemble · CNN + CRNN";
      select.appendChild(opt);
    }
    for (const name of names) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name === "cnn" ? "CNN only" : "CRNN only";
      select.appendChild(opt);
    }
    state.selectedModel = state.meta.default_model || names[0];
    select.value = state.selectedModel;
    if (names.length < 2) $(".model-picker").classList.add("hidden");
  }

  function syncThresholdControl() {
    const slider = $("#thresholdSlider");
    slider.value = String(state.threshold);
    $("#thresholdValue").textContent = state.threshold.toFixed(2);
  }

  function renderResults() {
    if (!state.perModel) return;
    state.probs = state.ensemble.combine(
      state.perModel, state.selectedModel, state.tta);
    state.stats = Anapneo.eventStats(
      state.probs, state.threshold, state.meta.hop_sec);
    const probs = state.probs;
    const stats = state.stats;
    const n = probs.length;
    let sum = 0, peak = 0;
    for (const p of probs) { sum += p; if (p > peak) peak = p; }
    const mean = sum / n;
    const pct = n ? (stats.positives / n) * 100 : 0;
    const longEnough = state.analysisDuration >= 120;
    const severity = Anapneo.severityFor(stats.ahi);

    $("#emptyPanel").classList.add("hidden");
    $("#resultsPanel").classList.remove("hidden");

    // Status banner
    const banner = $status();
    banner.classList.remove("hidden", "good", "warn", "bad");
    const icon = $("#statusIcon");
    if (stats.positives === 0) {
      banner.classList.add("good");
      icon.textContent = "✓";
      $("#statusTitle").textContent = "No apnea-like pattern in this excerpt";
      $("#statusSub").textContent =
        "All " + n + " windows stayed below the " + state.threshold.toFixed(2) +
        " threshold. This is a screening signal, not a diagnosis.";
    } else if (!longEnough) {
      banner.classList.add("warn");
      icon.textContent = "!";
      $("#statusTitle").textContent = "Apnea-like breathing pattern detected";
      $("#statusSub").textContent =
        stats.positives + " of " + n + " windows crossed the " +
        state.threshold.toFixed(2) + " threshold (peak " + fmtProb(peak) +
        "). AHI needs at least 2 minutes of audio — this is a window-level screen.";
    } else {
      banner.classList.add("bad");
      icon.textContent = "!";
      $("#statusTitle").textContent = "Apnea-like events detected";
      $("#statusSub").textContent =
        stats.positives + " of " + n + " windows crossed the " +
        state.threshold.toFixed(2) + " threshold; " + stats.events.length +
        " gap-merged event" + (stats.events.length === 1 ? "" : "s") +
        " → estimated AHI " + stats.ahi.toFixed(1) + "/h over this excerpt.";
    }

    // KPIs
    $("#kpiAhi").textContent = longEnough ? stats.ahi.toFixed(1) : "–";
    $("#kpiAhiBadge").textContent = longEnough ? SEVERITY[severity].label : "needs ≥2 min";
    $("#kpiAhiBadge").className = "badge " + (longEnough ? SEVERITY[severity].cls : "muted");
    $("#kpiEvents").textContent = stats.events.length;
    $("#kpiEventsFoot").textContent = "gap-merged · ≥" +
      state.meta.min_event_sec + " s";
    $("#kpiFlagged").textContent = stats.positives;
    $("#kpiFlaggedFoot").textContent = pct.toFixed(0) + "% of " + n + " windows";
    $("#kpiProb").textContent = mean.toFixed(2);
    $("#kpiProbFoot").textContent = "peak " + peak.toFixed(2);

    // Severity gauge
    const gauge = $("#severityGauge");
    if (longEnough) {
      gauge.classList.remove("hidden");
      const pos = Math.min(100, (stats.ahi / 60) * 100);
      $("#gaugeMarker").style.left = pos + "%";
      $("#gaugeText").textContent = SEVERITY[severity].label +
        " · AHI " + stats.ahi.toFixed(1) + "/h";
      $("#gaugeText").className = "gauge-text " + SEVERITY[severity].cls;
    } else {
      gauge.classList.add("hidden");
    }

    $("#durationNote").textContent =
      "Analysed " + fmtTime(state.analysisDuration) +
      (state.duration > state.meta.demo_max_sec
        ? " (first " + fmtTime(state.meta.demo_max_sec) + " of " +
          fmtTime(state.audioBuffer.duration) + ")"
        : "") +
      " · " + n + " windows · " + state.selectedModel.toUpperCase() +
      (state.tta ? " + TTA" : " without TTA");

    // Events
    const list = $("#eventList");
    list.innerHTML = "";
    if (stats.events.length) {
      for (let e = 0; e < stats.events.length; e++) {
        const [a, b] = stats.events[e];
        const t0 = state.windowStarts[a];
        const t1 = state.windowStarts[b - 1] + state.meta.win_sec;
        const btn = document.createElement("button");
        btn.className = "event-chip";
        btn.innerHTML =
          "<span class=\"event-num\">" + (e + 1) + "</span>" +
          "<span><b>" + fmtTime(t0) + " – " + fmtTime(t1) + "</b>" +
          "<small>click to inspect &amp; play</small></span>";
        btn.addEventListener("click", () => {
          selectWindow(a, true);
          $("#windowPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
        });
        list.appendChild(btn);
      }
    } else if (stats.positives) {
      list.innerHTML = "<div class=\"event-empty\">Flagged windows were isolated " +
        "(&lt; " + state.meta.min_event_sec + " s), so no event was counted.</div>";
    } else {
      list.innerHTML = "<div class=\"event-empty\">No event-level detections above " +
        "the current threshold.</div>";
    }

    // Select the highest-probability positive window (or window 0).
    let pick = 0;
    if (stats.positives) {
      let best = -1;
      for (let i = 0; i < n; i++) {
        if (stats.labels[i] && probs[i] > best) { best = probs[i]; pick = i; }
      }
    }
    selectWindow(pick, false);
    drawTimeline();
  }

  function selectWindow(index, play) {
    if (!state.windows.length) return;
    if (!play) stopPlayback();
    state.selectedIndex = Math.max(0, Math.min(index, state.windows.length - 1));
    const i = state.selectedIndex;
    const p = state.probs ? state.probs[i] : 0;
    const flagged = state.stats && state.stats.labels[i];
    const t0 = state.windowStarts[i];
    const t1 = t0 + state.meta.win_sec;
    $("#windowTitle").textContent = "Window " + (i + 1) + " of " +
      state.windows.length + " · " + fmtTime(t0) + " – " + fmtTime(t1);
    const pill = $("#windowProb");
    pill.textContent = "p = " + p.toFixed(3);
    pill.className = "prob-pill " + (flagged ? "danger" : "safe");
    $("#windowFlag").textContent = flagged ? "FLAGGED" : "normal";
    $("#windowFlag").className = "flag " + (flagged ? "danger" : "safe");
    drawMel(i);
    drawTimeline();
    if (play) playWindow(t0, state.meta.win_sec);
  }

  function drawTimeline() {
    const canvas = $("#timelineCanvas");
    if (!canvas || !state.probs) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = rect.width, H = rect.height;
    const padL = 34, padR = 10, padT = 10, padB = 24;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const probs = state.probs;
    const n = probs.length;
    const step = plotW / n;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(padL, padT, plotW, plotH);

    // Window bands
    for (let i = 0; i < n; i++) {
      const flag = state.stats && state.stats.labels[i];
      const x = padL + i * step;
      ctx.fillStyle = flag ? "rgba(239,68,68,0.13)" : "rgba(16,185,129,0.06)";
      ctx.fillRect(x, padT, Math.max(1, step), plotH);
    }

    // Grid
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      const y = padT + plotH * (1 - v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.fillText(v.toFixed(2).replace(/0$/, ""), padL - 6, y + 3);
    }

    // Threshold
    const ty = padT + plotH * (1 - state.threshold);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(padL, ty);
    ctx.lineTo(W - padR, ty);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#b45309";
    ctx.textAlign = "left";
    ctx.fillText("threshold " + state.threshold.toFixed(2), padL + 4, ty - 4);

    // Probability area + line
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, "rgba(14,165,164,0.35)");
    grad.addColorStop(1, "rgba(14,165,164,0.02)");
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i + 0.5) * step;
      const y = padT + plotH * (1 - probs[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.lineTo(padL + (n - 0.5) * step, padT + plotH);
    ctx.lineTo(padL + 0.5 * step, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i + 0.5) * step;
      const y = padT + plotH * (1 - probs[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#0ea5a4";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Dots for flagged windows
    for (let i = 0; i < n; i++) {
      if (!(state.stats && state.stats.labels[i])) continue;
      const x = padL + (i + 0.5) * step;
      const y = padT + plotH * (1 - probs[i]);
      ctx.beginPath();
      ctx.arc(x, y, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = "#ef4444";
      ctx.fill();
    }

    // Selected window
    const sx = padL + state.selectedIndex * step;
    ctx.strokeStyle = "#0b2545";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(sx + 0.5, padT + 0.5, Math.max(2, step - 1), plotH - 1);

    // X labels
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.font = "10px system-ui, sans-serif";
    const totalSec = state.windowStarts[n - 1] + state.meta.win_sec;
    const labelEvery = totalSec <= 90 ? 15 : totalSec <= 180 ? 30 : 60;
    for (let t = 0; t <= totalSec + 0.1; t += labelEvery) {
      const x = padL + (t / totalSec) * plotW;
      if (x > W - padR + 1) break;
      ctx.fillText(fmtTime(t), Math.min(W - padR - 12, Math.max(padL + 12, x)),
                   H - 6);
    }
  }

  const VIRIDIS = [
    [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
    [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89],
    [180, 222, 44], [253, 231, 37],
  ];

  function viridis(t) {
    const x = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
    const i = Math.min(VIRIDIS.length - 2, Math.floor(x));
    const f = x - i;
    const a = VIRIDIS[i], b = VIRIDIS[i + 1];
    return [a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f];
  }

  function drawMel(index) {
    const canvas = $("#melCanvas");
    const win = state.windows[index];
    if (!canvas || !win) return;
    const m = state.meta.n_mels, T = state.meta.expected_frames;
    const off = document.createElement("canvas");
    off.width = T;
    off.height = m;
    const octx = off.getContext("2d");
    const img = octx.createImageData(T, m);
    const db = win.db;
    for (let y = 0; y < m; y++) {
      const row = (m - 1 - y) * T;          // low frequencies at the bottom
      for (let x = 0; x < T; x++) {
        const v = Math.max(-80, Math.min(0, db[row + x]));
        const [r, g, b] = viridis((v + 80) / 80);
        const k = (y * T + x) * 4;
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b;
        img.data[k + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, rect.width, rect.height);
    ctx.drawImage(off, 0, 0, rect.width, rect.height);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  /* -------------------------------------------------------------- playback -- */
  function ensurePlayCtx() {
    if (!state.playCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.playCtx = new Ctx();
    }
    if (state.playCtx.state === "suspended") state.playCtx.resume();
    return state.playCtx;
  }

  function stopPlayback() {
    if (state.playSource) {
      try { state.playSource.stop(); } catch (e) { /* already stopped */ }
      state.playSource = null;
    }
  }

  function playWindow(start, duration) {
    if (!state.audioBuffer) return;
    const ctx = ensurePlayCtx();
    stopPlayback();
    const src = ctx.createBufferSource();
    src.buffer = state.audioBuffer;
    src.connect(ctx.destination);
    const dur = Math.min(duration, state.audioBuffer.duration - start);
    if (dur <= 0) return;
    src.start(0, start, dur);
    state.playSource = src;
    $("#playWindowBtn").textContent = "▶ Playing…";
    src.onended = () => {
      state.playSource = null;
      $("#playWindowBtn").textContent = "▶ Play this window";
    };
  }

  /* ------------------------------------------------------------ recording -- */
  async function toggleRecording() {
    if (state.recording) { stopRecording(); return; }
    if (state.busy) return;
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("This browser does not expose microphone capture. Upload a WAV/MP3 instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      if (ctx.state === "suspended") await ctx.resume();
      const source = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      const sink = ctx.createGain();
      sink.gain.value = 0;
      const chunks = [];
      node.onaudioprocess = (e) => {
        if (!state.recording) return;
        const ch = e.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch.length);
        copy.set(ch);
        chunks.push(copy);
      };
      source.connect(node);
      node.connect(sink);
      sink.connect(ctx.destination);
      state.recording = { node, source, stream, ctx, sink };
      state.recordChunks = chunks;
      state.recordCtx = ctx;
      state.recordStream = stream;
      state.recordStart = performance.now();

      $("#recordBtn").classList.add("recording");
      $("#recordBtn").textContent = "● Stop recording";
      $("#recordStatus").textContent = "Recording… 15 s";

      const tick = () => {
        if (!state.recording) return;
        const elapsed = (performance.now() - state.recordStart) / 1000;
        const left = Math.max(0, 15 - elapsed);
        $("#recordStatus").textContent = "Recording… " + left.toFixed(1) + " s";
        $("#recordRing").style.strokeDashoffset =
          String(113 * (1 - Math.min(1, elapsed / 15)));
        if (elapsed >= 15) { stopRecording(); return; }
        state.recordTimer = requestAnimationFrame(tick);
      };
      state.recordTimer = requestAnimationFrame(tick);
    } catch (err) {
      console.error(err);
      showError("Microphone permission was not granted. Upload a file or use a sample instead.");
    }
  }

  async function stopRecording() {
    if (!state.recording) return;
    const rec = state.recording;
    state.recording = null;
    if (state.recordTimer) cancelAnimationFrame(state.recordTimer);
    state.recordTimer = null;
    try { rec.node.disconnect(); } catch (e) { /* noop */ }
    try { rec.source.disconnect(); } catch (e) { /* noop */ }
    try { rec.sink.disconnect(); } catch (e) { /* noop */ }
    rec.stream.getTracks().forEach((t) => t.stop());
    const rate = rec.ctx.sampleRate;
    try { await rec.ctx.close(); } catch (e) { /* noop */ }

    $("#recordBtn").classList.remove("recording");
    $("#recordBtn").textContent = "● Record 15 s";
    $("#recordRing").style.strokeDashoffset = "113";

    const chunks = state.recordChunks || [];
    let length = 0;
    for (const c of chunks) length += c.length;
    if (length < rate * 1.0) {
      $("#recordStatus").textContent = "";
      showError("Recording was too short. Try again for at least 2 seconds.");
      return;
    }
    const data = new Float32Array(length);
    let off = 0;
    for (const c of chunks) { data.set(c, off); off += c.length; }
    const buffer = new AudioBuffer({ length, sampleRate: rate, numberOfChannels: 1 });
    buffer.copyToChannel(data, 0);
    $("#recordStatus").textContent = "Recorded " + (length / rate).toFixed(1) + " s";
    await useAudio(buffer, { label: "Microphone recording", file: null });
  }

  /* ---------------------------------------------------------------- events -- */
  function bindEvents() {
    const fileInput = $("#fileInput");
    $("#browseBtn").addEventListener("click", () => fileInput.click());
    $("#dropzone").addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      fileInput.click();
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) loadFile(fileInput.files[0]);
      fileInput.value = "";
    });

    const dz = $("#dropzone");
    ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    }));
    ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
    }));
    dz.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) loadFile(file);
    });

    $("#recordBtn").addEventListener("click", toggleRecording);

    $$("[data-sample]").forEach((btn) => {
      btn.addEventListener("click", () => loadSample(btn.dataset.sample));
    });

    $("#modelSelect").addEventListener("change", (e) => {
      state.selectedModel = e.target.value;
      state.threshold = state.ensemble.thresholdFor(state.selectedModel);
      syncThresholdControl();
      renderResults();
    });
    $("#ttaToggle").addEventListener("change", (e) => {
      state.tta = e.target.checked;
      renderResults();
    });
    $("#thresholdSlider").addEventListener("input", (e) => {
      state.threshold = Number(e.target.value);
      $("#thresholdValue").textContent = state.threshold.toFixed(2);
      renderResults();
    });
    $("#thresholdReset").addEventListener("click", () => {
      state.threshold = state.ensemble.thresholdFor(state.selectedModel);
      syncThresholdControl();
      renderResults();
    });
    $("#playWindowBtn").addEventListener("click", () => {
      const i = state.selectedIndex;
      playWindow(state.windowStarts[i], state.meta.win_sec);
    });
    const canvas = $("#timelineCanvas");
    canvas.addEventListener("click", (e) => {
      const idx = timelineIndexAt(e);
      if (idx !== null) selectWindow(idx, true);
    });
    canvas.addEventListener("mousemove", (e) => {
      const idx = timelineIndexAt(e);
      const tip = $("#timelineTip");
      if (idx === null) { tip.classList.add("hidden"); return; }
      const p = state.probs[idx];
      const flagged = state.stats.labels[idx];
      tip.innerHTML = "<b>Window " + (idx + 1) + " · " +
        fmtTime(state.windowStarts[idx]) + "</b><span>p = " + p.toFixed(3) +
        " · " + (flagged ? "flagged" : "normal") + "</span>";
      const rect = canvas.getBoundingClientRect();
      tip.style.left = Math.min(rect.width - 160, Math.max(0, e.clientX - rect.left + 10)) + "px";
      tip.style.top = Math.max(0, e.clientY - rect.top - 46) + "px";
      tip.classList.remove("hidden");
    });
    canvas.addEventListener("mouseleave", () => $("#timelineTip").classList.add("hidden"));

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.probs) { drawTimeline(); drawMel(state.selectedIndex); }
      }, 120);
    });

    $("#thresholdSlider").addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") e.stopPropagation();
    });
  }

  function timelineIndexAt(evt) {
    if (!state.probs) return null;
    const canvas = $("#timelineCanvas");
    const rect = canvas.getBoundingClientRect();
    const padL = 34, padR = 10;
    const x = evt.clientX - rect.left;
    if (x < padL || x > rect.width - padR) return null;
    const frac = (x - padL) / (rect.width - padL - padR);
    const idx = Math.floor(frac * state.probs.length);
    return Math.max(0, Math.min(state.probs.length - 1, idx));
  }

  async function loadFile(file) {
    clearError();
    if (file.size > 100 * 1024 * 1024) {
      showError("That file is larger than 100 MB. Try a shorter excerpt.");
      return;
    }
    setBusy(true);
    setProgress("Decoding " + file.name + "…", 0.08);
    try {
      const buf = await file.arrayBuffer();
      const audio = await Anapneo.decodeAudio(buf, state.meta.sample_rate);
      await useAudio(audio, { label: file.name, file });
    } catch (err) {
      console.error(err);
      showError("Could not decode that audio file. Try WAV, MP3, M4A, OGG or FLAC.");
      setBusy(false);
      hideProgress();
    }
  }

  async function loadSample(name) {
    const sample = SAMPLES[name];
    if (!sample) return;
    clearError();
    setBusy(true);
    setProgress("Downloading sample excerpt…", 0.05);
    try {
      const bytes = await fetchWithProgress(sample.file,
        (f) => setProgress("Downloading sample excerpt… " +
                           Math.round(f * 100) + "%", 0.05 + f * 0.05));
      setProgress("Decoding sample…", 0.1);
      const audio = await Anapneo.decodeAudio(bytes, state.meta.sample_rate);
      await useAudio(audio, {
        label: sample.title,
        url: sample.file,
        sample,
        sampleName: name,
      });
    } catch (err) {
      console.error(err);
      showError("Could not load the sample excerpt. Check docs/audio/.");
      setBusy(false);
      hideProgress();
    }
  }

  async function init() {
    try {
      const meta = await fetch("models/model_meta.json").then((r) => {
        if (!r.ok) throw new Error("model_meta.json not found");
        return r.json();
      });
      const filterBuf = await fetch("models/mel_filters.f32").then((r) => {
        if (!r.ok) throw new Error("mel_filters.f32 not found");
        return r.arrayBuffer();
      });
      state.meta = meta;
      state.extractor = new Anapneo.FeatureExtractor(meta, new Float32Array(filterBuf));
      window.__anapneoState = state;   // console/debug hook (no audio is exposed)
      state.ensemble = new Anapneo.Ensemble(meta, state.extractor);
      state.threshold = state.ensemble.thresholdFor(
        meta.default_model || Object.keys(meta.models)[0]);
      buildModelSelect();
      syncThresholdControl();
      bindEvents();
      $("#modelStatus").textContent =
        "Ready · " + Object.keys(meta.models).length + " models";
      $("#modelStatus").classList.add("ready");
      $("#thresholdSlider").disabled = false;
    } catch (err) {
      console.error(err);
      $("#modelStatus").textContent = "Model metadata failed to load";
      showError("The demo assets could not be loaded. Serve docs/ over HTTP " +
                "(GitHub Pages or `python -m http.server`).");
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
