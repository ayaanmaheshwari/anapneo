/* Anapneo — ONNX Runtime Web demo UI. No audio leaves this page. */
(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));
  const MAX_WAV_BYTES = 2 * 1024 * 1024 * 1024;       // streamed from disk
  const MAX_COMPRESSED_BYTES = 512 * 1024 * 1024;     // decoded in memory
  const MAX_CACHED_MELS = 12;
  const EVENT_LIMIT = 24;
  const GEMINI_KEY_STORAGE = "anapneo.gemini.key";
  const GEMINI_MODEL_STORAGE = "anapneo.gemini.model";
  const GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"];
  const INTERACTIONS_URL =
    "https://generativelanguage.googleapis.com/v1beta/interactions";
  const LEGACY_URL =
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent";
  const GEMINI_DISCLAIMER =
    "This report was generated from acoustic (sound-only) analysis of a home " +
    "recording. It is a screening estimate, not a diagnosis. Only a qualified " +
    "clinician using a proper sleep study can diagnose sleep apnea or recommend " +
    "treatment.";

  const state = {
    meta: null,
    extractor: null,
    ensemble: null,
    modelsReady: false,
    audioBuffer: null,
    mono4k: null,
    duration: 0,
    analysisDuration: 0,
    sourceInfo: null,
    label: "",
    sample: null,
    windowStarts: [],
    perModel: null,
    probs: null,
    stats: null,
    featureCache: new Map(),
    selectedModel: "ensemble",
    tta: true,
    threshold: 0.5,
    selectedIndex: 0,
    showAllEvents: false,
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
    report: null,
    reportBusy: false,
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
    normal: { label: "Normal range", name: "Normal", cls: "normal" },
    mild: { label: "Mild", name: "Mild", cls: "mild" },
    moderate: { label: "Moderate", name: "Moderate", cls: "moderate" },
    severe: { label: "Severe", name: "Severe", cls: "severe" },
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

  function fmtDuration(sec) {
    if (!isFinite(sec)) return "–";
    const s = Math.max(0, Math.round(sec));
    if (s < 90) return s + " s";
    if (s < 3600) return Math.round(s / 60) + " min";
    const h = Math.floor(s / 3600);
    const m = Math.round((s % 3600) / 60);
    return h + " h" + (m ? " " + m + " min" : "");
  }

  function round1(x) {
    return Math.round(x * 10) / 10;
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
    if (!busy && state.reportBusy) setReportBusy(true);
  }

  function yieldToUI() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  function maxAnalysisSec() {
    const raw = state.meta && Number(state.meta.max_analysis_sec);
    return isFinite(raw) && raw > 0 ? raw : 43200;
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
                  0.4 + (i / names.length) * 0.1);
      const bytes = await fetchWithProgress(
        "models/" + info.file,
        (f) => setProgress("Downloading " + name.toUpperCase() + " model… " +
                           Math.round(f * 100) + "%", 0.4 + (i / names.length) * 0.1));
      setProgress("Starting " + name.toUpperCase() + " in ONNX Runtime Web…",
                  0.5 + (i / names.length) * 0.1);
      state.ensemble.sessions[name] = await ort.InferenceSession.create(
        new Uint8Array(bytes),
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
    state.modelsReady = true;
  }

  /* ---------------------------------------------------------------- audio -- */
  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  function resetResults() {
    state.windowStarts = [];
    state.perModel = null;
    state.probs = null;
    state.stats = null;
    state.selectedIndex = 0;
    state.showAllEvents = false;
    state.featureCache.clear();
    state.report = null;
    $("#resultsPanel").classList.add("hidden");
    $("#emptyPanel").classList.remove("hidden");
    $("#statusBanner").classList.add("hidden");
    $("#reportCard").classList.add("hidden");
  }

  function isSingleChannelAtRate(buffer, rate) {
    return buffer.numberOfChannels === 1 && buffer.sampleRate === rate;
  }

  async function useAudioBuffer(buffer, opts) {
    const sr = state.meta.sample_rate;
    setProgress("Resampling to the model's 4 kHz input…", 0.28);
    await yieldToUI();
    const full = isSingleChannelAtRate(buffer, sr)
      ? buffer.getChannelData(0)
      : await Anapneo.resampleBuffer(buffer, sr);
    const maxSamples = Math.round(maxAnalysisSec() * sr);
    let samples = full;
    let truncated = false;
    if (full.length > maxSamples) {
      samples = full.subarray(0, maxSamples);
      truncated = true;
    }
    useSamples({
      samples,
      duration: buffer.duration,
      analysedDuration: samples.length / sr,
      sourceRate: opts.browserDecoded ? null : buffer.sampleRate,
      channels: buffer.numberOfChannels,
      bitsPerSample: null,
      truncated,
      audioBuffer: buffer,
    }, opts);
  }

  function useSamples(decoded, opts) {
    stopPlayback();
    state.mono4k = decoded.samples;
    state.duration = decoded.duration;
    state.analysisDuration = decoded.analysedDuration;
    state.audioBuffer = decoded.audioBuffer || null;
    state.sourceInfo = decoded;
    state.label = opts.label;
    state.sample = opts.sample || null;
    state.lastSampleName = opts.sampleName || null;

    const audio = $("#audioPlayer");
    revokeObjectUrl();
    if (opts.url) {
      audio.src = opts.url;
      audio.classList.remove("hidden");
    } else if (opts.file) {
      state.objectUrl = URL.createObjectURL(opts.file);
      audio.src = state.objectUrl;
      audio.classList.remove("hidden");
    } else {
      audio.removeAttribute("src");
      audio.classList.add("hidden");
    }

    const metaBits = [
      fmtDuration(decoded.duration),
      decoded.sourceRate
        ? (decoded.sourceRate / 1000).toFixed(1) + " kHz source"
        : "browser-decoded",
      decoded.channels + " ch",
    ];
    $("#audioMeta").innerHTML =
      "<b>" + escapeHtml(opts.label) + "</b><span>" + metaBits.join(" · ") +
      " · analysing " + fmtDuration(decoded.analysedDuration) +
      (decoded.truncated ? " (" + fmtDuration(maxAnalysisSec()) + " limit)" : "") +
      "</span>";
    $("#audioMeta").classList.remove("hidden");
    $("#sampleNote").classList.add("hidden");

    clearError();
    resetResults();
    setBusy(true);
    (async () => {
      try {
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
        hideProgress();
      } finally {
        setBusy(false);
      }
    })();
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

    setProgress("Preparing ONNX Runtime Web…", 0.4);
    await yieldToUI();
    await ensureModels();

    setProgress("Extracting log-mel features and running the ensemble…", 0.55);
    await yieldToUI();
    const t0 = performance.now();
    const perModel = await state.ensemble.analyze(samples, starts, (frac, info) => {
      const elapsed = (performance.now() - t0) / 1000;
      const eta = frac > 0.02 ? elapsed * (1 - frac) / frac : 0;
      const done = info ? info.done : Math.round(frac * starts.length);
      setProgress(
        "Analysing window " + done.toLocaleString() + " / " +
        starts.length.toLocaleString() +
        (eta > 3 ? " · about " + fmtDuration(eta) + " left" : "") +
        "…",
        0.55 + Math.min(1, frac) * 0.42);
    });
    state.perModel = perModel;
    state.threshold = state.ensemble.thresholdFor(state.selectedModel);
    syncThresholdControl();
    setProgress("Building the screening report…", 0.99);
    await yieldToUI();
    renderResults();
    hideProgress();
  }

  /* --------------------------------------------------------------- report -- */
  function buildHourlyProfile() {
    const probs = state.probs;
    const stats = state.stats;
    if (!probs || !stats) return null;
    const totalSec = state.analysisDuration;
    if (totalSec < 7200) return null;
    const hopSec = state.meta.hop_sec;
    const winSec = state.meta.win_sec;
    const hours = Math.max(1, Math.ceil(totalSec / 3600));
    const buckets = [];
    for (let h = 0; h < hours; h++) {
      buckets.push({
        hour: h + 1,
        startSec: h * 3600,
        spanSec: Math.min(3600, totalSec - h * 3600),
        events: 0,
        flagged: 0,
        windows: 0,
        probSum: 0,
      });
    }
    for (let i = 0; i < probs.length; i++) {
      const centre = state.windowStarts[i] + winSec / 2;
      const h = Math.min(hours - 1, Math.max(0, Math.floor(centre / 3600)));
      const b = buckets[h];
      b.windows += 1;
      b.probSum += probs[i];
      if (stats.labels[i]) b.flagged += 1;
    }
    for (const ev of stats.events) {
      const h = Math.min(hours - 1, Math.max(0,
        Math.floor(state.windowStarts[ev[0]] / 3600)));
      buckets[h].events += 1;
    }
    return buckets.map((b) => ({
      hour: b.hour,
      startSec: b.startSec,
      spanSec: b.spanSec,
      events: b.events,
      ahi: b.spanSec > 0 ? b.events / (b.spanSec / 3600) : 0,
      flagged: b.flagged,
      windows: b.windows,
      meanProb: b.windows ? b.probSum / b.windows : 0,
    }));
  }

  function buildReportData() {
    const probs = state.probs;
    const stats = state.stats;
    let sum = 0, peak = 0;
    for (const p of probs) { sum += p; if (p > peak) peak = p; }
    const longEnough = state.analysisDuration >= 120;
    const severity = longEnough ? Anapneo.severityFor(stats.ahi) : null;
    let longestEventSec = 0;
    for (const ev of stats.events) {
      const span = (state.windowStarts[ev[1] - 1] + state.meta.win_sec) -
        state.windowStarts[ev[0]];
      if (span > longestEventSec) longestEventSec = span;
    }
    return {
      label: state.label || "Recording",
      analyzedSec: state.analysisDuration,
      recordingSec: state.duration,
      truncated: state.duration > state.analysisDuration + 0.5,
      windows: probs.length,
      winSec: state.meta.win_sec,
      hopSec: state.meta.hop_sec,
      sampleRate: state.meta.sample_rate,
      sourceRate: state.sourceInfo ? state.sourceInfo.sourceRate : null,
      channels: state.sourceInfo ? state.sourceInfo.channels : null,
      threshold: state.threshold,
      model: state.selectedModel,
      tta: state.tta,
      positives: stats.positives,
      events: stats.events.length,
      ahi: longEnough ? stats.ahi : null,
      ahiEstimated: longEnough,
      severity: severity || "normal",
      severityLabel: severity ? SEVERITY[severity].name : "Not estimated",
      meanProb: probs.length ? sum / probs.length : 0,
      peakProb: peak,
      longestEventSec,
      hourly: buildHourlyProfile(),
    };
  }

  function analysedText(data) {
    return fmtDuration(data.analyzedSec) +
      (data.truncated ? " (of " + fmtDuration(data.recordingSec) + ")" : "");
  }

  function staticReportMarkdown(data) {
    const lines = [];
    const scale = "Normal < 5, Mild 5–15, Moderate 15–30, Severe > 30 events/hour";
    lines.push("## Summary");
    if (!data.ahiEstimated) {
      lines.push(
        "This recording is shorter than the 2 minutes needed for a stable AHI " +
        "estimate, so this is a window-level screen only. It is a screening " +
        "signal from sound, not a diagnosis.");
    } else {
      lines.push(
        "An audio-only screening analysis of " + analysedText(data) + " found " +
        "an estimated AHI of **" + data.ahi.toFixed(1) + " events/hour** (" +
        data.severityLabel + "). This is an estimate from sound alone, not a " +
        "diagnosis.");
    }
    lines.push("");
    lines.push("## Key Findings");
    lines.push("- Recording analysed: **" + analysedText(data) + "**");
    lines.push("- 15 s windows classified: **" + data.windows.toLocaleString() + "**");
    lines.push("- Flagged windows above the " + data.threshold.toFixed(2) +
      " threshold: **" + data.positives.toLocaleString() + "** (" +
      (data.windows ? ((data.positives / data.windows) * 100).toFixed(1) : "0.0") +
      "%)");
    lines.push("- Gap-merged apnea-like events (≥10 s, ≤5 s gaps): **" +
      data.events.toLocaleString() + "**");
    if (data.events) {
      lines.push("- Longest detected event: **" +
        Math.round(data.longestEventSec) + " s**");
    }
    lines.push("- Mean apnea probability: **" + data.meanProb.toFixed(3) +
      "**; peak **" + data.peakProb.toFixed(3) + "**");
    if (data.ahiEstimated) {
      lines.push("- Estimated AHI: **" + data.ahi.toFixed(1) +
        " events/hour** · " + data.severityLabel + " (" + scale + ")");
    } else {
      lines.push("- Estimated AHI: **not reported** (needs at least 2 minutes)");
    }
    if (data.truncated) {
      lines.push("- Only the first " + fmtDuration(data.analyzedSec) +
        " of this " + fmtDuration(data.recordingSec) + " recording were analysed.");
    }

    if (data.hourly) {
      lines.push("");
      lines.push("## Hourly Profile");
      lines.push("Events are assigned to the hour in which they start. The last " +
        "row may cover a partial hour.");
      lines.push("");
      lines.push("| Hour | Events | AHI | Flagged windows | Mean p |");
      lines.push("|---|---:|---:|---:|---:|");
      for (const h of data.hourly) {
        lines.push("| " + h.hour + " | " + h.events + " | " +
          h.ahi.toFixed(1) + " | " + h.flagged + " / " + h.windows + " | " +
          h.meanProb.toFixed(3) + " |");
      }
    }

    lines.push("");
    lines.push("## What This May Mean");
    if (!data.ahiEstimated) {
      lines.push(
        "A flagged window means the model heard a breathing pattern that " +
        "resembles annotated apneas. A few flagged windows in a short clip can " +
        "be noise, movement or a real pause — there is not enough audio to tell. " +
        "Consider recording a longer section, ideally a whole night.");
    } else if (data.severity === "normal") {
      lines.push(
        "The estimated AHI falls in the normal range. No clear pattern of " +
        "frequent breathing pauses was detected in this recording. This does " +
        "not rule out sleep apnea, because sound alone can miss events.");
    } else {
      lines.push(
        "The estimated AHI of " + data.ahi.toFixed(1) + " events/hour falls in " +
        "the " + data.severityLabel.toLowerCase() + " range on the standard " +
        "scale. This suggests breathing pauses may occur repeatedly during " +
        "sleep, which is worth discussing with a clinician.");
    }

    lines.push("");
    lines.push("## Suggested Next Steps (discuss with a clinician)");
    lines.push("- Share this report with a doctor or a sleep specialist.");
    lines.push("- General sleep-hygiene topics sometimes discussed: side sleeping, " +
      "healthy weight, and limiting alcohol or sedatives before bed.");
    lines.push("- If snoring and daytime tiredness persist, ask about a formal " +
      "sleep study (polysomnography) for a definitive answer.");
    lines.push("");
    lines.push("## Important Note");
    lines.push(GEMINI_DISCLAIMER);
    return lines.join("\n");
  }

  function reportSourceLabel() {
    if (!state.report) return "Built-in report";
    if (state.report.source === "gemini") {
      return "AI-enhanced · " + (state.report.model || "Gemini");
    }
    if (state.report.source === "fallback") return "Built-in · AI unavailable";
    return "Built-in report";
  }

  function generateStaticReport() {
    if (!state.stats) return;
    const data = buildReportData();
    state.report = {
      data,
      markdown: staticReportMarkdown(data),
      source: "builtin",
      model: null,
      error: null,
      generatedAt: new Date(),
    };
    renderReport();
  }

  function renderReport() {
    const report = state.report;
    if (!report || !report.data) return;
    const data = report.data;
    $("#reportCard").classList.remove("hidden");
    $("#reportMeta").textContent =
      data.label + " · analysed " + analysedText(data) + " · " +
      data.windows.toLocaleString() + " windows";
    const badge = $("#reportBadge");
    badge.className = "report-badge " + report.source;
    badge.textContent = reportSourceLabel();

    const ahiText = data.ahiEstimated ? data.ahi.toFixed(1) : "–";
    const ahiFoot = data.ahiEstimated
      ? data.severityLabel + " · events/hour"
      : "needs ≥2 min";
    $("#reportMetrics").innerHTML =
      "<div class=\"report-stat\"><span>Estimated AHI</span><b>" + ahiText +
      "</b><small>" + ahiFoot + "</small></div>" +
      "<div class=\"report-stat\"><span>Detected events</span><b>" +
      data.events.toLocaleString() + "</b><small>gap-merged · ≥10 s</small></div>" +
      "<div class=\"report-stat\"><span>Flagged windows</span><b>" +
      data.positives.toLocaleString() + "</b><small>" +
      (data.windows ? ((data.positives / data.windows) * 100).toFixed(1) : "0.0") +
      "% of " + data.windows.toLocaleString() + "</small></div>" +
      "<div class=\"report-stat\"><span>Mean probability</span><b>" +
      data.meanProb.toFixed(2) + "</b><small>peak " + data.peakProb.toFixed(2) +
      "</small></div>";

    const hourly = $("#reportHourly");
    if (data.hourly && data.hourly.length) {
      hourly.innerHTML = hourlyChartHtml(data.hourly);
      hourly.classList.remove("hidden");
    } else {
      hourly.innerHTML = "";
      hourly.classList.add("hidden");
    }

    $("#reportBody").innerHTML = renderMarkdown(report.markdown);
    const error = $("#reportError");
    if (report.error) {
      error.textContent = report.error;
      error.classList.remove("hidden");
    } else {
      error.textContent = "";
      error.classList.add("hidden");
    }
    $("#reportGenerated").textContent =
      "Generated " + report.generatedAt.toLocaleString() +
      " · audio never uploaded";
  }

  function hourlyChartHtml(hourly) {
    let maxAhi = 5;
    for (const h of hourly) if (h.ahi > maxAhi) maxAhi = h.ahi;
    const bars = hourly.map((h) => {
      const sev = h.ahi < 5 ? "normal" : h.ahi < 15 ? "mild" :
        h.ahi < 30 ? "moderate" : "severe";
      const pct = Math.max(2, Math.min(100, (h.ahi / maxAhi) * 100));
      const title = "Hour " + h.hour + ": " + h.events + " event" +
        (h.events === 1 ? "" : "s") + " started, AHI " + h.ahi.toFixed(1) +
        ", " + h.flagged + "/" + h.windows + " windows flagged";
      return "<div class=\"hourly-col\" title=\"" + escapeHtml(title) + "\">" +
        "<span class=\"hourly-bar-wrap\"><span class=\"hourly-bar " + sev +
        "\" style=\"height:" + pct.toFixed(1) + "%\"></span></span>" +
        "<span class=\"hourly-label\">" + h.hour + "</span></div>";
    }).join("");
    return "<div class=\"hourly-head\"><b>Hour-by-hour estimate</b>" +
      "<span>" + hourly.length + " h · bars show events started per hour " +
      "(AHI scale 0–" + Math.ceil(maxAhi) + ")</span></div>" +
      "<div class=\"hourly-bars\">" + bars + "</div>";
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function inlineMd(text) {
    let s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    return s;
  }

  function renderMarkdown(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let list = null;
    let table = null;
    let para = [];
    const closeList = () => {
      if (list) { out.push("</" + list + ">"); list = null; }
    };
    const closeTable = () => {
      if (!table) return;
      const rows = table.rows;
      if (rows.length) {
        out.push("<div class=\"md-table-wrap\"><table><thead><tr>" +
          rows[0].map((c) => "<th>" + inlineMd(c) + "</th>").join("") +
          "</tr></thead><tbody>");
        for (let r = 1; r < rows.length; r++) {
          out.push("<tr>" + rows[r].map((c) => "<td>" + inlineMd(c) + "</td>")
            .join("") + "</tr>");
        }
        out.push("</tbody></table></div>");
      }
      table = null;
    };
    const flushPara = () => {
      if (para.length) {
        out.push("<p>" + inlineMd(para.join(" ")) + "</p>");
        para = [];
      }
    };
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) { flushPara(); closeList(); closeTable(); continue; }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) {
        flushPara(); closeList(); closeTable();
        const level = Math.min(4, h[1].length + 1);
        out.push("<h" + level + ">" + inlineMd(h[2]) + "</h" + level + ">");
        continue;
      }
      if (line.startsWith("|")) {
        flushPara(); closeList();
        const cells = line.replace(/^\|/, "").replace(/\|$/, "")
          .split("|").map((c) => c.trim());
        if (!table) table = { rows: [] };
        if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue;
        table.rows.push(cells);
        continue;
      }
      closeTable();
      const bullet = line.match(/^[-*]\s+(.*)$/);
      if (bullet) {
        flushPara();
        if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
        out.push("<li>" + inlineMd(bullet[1]) + "</li>");
        continue;
      }
      const numbered = line.match(/^\d+\.\s+(.*)$/);
      if (numbered) {
        flushPara();
        if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
        out.push("<li>" + inlineMd(numbered[1]) + "</li>");
        continue;
      }
      if (line.startsWith(">")) {
        flushPara(); closeList();
        out.push("<blockquote>" + inlineMd(line.slice(1).trim()) +
                 "</blockquote>");
        continue;
      }
      closeList();
      para.push(line);
    }
    flushPara(); closeList(); closeTable();
    return out.join("\n");
  }

  function geminiPayload(data) {
    const payload = {
      minutes_analysed: round1(data.analyzedSec / 60),
      recording_minutes: round1(data.recordingSec / 60),
      estimated_AHI_events_per_hour:
        data.ahiEstimated ? round1(data.ahi) : null,
      AHI_category: data.ahiEstimated ? data.severityLabel : null,
      ahi_note: data.ahiEstimated ? null :
        "AHI is not estimated because the analysed clip is shorter than 2 minutes.",
      detected_apnea_like_events: data.events,
      flagged_windows: data.positives,
      total_windows: data.windows,
      mean_apnea_probability: Number(data.meanProb.toFixed(3)),
      peak_apnea_probability: Number(data.peakProb.toFixed(3)),
      longest_detected_event_seconds: Math.round(data.longestEventSec),
      window_seconds: data.winSec,
      hop_seconds: data.hopSec,
      decision_threshold: Number(data.threshold.toFixed(3)),
      model: data.model,
      context_tta: data.tta,
      analysed_with: "audio-only screening, 4 kHz model input",
      severity_scale: {
        Normal: "< 5", Mild: "5-15", Moderate: "15-30", Severe: "> 30",
      },
      disclaimer: GEMINI_DISCLAIMER,
    };
    if (data.hourly) {
      payload.hourly_profile = data.hourly.map((h) => ({
        hour: h.hour,
        events_started: h.events,
        event_starts_per_hour: round1(h.ahi),
        flagged_windows: h.flagged,
        windows: h.windows,
        mean_apnea_probability: Number(h.meanProb.toFixed(3)),
      }));
    }
    return payload;
  }

  function geminiSystemPrompt() {
    return "You are a careful clinical documentation assistant helping " +
      "translate the output of a research-grade, AUDIO-ONLY sleep-apnea " +
      "SCREENING tool into plain language for a patient to discuss with a " +
      "clinician.\n\n" +
      "STRICT RULES — follow every one:\n" +
      "1. Use ONLY the numbers in the provided JSON. Never invent, round wildly, " +
      "or add figures, timestamps, snoring percentages, pause durations, or " +
      "findings that are not given.\n" +
      "2. Do NOT exaggerate. No words like 'alarming', 'dangerous', 'severe " +
      "emergency', 'life-threatening'. State findings plainly and calmly.\n" +
      "3. Do NOT diagnose and do NOT prescribe treatment or medication. You may " +
      "mention general, widely-accepted lifestyle topics (sleep position, " +
      "weight, alcohol, sleep hygiene) as things to discuss with a doctor, " +
      "phrased as options, not instructions.\n" +
      "4. If estimated_AHI_events_per_hour is null, say the clip is too short " +
      "for an AHI estimate and keep the report at the window level.\n" +
      "5. If the estimated AHI is in the normal range, say so plainly and do not " +
      "manufacture concern.\n" +
      "6. Make clear this is a SCREENING estimate from sound only, not a medical " +
      "diagnosis, and that only a sleep study / clinician can diagnose.\n" +
      "7. Keep the whole report under about 280 words.\n\n" +
      "Return GitHub-flavoured markdown with exactly these headings:\n" +
      "## Summary\n## Key Findings\n## What This May Mean\n" +
      "## Suggested Next Steps (discuss with a clinician)\n## Important Note";
  }

  function geminiInput(payload) {
    return geminiSystemPrompt() +
      "\n\n---\n\nHere is the analysis data:\n\n```json\n" +
      JSON.stringify(payload, null, 2) +
      "\n```\n\nWrite the patient-facing report now, following every rule.";
  }

  async function describeHttp(res) {
    let detail = "";
    try {
      const text = await res.text();
      try {
        const json = JSON.parse(text);
        detail = (json.error && json.error.message) || text;
      } catch (err) {
        detail = text;
      }
    } catch (err) { /* ignore */ }
    detail = String(detail || "").replace(/\s+/g, " ").trim().slice(0, 240);
    return "HTTP " + res.status + (detail ? " — " + detail : "");
  }

  function textFromInteraction(data) {
    if (data && data.output_text) return String(data.output_text).trim();
    const parts = [];
    for (const step of (data && data.steps) || []) {
      if (step.type && step.type !== "model_output") continue;
      for (const item of step.content || []) {
        if ((!item.type || item.type === "text") && item.text) {
          parts.push(item.text);
        }
      }
    }
    return parts.join("\n").trim();
  }

  function textFromGenerate(data) {
    const parts = [];
    for (const cand of (data && data.candidates) || []) {
      for (const part of (cand.content && cand.content.parts) || []) {
        if (part.text) parts.push(part.text);
      }
    }
    return parts.join("\n").trim();
  }

  async function callGeminiReport(apiKey, model, payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 75000);
    const headers = {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey,
    };
    let firstError = "";
    try {
      // Primary interface: Interactions API. Note: the Python server pins the
      // Api-Revision header, but Google's CORS preflight rejects that custom
      // header in a browser, so the static page sends the request without it
      // and falls back to generateContent when the endpoint wants more.
      try {
        const res = await fetch(INTERACTIONS_URL, {
          method: "POST",
          headers,
          body: JSON.stringify({ model, input: geminiInput(payload) }),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(await describeHttp(res));
        const data = await res.json();
        const text = textFromInteraction(data);
        if (!text) throw new Error("the Interactions response contained no text");
        return text;
      } catch (err) {
        firstError = err && err.message ? err.message : String(err);
        console.warn("Gemini Interactions fallback:", firstError);
      }

      // Legacy fallback: models/{model}:generateContent.
      const url = LEGACY_URL.replace("{model}", encodeURIComponent(model));
      const res = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: geminiSystemPrompt() }] },
          contents: [{
            role: "user",
            parts: [{ text: "Here is the analysis data:\n\n```json\n" +
              JSON.stringify(payload, null, 2) +
              "\n```\n\nWrite the patient-facing report now, following every rule." }],
          }],
          generationConfig: { temperature: 0.2, maxOutputTokens: 1024 },
        }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(await describeHttp(res));
      const data = await res.json();
      const text = textFromGenerate(data);
      if (!text) throw new Error("the generateContent response contained no text");
      return text;
    } finally {
      clearTimeout(timer);
    }
  }

  function saveGeminiKey(key) {
    try {
      if (key) localStorage.setItem(GEMINI_KEY_STORAGE, key);
      else localStorage.removeItem(GEMINI_KEY_STORAGE);
    } catch (err) { /* private mode */ }
  }

  function saveGeminiModel(model) {
    try { localStorage.setItem(GEMINI_MODEL_STORAGE, model); } catch (err) { /* */ }
  }

  function updateGeminiHint() {
    const key = ($("#geminiKey").value || "").trim();
    $("#geminiHint").textContent = key
      ? "Key saved in this browser only. Only summary numbers are sent — never audio."
      : "Optional. The built-in report is always generated on this device.";
  }

  function showReportError(message) {
    const box = $("#reportError");
    box.textContent = message;
    box.classList.remove("hidden");
  }

  async function enhanceWithGemini() {
    if (!state.report || !state.report.data || state.reportBusy) return;
    const key = ($("#geminiKey").value || "").trim();
    if (!key) {
      showReportError("Add a Gemini API key first, or keep using the built-in report.");
      $("#geminiKey").focus();
      return;
    }
    const model = $("#geminiModel").value || GEMINI_MODELS[0];
    const data = state.report.data;
    saveGeminiKey(key);
    saveGeminiModel(model);
    updateGeminiHint();
    clearReportError();
    setReportBusy(true);
    try {
      const text = await callGeminiReport(key, model, geminiPayload(data));
      if (!state.report || state.report.data !== data) return;
      state.report.markdown = text;
      state.report.source = "gemini";
      state.report.model = model;
      state.report.error = null;
      state.report.generatedAt = new Date();
      renderReport();
    } catch (err) {
      console.error(err);
      if (!state.report || state.report.data !== data) return;
      const msg = err && err.message ? err.message : String(err);
      state.report.markdown = staticReportMarkdown(state.report.data);
      state.report.source = "fallback";
      state.report.model = null;
      state.report.error = "Gemini was unavailable (" + msg + "). The " +
        "built-in report is shown; it was generated entirely on this device.";
      state.report.generatedAt = new Date();
      renderReport();
    } finally {
      setReportBusy(false);
    }
  }

  function clearReportError() {
    const box = $("#reportError");
    box.textContent = "";
    box.classList.add("hidden");
  }

  function setReportBusy(busy) {
    state.reportBusy = busy;
    const btn = $("#geminiBtn");
    btn.disabled = busy;
    btn.textContent = busy ? "Asking Gemini…" : "Enhance with Gemini";
  }

  function restoreStaticReport() {
    if (!state.report || !state.report.data) return;
    state.report.markdown = staticReportMarkdown(state.report.data);
    state.report.source = "builtin";
    state.report.model = null;
    state.report.error = null;
    state.report.generatedAt = new Date();
    renderReport();
  }

  function reportFileStamp() {
    return new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  }

  function downloadReport() {
    if (!state.report || !state.report.data) return;
    const data = state.report.data;
    const source = reportSourceLabel() +
      (state.report.source === "gemini" ? "" : " (deterministic template)");
    const value = (v) => String(v).replace(/\|/g, "\\|");
    const lines = [
      "# Anapneo screening report",
      "",
      "| Field | Value |",
      "|---|---|",
      "| Recording | " + value(data.label) + " |",
      "| Recording length | " + value(fmtDuration(data.recordingSec)) + " |",
      "| Analysed | " + value(analysedText(data)) + " |",
      "| Windows | " + value(data.windows.toLocaleString() + " × " +
        data.winSec + " s, " + data.hopSec + " s hop") + " |",
      "| Estimated AHI | " + value(data.ahiEstimated
        ? data.ahi.toFixed(1) + " events/hour (" + data.severityLabel + ")"
        : "not estimated (clip under 2 minutes)") + " |",
      "| Events | " + value(data.events.toLocaleString() +
        " gap-merged, ≥10 s") + " |",
      "| Flagged windows | " + value(data.positives.toLocaleString() +
        " / " + data.windows.toLocaleString()) + " |",
      "| Mean / peak probability | " + value(data.meanProb.toFixed(3) + " / " +
        data.peakProb.toFixed(3)) + " |",
      "| Model | " + value(data.model.toUpperCase() +
        (data.tta ? " + context TTA" : "")) + " |",
      "| Threshold | " + value(data.threshold.toFixed(3)) + " |",
      "| Report source | " + value(source) + " |",
      "",
      state.report.markdown,
      "",
      "---",
      "Generated " + new Date().toISOString() + " by the static Anapneo " +
        "browser demo. Audio stayed on the device.",
      "",
    ];
    const blob = new Blob([lines.join("\n")], {
      type: "text/markdown;charset=utf-8",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "anapneo_report_" + reportFileStamp() + ".md";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }

  function printReport() {
    if (!state.report || !state.report.data) return;
    const data = state.report.data;
    const source = reportSourceLabel();
    const ahi = data.ahiEstimated
      ? data.ahi.toFixed(1) + " /h · " + data.severityLabel
      : "Not estimated (clip under 2 min)";
    const html = [
      "<div class=\"print-head\">",
      "<div><div class=\"print-brand\">Anapneo</div>",
      "<h1>Audio-only sleep-apnea screening report</h1>",
      "<p class=\"print-meta\">" + escapeHtml(data.label) + " · " +
        escapeHtml(analysedText(data)) + " · " +
        data.windows.toLocaleString() + " windows</p></div>",
      "<div class=\"print-badge\">" + escapeHtml(source) + "</div>",
      "</div>",
      "<div class=\"print-metrics\">",
      "<div><span>Estimated AHI</span><b>" + escapeHtml(ahi) + "</b></div>",
      "<div><span>Events</span><b>" + data.events.toLocaleString() + "</b></div>",
      "<div><span>Flagged windows</span><b>" + data.positives.toLocaleString() +
        "</b></div>",
      "<div><span>Mean probability</span><b>" + data.meanProb.toFixed(2) +
        "</b></div>",
      "</div>",
      "<div class=\"print-body\">" + renderMarkdown(state.report.markdown) + "</div>",
      "<div class=\"print-foot\">Generated " +
        escapeHtml(new Date().toLocaleString()) +
        " · " + escapeHtml(GEMINI_DISCLAIMER) + "</div>",
    ].join("");
    $("#printArea").innerHTML = html;
    window.print();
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
        "All " + n.toLocaleString() + " windows stayed below the " +
        state.threshold.toFixed(2) + " threshold. This is a screening signal, " +
        "not a diagnosis.";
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
        stats.positives.toLocaleString() + " of " + n.toLocaleString() +
        " windows crossed the " + state.threshold.toFixed(2) + " threshold; " +
        stats.events.length.toLocaleString() + " gap-merged event" +
        (stats.events.length === 1 ? "" : "s") + " → estimated AHI " +
        stats.ahi.toFixed(1) + "/h over " + fmtDuration(state.analysisDuration) + ".";
    }

    // KPIs
    $("#kpiAhi").textContent = longEnough ? stats.ahi.toFixed(1) : "–";
    $("#kpiAhiBadge").textContent = longEnough ? SEVERITY[severity].label : "needs ≥2 min";
    $("#kpiAhiBadge").className = "badge " + (longEnough ? SEVERITY[severity].cls : "muted");
    $("#kpiEvents").textContent = stats.events.length.toLocaleString();
    $("#kpiEventsFoot").textContent = "gap-merged · ≥" +
      state.meta.min_event_sec + " s";
    $("#kpiFlagged").textContent = stats.positives.toLocaleString();
    $("#kpiFlaggedFoot").textContent = pct.toFixed(0) + "% of " +
      n.toLocaleString() + " windows";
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
      "Analysed " + fmtDuration(state.analysisDuration) +
      (state.duration > state.analysisDuration + 0.5
        ? " of " + fmtDuration(state.duration)
        : "") +
      " · " + n.toLocaleString() + " windows · " +
      state.selectedModel.toUpperCase() +
      (state.tta ? " + TTA" : " without TTA");

    renderEvents();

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
    generateStaticReport();
  }

  function renderEvents() {
    if (!state.stats) return;
    const list = $("#eventList");
    const events = state.stats.events;
    list.innerHTML = "";
    if (!events.length) {
      if (state.stats.positives) {
        list.innerHTML = "<div class=\"event-empty\">Flagged windows were isolated " +
          "(&lt; " + state.meta.min_event_sec + " s), so no event was counted.</div>";
      } else {
        list.innerHTML = "<div class=\"event-empty\">No event-level detections above " +
          "the current threshold.</div>";
      }
      return;
    }
    const total = events.length;
    const shown = state.showAllEvents ? total : Math.min(total, EVENT_LIMIT);
    for (let e = 0; e < shown; e++) {
      const [a, b] = events[e];
      const t0 = state.windowStarts[a];
      const t1 = state.windowStarts[b - 1] + state.meta.win_sec;
      const btn = document.createElement("button");
      btn.className = "event-chip";
      btn.innerHTML =
        "<span class=\"event-num\">" + (e + 1) + "</span>" +
        "<span><b>" + fmtTime(t0) + " – " + fmtTime(t1) + "</b>" +
        "<small>click to inspect &amp; play</small></span>";
      btn.addEventListener("click", () => {
        // The chip's window index is in the full events list; keep the anchor.
        selectWindow(a, true);
        $("#windowPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      list.appendChild(btn);
    }
    if (total > EVENT_LIMIT) {
      const more = document.createElement("button");
      more.className = "event-more";
      more.textContent = state.showAllEvents
        ? "Show fewer events"
        : "+ " + (total - EVENT_LIMIT).toLocaleString() +
          " more events · show all";
      more.addEventListener("click", () => {
        state.showAllEvents = !state.showAllEvents;
        renderEvents();
      });
      list.appendChild(more);
    }
  }

  function getWindowMel(index) {
    if (state.featureCache.has(index)) {
      const hit = state.featureCache.get(index);
      state.featureCache.delete(index);
      state.featureCache.set(index, hit);
      return hit;
    }
    const sr = state.meta.sample_rate;
    const a = Math.round(state.windowStarts[index] * sr);
    const b = Math.min(a + Math.round(state.meta.win_sec * sr),
                       state.mono4k.length);
    const feature = state.extractor.logMel(state.mono4k.subarray(a, b));
    state.featureCache.set(index, feature);
    if (state.featureCache.size > MAX_CACHED_MELS) {
      state.featureCache.delete(state.featureCache.keys().next().value);
    }
    return feature;
  }

  function selectWindow(index, play) {
    if (!state.probs || !state.windowStarts.length) return;
    if (!play) stopPlayback();
    state.selectedIndex = Math.max(0, Math.min(index, state.probs.length - 1));
    const i = state.selectedIndex;
    const p = state.probs[i];
    const flagged = state.stats && state.stats.labels[i];
    const t0 = state.windowStarts[i];
    const t1 = t0 + state.meta.win_sec;
    $("#windowTitle").textContent = "Window " + (i + 1).toLocaleString() +
      " of " + state.probs.length.toLocaleString() + " · " +
      fmtTime(t0) + " – " + fmtTime(t1);
    const pill = $("#windowProb");
    pill.textContent = "p = " + p.toFixed(3);
    pill.className = "prob-pill " + (flagged ? "danger" : "safe");
    $("#windowFlag").textContent = flagged ? "FLAGGED" : "normal";
    $("#windowFlag").className = "flag " + (flagged ? "danger" : "safe");
    drawMel(i);
    drawTimeline();
    if (play) playWindow(t0, state.meta.win_sec);
  }

  function tidyTicks(totalSec, plotW) {
    const steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200,
                   14400, 21600, 43200];
    const maxLabels = Math.max(4, Math.floor(plotW / 70));
    for (const s of steps) {
      if (totalSec / s <= maxLabels) return s;
    }
    return steps[steps.length - 1];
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

    // Window bands. At full-night scale they are thinner than a pixel, so
    // merge consecutive flagged windows into spans instead.
    if (step >= 2) {
      for (let i = 0; i < n; i++) {
        const flag = state.stats && state.stats.labels[i];
        const x = padL + i * step;
        ctx.fillStyle = flag ? "rgba(239,68,68,0.13)" : "rgba(16,185,129,0.06)";
        ctx.fillRect(x, padT, Math.max(1, step), plotH);
      }
    } else {
      let run = -1;
      for (let i = 0; i <= n; i++) {
        const flag = i < n && state.stats && state.stats.labels[i];
        if (flag && run < 0) run = i;
        if (!flag && run >= 0) {
          ctx.fillStyle = "rgba(239,68,68,0.22)";
          ctx.fillRect(padL + run * step, padT,
                       Math.max(1, (i - run) * step), plotH);
          run = -1;
        }
      }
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

    // Dots for flagged windows (skip when they would form a solid red band).
    if (step >= 4) {
      for (let i = 0; i < n; i++) {
        if (!(state.stats && state.stats.labels[i])) continue;
        const x = padL + (i + 0.5) * step;
        const y = padT + plotH * (1 - probs[i]);
        ctx.beginPath();
        ctx.arc(x, y, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = "#ef4444";
        ctx.fill();
      }
    }

    // Selected window
    const span = Math.max(2, step);
    const sx = padL + state.selectedIndex * step + (step - span) / 2;
    ctx.strokeStyle = "#0b2545";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(sx + 0.5, padT + 0.5, span - 1, plotH - 1);

    // X labels — adaptive for multi-hour recordings.
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.font = "10px system-ui, sans-serif";
    const totalSec = state.windowStarts[n - 1] + state.meta.win_sec;
    const labelEvery = tidyTicks(totalSec, plotW);
    for (let t = 0; t <= totalSec + 0.1; t += labelEvery) {
      const x = padL + (t / totalSec) * plotW;
      if (x > W - padR + 1) break;
      ctx.fillText(fmtTime(t), Math.min(W - padR - 12, Math.max(padL + 12, x)),
                   H - 6);
      if (labelEvery >= 600) {
        ctx.strokeStyle = "rgba(148,163,184,0.18)";
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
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
    if (!canvas || !state.probs) return;
    let win;
    try {
      win = getWindowMel(index);
    } catch (err) {
      console.error(err);
      return;
    }
    if (!win) return;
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
    const btn = $("#playWindowBtn");
    if (btn) btn.textContent = "▶ Play this window";
  }

  function upsampleLinear(samples, srcRate, dstRate) {
    const outLen = Math.max(1, Math.round(samples.length * dstRate / srcRate));
    const out = new Float32Array(outLen);
    const ratio = srcRate / dstRate;
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const j = Math.floor(pos);
      const f = pos - j;
      const a = samples[j] || 0;
      const b = j + 1 < samples.length ? samples[j + 1] : a;
      out[i] = a + (b - a) * f;
    }
    return out;
  }

  function playWindow(start, duration) {
    if (!state.mono4k) return;
    const ctx = ensurePlayCtx();
    stopPlayback();
    const sr = state.meta.sample_rate;
    const a = Math.max(0, Math.floor(start * sr));
    const len = Math.min(Math.round(duration * sr), state.mono4k.length - a);
    if (len <= 0) return;
    let src;
    try {
      const buffer = ctx.createBuffer(1, len, sr);
      buffer.copyToChannel(state.mono4k.subarray(a, a + len), 0);
      src = ctx.createBufferSource();
      src.buffer = buffer;
    } catch (err) {
      // Older browsers may reject a 4 kHz AudioBuffer; fall back to a 48 kHz
      // linearly upsampled copy of the same window (playback only).
      try {
        const outRate = 48000;
        const data = upsampleLinear(state.mono4k.subarray(a, a + len), sr, outRate);
        const buffer = ctx.createBuffer(1, data.length, outRate);
        buffer.copyToChannel(data, 0);
        src = ctx.createBufferSource();
        src.buffer = buffer;
      } catch (err2) {
        if (state.audioBuffer) {
          src = ctx.createBufferSource();
          src.buffer = state.audioBuffer;
        } else {
          showError("Playback is not available in this browser, but the " +
                    "analysis is unaffected.");
          return;
        }
      }
    }
    src.connect(ctx.destination);
    if (src.buffer === state.audioBuffer) {
      const dur = Math.min(duration, state.audioBuffer.duration - start);
      if (dur <= 0) return;
      src.start(0, start, dur);
    } else {
      src.start(0);
    }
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
    setBusy(true);
    try {
      await useAudioBuffer(buffer, { label: "Microphone recording" });
    } catch (err) {
      console.error(err);
      showError(err && err.message ? err.message : String(err));
      setBusy(false);
      hideProgress();
    }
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
    $("#viewReportBtn").addEventListener("click", () => {
      $("#reportCard").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("#playWindowBtn").addEventListener("click", () => {
      const i = state.selectedIndex;
      if (state.windowStarts[i] !== undefined) {
        playWindow(state.windowStarts[i], state.meta.win_sec);
      }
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

    // Report controls
    const keyInput = $("#geminiKey");
    keyInput.addEventListener("change", () => {
      saveGeminiKey(keyInput.value.trim());
      updateGeminiHint();
      clearReportError();
    });
    $("#geminiKeyToggle").addEventListener("click", () => {
      const showing = keyInput.type === "text";
      keyInput.type = showing ? "password" : "text";
      $("#geminiKeyToggle").textContent = showing ? "Show" : "Hide";
    });
    $("#geminiKeyForget").addEventListener("click", () => {
      keyInput.value = "";
      saveGeminiKey("");
      updateGeminiHint();
      clearReportError();
    });
    $("#geminiModel").addEventListener("change", (e) => {
      saveGeminiModel(e.target.value);
    });
    $("#geminiBtn").addEventListener("click", enhanceWithGemini);
    $("#staticReportBtn").addEventListener("click", restoreStaticReport);
    $("#downloadReportBtn").addEventListener("click", downloadReport);
    $("#printReportBtn").addEventListener("click", printReport);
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

  async function looksLikeWav(file) {
    if (/\.wav$/i.test(file.name)) return true;
    try {
      const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
      return head.length >= 12 &&
        String.fromCharCode(head[0], head[1], head[2], head[3]) === "RIFF" &&
        String.fromCharCode(head[8], head[9], head[10], head[11]) === "WAVE";
    } catch (err) {
      return false;
    }
  }

  async function loadFile(file) {
    clearError();
    if (!file || state.busy) return;
    setBusy(true);
    try {
      const wav = await looksLikeWav(file);
      if (wav) {
        if (file.size > MAX_WAV_BYTES) {
          throw new Error("That WAV is larger than 2 GB. Export a smaller file " +
                          "or a compressed (M4A/MP3) full-night recording.");
        }
        setProgress("Reading " + file.name + "…", 0.04);
        const decoded = await Anapneo.decodeWavFile(
          file,
          state.meta.sample_rate,
          (f) => setProgress(
            "Streaming " + file.name + " from disk… " + Math.round(f * 100) + "%",
            0.04 + f * 0.26),
          maxAnalysisSec());
        useSamples(decoded, { label: file.name, file });
        return;
      }

      if (file.size > MAX_COMPRESSED_BYTES) {
        throw new Error("That compressed file is larger than 512 MB. For " +
                        "full-night audio, upload the original WAV instead.");
      }
      setProgress("Decoding " + file.name + " in the browser… " +
                  "(long recordings can take a while)", 0.12);
      const buf = await file.arrayBuffer();
      const audio = await Anapneo.decodeAudio(buf, state.meta.sample_rate);
      await useAudioBuffer(audio, { label: file.name, file, browserDecoded: true });
    } catch (err) {
      console.error(err);
      const msg = err && err.message ? err.message : String(err);
      showError("Could not decode that audio file. " + msg +
        " Try WAV, MP3, M4A, OGG or FLAC — WAV is best for long recordings.");
      setBusy(false);
      hideProgress();
    }
  }

  async function loadSample(name) {
    const sample = SAMPLES[name];
    if (!sample || state.busy) return;
    clearError();
    setBusy(true);
    setProgress("Downloading sample excerpt…", 0.05);
    try {
      const bytes = await fetchWithProgress(sample.file,
        (f) => setProgress("Downloading sample excerpt… " +
                           Math.round(f * 100) + "%", 0.05 + f * 0.05));
      setProgress("Decoding sample…", 0.1);
      const audio = await Anapneo.decodeAudio(bytes, state.meta.sample_rate);
      await useAudioBuffer(audio, {
        label: sample.title,
        url: sample.file,
        sample,
        sampleName: name,
        browserDecoded: true,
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

      try {
        const savedKey = localStorage.getItem(GEMINI_KEY_STORAGE);
        const savedModel = localStorage.getItem(GEMINI_MODEL_STORAGE);
        if (savedKey) $("#geminiKey").value = savedKey;
        if (savedModel && GEMINI_MODELS.includes(savedModel)) {
          $("#geminiModel").value = savedModel;
        }
      } catch (err) { /* private mode */ }
      updateGeminiHint();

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
