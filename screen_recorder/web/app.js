/* Frontend ↔ Python bridge for VMSS */

const state = {
  recording: false,
  busy: null, // null | 'countdown' | 'starting' | 'saving' | 'working'
  elapsed: 0,
  timerId: null,
  lastPath: null,
  selected: {
    camera: null,
    mic: null,
    system: null,
  },
  budget: {
    max_seconds: 0,
    max_label: "—",
    free_label: "—",
  },
  devices: {
    display: ":0",
    screen: "1920×1080",
    session: "x11",
    capture_backend: "x11grab",
    cameras: [],
    mics: [],
    systems: [],
    mic: null,
    system: null,
    output_dir: "",
  },
  logs: [],
  logPath: "",
  unreadErrors: 0,
  sync: {
    audioAdvanceMs: 0,
    saved: false,
    requiresReview: false,
  },
  look: {
    shape: "full",
    rounded: false,
    background: "off",
    color: "#241430",
    image: "",
    quality: "auto",
  },
  calibrationTake: false,
  currentView: "sources",
  libraryPreviewRequested: false,
};

const $ = (id) => document.getElementById(id);

function sessionLabel() {
  return state.devices.session === "wayland" ? "Wayland" : "X11";
}

function bridge(action, payload = {}) {
  const msg = JSON.stringify({ action, ...payload });
  if (window.pybridge && typeof window.pybridge === "function") {
    window.pybridge(msg);
    return;
  }
  console.log("bridge", msg);
}

function setStatus(text) {
  $("status").textContent = text;
}

function setBusy(mode, title, detail) {
  state.busy = mode || null;
  const busy = !!state.busy;
  document.body.classList.toggle("is-busy", busy);
  document.body.classList.toggle("is-saving", state.busy === "saving");
  document.body.classList.toggle("is-starting", state.busy === "starting" || state.busy === "countdown");

  const overlay = $("busyOverlay");
  if (overlay) {
    overlay.hidden = !busy;
    if (busy) {
      $("busyTitle").textContent = title || "Working…";
      $("busyDetail").textContent = detail || "Please wait";
    }
  }

  if (state.busy === "saving") {
    const stopLabel = $("btnStop").querySelector(".btn-label");
    if (stopLabel) stopLabel.textContent = "Saving…";
    $("btnStop").disabled = true;
    $("stageLabel").textContent = "Saving…";
    $("sessionChip").textContent = `${sessionLabel()} · saving`;
  } else if (state.busy === "starting" || state.busy === "countdown") {
    const startLabel = $("btnStart").querySelector(".btn-label");
    if (startLabel) startLabel.textContent = state.busy === "countdown" ? "Get ready…" : "Starting…";
    $("btnStart").disabled = true;
  }

  if (title || detail) {
    setStatus(detail || title);
  }
  updateLookCard();
}

function clearBusy() {
  const wasSaving = state.busy === "saving";
  state.busy = null;
  document.body.classList.remove("is-busy", "is-saving", "is-starting");
  const overlay = $("busyOverlay");
  if (overlay) overlay.hidden = true;

  const startLabel = $("btnStart").querySelector(".btn-label");
  if (startLabel) startLabel.textContent = "Start recording";
  const stopLabel = $("btnStop").querySelector(".btn-label");
  if (stopLabel) stopLabel.textContent = "Stop recording";

  if (!state.recording) {
    $("btnStart").disabled = false;
  }
  if (wasSaving && !state.recording) {
    $("btnStop").disabled = true;
  }
  updateLookCard();
}

function formatTime(total) {
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return [h, m, s].map((n) => String(n).padStart(2, "0")).join(":");
}

function formatRemain(seconds) {
  if (!seconds || seconds <= 0) return "0:00 left";
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")} left`;
  return `${m}:${String(s).padStart(2, "0")} left`;
}

function applyBudget(budget) {
  if (!budget) return;
  state.budget = { ...state.budget, ...budget };
  updateCapacityUI();
}

function updateCapacityUI() {
  const max = Math.max(0, state.budget.max_seconds || 0);
  const remain = Math.max(0, max - state.elapsed);
  const fill = $("progressFill");

  if (!state.recording) {
    $("elapsedChip").textContent = "00:00:00";
    fill.style.width = "0%";
    fill.classList.remove("warn", "critical");
    if (max > 0) {
      $("remainChip").textContent = `${state.budget.max_label} available`;
      $("remainChip").title =
        `${state.budget.free_label} free · ~${state.budget.max_label} at current quality`;
    } else {
      $("remainChip").textContent = "Disk full";
      $("remainChip").title = "Not enough free space to record";
    }
    return;
  }

  $("elapsedChip").textContent = formatTime(state.elapsed);
  $("remainChip").textContent = formatRemain(remain);
  $("remainChip").title = `${state.budget.free_label} free when started · auto-stops at limit`;

  const pct = max > 0 ? Math.min(100, (state.elapsed / max) * 100) : 100;
  fill.style.width = `${pct}%`;
  fill.classList.toggle("warn", pct >= 70 && pct < 90);
  fill.classList.toggle("critical", pct >= 90);
}

function tick() {
  state.elapsed += 1;
  $("timer").textContent = formatTime(state.elapsed);
  updateCapacityUI();

  const max = state.budget.max_seconds || 0;
  if (max > 0 && state.elapsed >= max) {
    setStatus("Disk limit reached — stopping recording.");
    bridge("stop");
    if (state.timerId) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
  }
}

function syncCameraPreview() {
  const want =
    !state.recording &&
    !state.lastPath &&
    $("srcCamera").checked &&
    state.selected.camera;
  bridge("camera_preview", {
    on: !!want,
    device: want ? state.selected.camera : null,
    ...cameraEffectPayload(),
  });
  if (!want) {
    $("liveCamera").hidden = true;
    $("viewport").classList.remove("has-camera");
  }
  updateViewportLayout();
}

function syncLivePreview() {
  const want = !state.recording && !state.lastPath;
  bridge("live_preview", { on: want });
  syncCameraPreview();
  if (!want && !state.recording) {
    const img = $("liveScreen");
    img.hidden = true;
    $("viewport").classList.remove("has-live");
  }
  updateViewportLayout();
}

function updateViewportLayout() {
  const screenOn = $("srcScreen").checked;
  const camOn = $("srcCamera").checked;
  $("viewport").classList.toggle("cam-only", camOn && !screenOn);
}
function showRightView(view) {
  const sources = $("panelSources");
  const teleprompter = $("teleprompterPanel");
  const library = $("libraryPanel");
  const shortcuts = $("shortcutsPanel");
  const logs = $("logsPanel");

  sources.hidden = view !== "sources";
  teleprompter.hidden = view !== "teleprompter";
  library.hidden = view !== "library";
  shortcuts.hidden = view !== "shortcuts";
  logs.hidden = view !== "logs";
  state.currentView = view;
  document.body.classList.toggle("teleprompter-view", view === "teleprompter" && !state.recording);
  document.body.classList.toggle("library-view", view === "library" && !state.recording);
  document.body.classList.toggle(
    "utility-view",
    (view === "shortcuts" || view === "logs") && !state.recording,
  );
  document.body.classList.toggle(
    "preview-hidden",
    view !== "sources" && view !== "library" && !state.recording,
  );

  document.querySelectorAll(".rail-btn[data-view]").forEach((b) => b.classList.remove("active"));

  if (view === "teleprompter") {
    document.querySelectorAll('.rail-btn[data-view="teleprompter"]').forEach((n) => n.classList.add("active"));
    setStatus("Paste a formatted script, then start recording.");
  } else if (view === "library") {
    document.querySelectorAll('.rail-btn[data-view="library"]').forEach((n) => n.classList.add("active"));
    state.libraryPreviewRequested = true;
    bridge("list_recordings");
    setStatus("Browse and delete previous recordings.");
  } else if (view === "shortcuts") {
    document.querySelectorAll('.rail-btn[data-view="shortcuts"]').forEach((n) => n.classList.add("active"));
    setStatus("Keyboard shortcuts");
  } else if (view === "logs") {
    document.querySelectorAll('.rail-btn[data-view="logs"]').forEach((n) => n.classList.add("active"));
    state.unreadErrors = 0;
    updateLogBadge();
    bridge("list_logs");
    setStatus("Session diagnostics — copy these if something fails on another PC.");
  } else {
    document.querySelectorAll('.rail-btn[data-view="devices"]').forEach((n) => n.classList.add("active"));
    setStatus(state.lastPath ? `Last take: ${state.lastPath}` : "Ready to capture.");
  }
}

function updateLogBadge() {
  const badge = $("logBadge");
  if (!badge) return;
  const n = state.unreadErrors || 0;
  badge.hidden = n <= 0;
  badge.textContent = n > 99 ? "99+" : String(n);
}

function updateTeleprompterNavBadge() {
  const badge = $("teleprompterNavBadge");
  const editor = $("teleprompterText");
  if (!badge || !editor) return;
  const hasScript = !!editor.innerText.trim();
  badge.hidden = !hasScript;
  $("btnTeleprompter").title = hasScript
    ? "Teleprompter · script ready"
    : "Teleprompter";
}

function renderLogs(entries, path) {
  state.logs = entries || [];
  if (path) state.logPath = path;
  const list = $("logsList");
  const sub = $("logsSub");
  const pathEl = $("logsPath");
  if (pathEl) {
    pathEl.textContent = state.logPath
      ? `Also saved to: ${state.logPath}`
      : "";
  }
  if (sub) {
    const errors = state.logs.filter((e) => e.level === "error").length;
    sub.textContent = state.logs.length
      ? `${state.logs.length} entr${state.logs.length === 1 ? "y" : "ies"} · ${errors} error${errors === 1 ? "" : "s"}`
      : "No issues logged yet";
  }
  list.innerHTML = "";
  if (!state.logs.length) {
    const empty = document.createElement("div");
    empty.className = "logs-empty";
    empty.textContent = "No errors yet. Failures from recording, devices, and ffmpeg will show up here.";
    list.appendChild(empty);
    return;
  }
  // Newest first
  [...state.logs].reverse().forEach((entry) => {
    const row = document.createElement("div");
    row.className = `log-item ${entry.level || "info"}`;
    const head = document.createElement("div");
    head.className = "log-head";
    head.innerHTML = `<span class="log-level"></span><span class="log-time"></span>`;
    head.querySelector(".log-level").textContent = entry.level || "info";
    head.querySelector(".log-time").textContent = entry.time || "";
    const msg = document.createElement("p");
    msg.className = "log-msg";
    msg.textContent = entry.message || "";
    row.appendChild(head);
    row.appendChild(msg);
    if (entry.detail) {
      const detail = document.createElement("pre");
      detail.className = "log-detail";
      detail.textContent = entry.detail;
      row.appendChild(detail);
    }
    list.appendChild(row);
  });
}

function appendLogEntry(entry) {
  if (!entry) return;
  state.logs.push(entry);
  if (entry.level === "error" || entry.level === "warn") {
    const logsOpen = !$("logsPanel").hidden;
    if (!logsOpen) state.unreadErrors += 1;
    updateLogBadge();
  }
  if (!$("logsPanel").hidden) {
    renderLogs(state.logs, state.logPath);
  }
}

function updateVideoControls() {
  const video = $("previewVideo");
  const seek = $("videoSeek");
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  seek.max = String(duration);
  seek.value = String(Math.min(video.currentTime || 0, duration));
  $("videoTime").textContent = `${formatTime(Math.floor(video.currentTime || 0))} / ${formatTime(Math.floor(duration))}`;
  const playButton = $("btnVideoPlay");
  playButton.title = video.paused ? "Play" : "Pause";
  playButton.setAttribute("aria-label", video.paused ? "Play" : "Pause");
  playButton.querySelector(".video-play-icon").hidden = !video.paused;
  playButton.querySelector(".video-pause-icon").hidden = video.paused;
}

function clearPreview() {
  const video = $("previewVideo");
  video.pause();
  video.removeAttribute("src");
  video.load();
  video.hidden = true;
  $("videoControls").hidden = true;
  $("btnClosePreview").hidden = true;
  $("viewport").classList.remove("has-preview");
  $("previewBar").hidden = true;
  $("transportLive").hidden = true;
  state.lastPath = null;
  document.body.classList.toggle(
    "preview-hidden",
    state.currentView !== "sources" && state.currentView !== "library" && !state.recording,
  );
  $("stageLabel").textContent = "Preview · live";
  $("sessionChip").textContent = `${sessionLabel()} · ready`;
  syncLivePreview();
}

function showPreview(payload) {
  const path = payload.path;
  const uri = payload.uri || (path.startsWith("file:") ? path : `file://${path}`);
  state.lastPath = path;
  document.body.classList.toggle(
    "preview-hidden",
    state.currentView !== "sources" && state.currentView !== "library",
  );

  const video = $("previewVideo");
  video.src = uri;
  video.hidden = false;
  $("videoControls").hidden = false;
  $("btnClosePreview").hidden = false;
  $("viewport").classList.add("has-preview");
  $("viewport").classList.remove("has-live", "has-camera");
  $("liveScreen").hidden = true;
  $("liveCamera").hidden = true;
  $("previewBar").hidden = false;
  $("transportLive").hidden = true;

  const name = path.split("/").pop() || "recording.mp4";
  $("previewName").textContent = name;
  $("previewPath").textContent = path;
  $("stageLabel").textContent = "Preview · last take";
  $("sessionChip").textContent = `${sessionLabel()} · saved`;

  bridge("live_preview", { on: false });
  bridge("camera_preview", { on: false, device: null });

  video.onloadeddata = () => {
    video.currentTime = 0;
    updateVideoControls();
    video.play().catch(() => {});
  };
  video.onplay = updateVideoControls;
  video.onpause = updateVideoControls;
  video.ontimeupdate = updateVideoControls;
  video.onerror = () => {
    setStatus("Preview failed to load — you can still open the file from disk.");
  };
}

function setRecordingUI(on) {
  state.recording = on;
  document.body.classList.toggle("is-recording", on);
  document.body.classList.toggle("teleprompter-view", !on && state.currentView === "teleprompter");
  document.body.classList.toggle("library-view", !on && state.currentView === "library");
  document.body.classList.toggle(
    "utility-view",
    !on && (state.currentView === "shortcuts" || state.currentView === "logs"),
  );
  document.body.classList.toggle(
    "preview-hidden",
    !on && state.currentView !== "sources" && state.currentView !== "library" && !state.lastPath,
  );
  $("viewport").classList.toggle("recording", on);
  $("liveDot").classList.toggle("live", on);
  $("btnStart").disabled = on;
  $("btnStop").disabled = !on;
  $("teleprompterBadge").hidden = !(on && $("teleprompterText").innerText.trim());

  if (on) {
    // Clear last-take player without restarting idle preview.
    const video = $("previewVideo");
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.hidden = true;
    $("btnClosePreview").hidden = true;
    $("viewport").classList.remove("has-preview");
    $("previewBar").hidden = true;
    state.lastPath = null;

    bridge("live_preview", { on: false });
    bridge("camera_preview", { on: false, device: null });
    $("liveCamera").hidden = true;
    $("liveCamera").removeAttribute("src");
    $("viewport").classList.remove("has-camera");
    // Keep liveScreen ready — recording composite frames arrive via setLiveFrame.
    $("stageLabel").textContent = "Capture · live";
    $("sessionChip").textContent = `${sessionLabel()} · recording`;
    $("viewportHint").textContent = "Live view of what’s being recorded…";
    $("timer").textContent = "00:00:00";
    $("transportLive").hidden = false;
    // Composite recording preview uses liveScreen full-bleed (includes camera).
    $("viewport").classList.remove("cam-only");
  } else {
    $("transportLive").hidden = true;
    if (!state.lastPath) {
      $("stageLabel").textContent = "Preview · live";
      $("sessionChip").textContent = `${sessionLabel()} · ready`;
      $("viewportHint").textContent =
        "Layer screen, camera, mic & system audio into one take.";
      syncLivePreview();
    }
    updateViewportLayout();
  }

  ["srcScreen", "srcCamera", "srcMic", "srcSystem", "btnBrowse"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    if (id === "srcCamera") {
      el.disabled = on || state.devices.cameras.length === 0;
    } else if (id === "srcMic") {
      el.disabled = on || !(state.devices.mics && state.devices.mics.length);
    } else if (id === "srcSystem") {
      el.disabled = on || !(state.devices.systems && state.devices.systems.length);
    } else if (id === "srcScreen") {
      el.disabled = on;
    } else {
      el.disabled = on;
    }
  });
  ["syncOffset", "btnClapTest", "btnSaveSync", "btnResetSync", "btnUpdate"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = on;
  });
  setChevronsEnabled(!on);
  updateLookCard();
  if (on) {
    state.elapsed = 0;
    updateCapacityUI();
    state.timerId = setInterval(tick, 1000);
  } else if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
}

function shortName(name) {
  if (!name) return "—";
  return name
    .replace(/^alsa_(input|output)\./, "")
    .replace(/\.monitor$/, " (system)")
    .replace(/_/g, " ")
    .slice(0, 42);
}

function isWebcamMic(id) {
  const s = String(id || "").toLowerCase();
  return /webcam|camera|808|general.?webcam/.test(s);
}

function closeAllMenus() {
  ["cam", "mic", "sys"].forEach((key) => {
    const menu = $(`${key}Menu`);
    const chevron = $(`${key}Chevron`);
    const card = chevron && chevron.closest(".source-card");
    if (menu) menu.hidden = true;
    if (chevron) chevron.setAttribute("aria-expanded", "false");
    if (card) card.classList.remove("open");
  });
}

function setChevronsEnabled(enabled) {
  ["camChevron", "micChevron", "sysChevron"].forEach((id) => {
    const el = $(id);
    if (!el || el.hidden) return;
    el.disabled = !enabled;
  });
  if (!enabled) closeAllMenus();
}

function fillDeviceMenu(menuId, chevronId, labelId, items, selectedId, onPick) {
  const menu = $(menuId);
  const chevron = $(chevronId);
  const label = $(labelId);
  menu.innerHTML = "";

  if (!items || items.length === 0) {
    chevron.hidden = true;
    label.textContent = "not found";
    return;
  }

  let selected = items.find((d) => d.id === selectedId) || items[0];
  label.textContent = selected.label;
  chevron.hidden = false;
  chevron.disabled = state.recording;

  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "device-option" + (item.id === selected.id ? " active" : "");
    btn.setAttribute("role", "option");
    btn.textContent = item.label;
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      onPick(item);
      label.textContent = item.label;
      closeAllMenus();
      menu.querySelectorAll(".device-option").forEach((el) => {
        el.classList.toggle("active", el === btn);
      });
    });
    menu.appendChild(btn);
  });
}

function wireChevron(chevronId, menuId) {
  const chevron = $(chevronId);
  const menu = $(menuId);
  chevron.addEventListener("mousedown", (e) => {
    // Keep the parent label from toggling the source checkbox.
    e.preventDefault();
    e.stopPropagation();
  });
  chevron.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (chevron.disabled || chevron.hidden || state.recording) return;
    const willOpen = menu.hidden;
    closeAllMenus();
    if (willOpen) {
      menu.hidden = false;
      chevron.setAttribute("aria-expanded", "true");
      chevron.closest(".source-card").classList.add("open");
    }
  });
}

function applyDevices(data) {
  state.devices = { ...state.devices, ...data };
  if (data.budget) applyBudget(data.budget);
  $("screenMeta").textContent = `${data.display || ":0"} · ${data.screen || ""}`;
  if (data.session === "wayland") {
    $("screenMeta").textContent = "Wayland portal · choose a screen or window when recording starts";
    $("viewportHint").textContent =
      "Wayland safely shares only the source you choose in your desktop’s picker.";
  }
  if (!state.recording && !state.lastPath) {
    $("sessionChip").textContent = `${sessionLabel()} · ready`;
  }
  if (data.session === "wayland" && data.wayland_portal) {
    const missing = Object.entries(data.wayland_portal)
      .filter(([, available]) => !available)
      .map(([name]) => name.replace("_", " "));
    if (missing.length) {
      setStatus(`Wayland recording needs: ${missing.join(", ")}. Run the installer to add them.`);
    }
  }
  $("outPath").value = data.output_dir || "";

  const cameras = (data.cameras || []).map((c) => ({
    id: c.path,
    label: c.name || c.path,
  }));
  const mics = (data.mics || []).map((m) => ({
    id: m.name,
    label: m.label || shortName(m.name),
  }));
  const systems = (data.systems || []).map((s) => ({
    id: s.name,
    label: s.label || shortName(s.name),
  }));

  // Preserve prior selection when still present.
  if (!state.selected.camera || !cameras.some((c) => c.id === state.selected.camera)) {
    state.selected.camera = cameras[0] ? cameras[0].id : null;
  }
  if (!state.selected.mic || !mics.some((m) => m.id === state.selected.mic) || isWebcamMic(state.selected.mic)) {
    // Prefer dedicated mics (e.g. JOUNIVO) — webcam mics often buzz after plug-in.
    const preferred =
      (data.mic && mics.some((m) => m.id === data.mic) && !isWebcamMic(data.mic) ? data.mic : null) ||
      (mics.find((m) => !isWebcamMic(m.id)) || mics[0] || {}).id ||
      null;
    state.selected.mic = preferred;
  }
  if (!state.selected.system || !systems.some((s) => s.id === state.selected.system)) {
    state.selected.system = (data.system && systems.some((s) => s.id === data.system))
      ? data.system
      : (systems[0] ? systems[0].id : null);
  }

  fillDeviceMenu("camMenu", "camChevron", "camMeta", cameras, state.selected.camera, (item) => {
    state.selected.camera = item.id;
    syncCameraPreview();
    requestSyncProfile();
  });
  fillDeviceMenu("micMenu", "micChevron", "micMeta", mics, state.selected.mic, (item) => {
    state.selected.mic = item.id;
    requestSyncProfile();
  });
  fillDeviceMenu("sysMenu", "sysChevron", "sysMeta", systems, state.selected.system, (item) => {
    state.selected.system = item.id;
    requestSyncProfile();
  });

  if (cameras.length) {
    $("srcCamera").disabled = state.recording;
    if (!$("srcCamera").checked && !state.recording) $("srcCamera").checked = true;
  } else {
    $("srcCamera").checked = false;
    $("srcCamera").disabled = true;
    $("camMeta").textContent = "No camera";
  }

  syncCameraPreview();

  if (mics.length) {
    $("srcMic").disabled = state.recording;
    if (!state.recording) $("srcMic").checked = true;
  } else {
    $("srcMic").checked = false;
    $("srcMic").disabled = true;
  }

  if (systems.length) {
    $("srcSystem").disabled = state.recording;
    if (!state.recording) $("srcSystem").checked = true;
  } else {
    $("srcSystem").checked = false;
    $("srcSystem").disabled = true;
  }

  setChevronsEnabled(!state.recording);
  updateViewportLayout();
  updateLookCard();
}

function cameraEffectPayload() {
  return {
    shape: state.look.shape,
    rounded: state.look.rounded,
    background: state.look.background,
    background_color: state.look.color,
    background_image: state.look.image,
    quality: state.look.quality || "auto",
  };
}

function renderLook() {
  document.querySelectorAll("#shapeChips .chip").forEach((chip) => {
    chip.setAttribute("aria-pressed", chip.dataset.shape === state.look.shape ? "true" : "false");
  });
  const rounded = $("btnRounded");
  const roundedRow = $("roundedRow");
  if (rounded) rounded.setAttribute("aria-pressed", state.look.rounded ? "true" : "false");
  if (roundedRow) roundedRow.hidden = state.look.shape === "round";
  document.querySelectorAll("#bgChips .chip").forEach((chip) => {
    chip.setAttribute("aria-pressed", chip.dataset.bg === state.look.background ? "true" : "false");
  });
  document.querySelectorAll("#qualityChips .chip").forEach((chip) => {
    chip.setAttribute("aria-pressed", chip.dataset.quality === (state.look.quality || "auto") ? "true" : "false");
  });
  const qualityRow = $("qualityRow");
  if (qualityRow) qualityRow.hidden = state.look.background === "off";
  const colorRow = $("bgColorRow");
  const imageRow = $("bgImageRow");
  if (colorRow) colorRow.hidden = state.look.background !== "color";
  if (imageRow) imageRow.hidden = state.look.background !== "image";
  const image = $("bgImage");
  if (image) {
    const path = state.look.image || "";
    image.value = path ? path.split("/").pop() : "";
    image.title = path;
  }
  const color = $("bgColor");
  if (color && color.value !== state.look.color) color.value = state.look.color;
}

function updateLookCard() {
  const card = $("lookCard");
  const camera = $("srcCamera");
  if (card) card.hidden = !(camera && camera.checked);
  const locked = state.recording || !!state.busy;
  ["shapeCard", "lookCard"].forEach((id) => {
    const panel = $(id);
    if (!panel) return;
    panel.querySelectorAll("button, input").forEach((el) => {
      el.disabled = locked;
    });
  });
  renderLook();
}

function collectConfig() {
  return {
    include_screen: $("srcScreen").checked,
    include_camera: $("srcCamera").checked,
    include_mic: $("srcMic").checked,
    include_system: $("srcSystem").checked,
    camera_device: state.selected.camera,
    ...cameraEffectPayload(),
    mic_device: state.selected.mic,
    system_device: state.selected.system,
    output_dir: $("outPath").value,
    audio_advance_ms: state.sync.audioAdvanceMs,
    teleprompter_html: $("teleprompterText").innerHTML,
    teleprompter_speed: Number($("teleprompterSpeed").value),
  };
}

function syncProfileConfig() {
  return {
    include_screen: $("srcScreen").checked,
    include_camera: $("srcCamera").checked,
    include_mic: $("srcMic").checked,
    include_system: $("srcSystem").checked,
    camera_device: state.selected.camera,
    mic_device: state.selected.mic,
  };
}

function renderSyncProfile() {
  const value = Number(state.sync.audioAdvanceMs || 0);
  $("syncOffset").value = String(value);
  $("syncValue").textContent = `${value >= 0 ? "+" : ""}${value}ms`;
  $("syncProfileNote").textContent = state.sync.saved
    ? "Saved calibration for this camera, microphone, and capture mode."
    : state.sync.requiresReview
      ? "An old large offset was not applied. Run the direct-mic clap test to repair capture timing."
      : "No saved calibration for this setup — currently using this session’s value.";
}

function saveLook() {
  bridge("save_look", cameraEffectPayload());
}

function requestSyncProfile() {
  if (state.recording) return;
  bridge("get_sync_profile", syncProfileConfig());
}

window.nexus = {
  setDevices(data) {
    applyDevices(data);
    requestSyncProfile();
  },
  setBackgroundImage(path) {
    state.look.image = path || "";
    state.look.background = path ? "image" : state.look.background;
    renderLook();
    syncCameraPreview();
    saveLook();
  },
  setLook(look) {
    if (!look) return;
    state.look.shape = look.shape || "full";
    state.look.rounded = !!look.rounded;
    state.look.background = look.background || "off";
    state.look.color = look.background_color || "#241430";
    state.look.image = look.background_image || "";
    state.look.quality = look.quality || "auto";
    renderLook();
    syncCameraPreview();
  },
  setSyncProfile(profile) {
    state.sync.audioAdvanceMs = Number(profile && profile.audio_advance_ms) || 0;
    state.sync.saved = !!(profile && profile.saved);
    state.sync.requiresReview = !!(profile && profile.requires_review);
    renderSyncProfile();
  },
  setBudget(budget) {
    applyBudget(budget);
  },
  setStatus(text) {
    setStatus(text);
  },
  setBusy(mode, title, detail) {
    if (!mode) {
      clearBusy();
      if (title) setStatus(title);
      return;
    }
    setBusy(mode, title, detail);
  },
  clearBusy() {
    clearBusy();
  },
  setRecordings(items, folder) {
    renderLibrary(items, folder);
  },
  recordingDeleted(path) {
    clearBusy();
    if (state.lastPath === path) {
      clearPreview();
      syncLivePreview();
    }
  },
  recordingsDeleted(paths) {
    clearBusy();
    if (paths && paths.includes(state.lastPath)) {
      clearPreview();
      syncLivePreview();
    }
  },
  setVersion(version) {
    if (!version) return;
    const label = "v" + version;
    const el = $("appVersion");
    if (el) {
      el.textContent = label;
      el.title = "Installed version " + version;
    }
    document.title = "VMSS " + version;
  },
  setHotkeyInfo(info) {
    if (!info) return;
    if (info.label) $("hotkeyKeys").textContent = info.label;
    $("hotkeyStatus").textContent = info.bound
      ? "Hotkey is active while this app is running."
      : state.devices.session === "wayland"
        ? "Global hotkeys are unavailable on Wayland. Use the recording controls or edge indicator."
        : "Hotkey could not be bound (Keybinder missing or already in use).";
  },
  hotkeyToggle() {
    if (state.busy === "saving") return;
    if (state.recording) {
      setBusy("saving", "Saving recording", "Finalizing your take — please wait…");
      bridge("stop");
      return;
    }
    if (state.busy) return;
    if ((state.budget.max_seconds || 0) <= 0) {
      setStatus("Not enough free disk space to record.");
      return;
    }
    setBusy("countdown", "Get ready", "Countdown on screen — recording starts after 3…");
    bridge("start", collectConfig());
  },
  setLiveFrame(uri) {
    const img = $("liveScreen");
    if (!uri || state.lastPath) {
      img.hidden = true;
      if (!state.recording) $("viewport").classList.remove("has-live");
      return;
    }
    // During recording this is the composed take (screen + camera).
    // In cam-only idle mode, screen frames are hidden via CSS.
    if (state.recording || $("srcScreen").checked) {
      img.src = uri;
      img.hidden = false;
      $("viewport").classList.add("has-live");
    } else {
      img.hidden = true;
    }
    if (state.recording) {
      $("liveCamera").hidden = true;
      $("viewport").classList.remove("has-camera");
      $("stageLabel").textContent = "Capture · live";
    } else {
      $("stageLabel").textContent = "Preview · live";
    }
  },
  setLiveCameraFrame(uri) {
    const img = $("liveCamera");
    if (!uri || state.recording || state.lastPath || !$("srcCamera").checked) {
      img.hidden = true;
      $("viewport").classList.remove("has-camera");
      return;
    }
    img.src = uri;
    img.hidden = false;
    $("viewport").classList.add("has-camera");
    updateViewportLayout();
  },
  recordingStarted(path, budget, calibrationTake = false) {
    clearBusy();
    if (budget) applyBudget(budget);
    setRecordingUI(true);
    const avail = state.budget.max_label || "—";
    state.calibrationTake = !!calibrationTake;
    setStatus(calibrationTake
      ? "Clap once clearly in view, then stop this short calibration take."
      : `Recording → ${path} · up to ${avail} on disk`);
  },
  recordingStopped(payload) {
    clearBusy();
    setRecordingUI(false);
    if (payload && payload.ok) {
      setStatus(state.calibrationTake
        ? "Clap test saved. Review it, adjust Audio sync, then save for these devices."
        : `Saved: ${payload.path}`);
      showPreview(payload);
    } else {
      setStatus(payload && payload.error ? payload.error : "Recording stopped.");
      syncLivePreview();
    }
    state.calibrationTake = false;
    bridge("refresh");
  },
  setOutputDir(path) {
    $("outPath").value = path;
    state.devices.output_dir = path;
    bridge("refresh");
  },
  setLogs(entries, path) {
    renderLogs(entries || [], path || "");
    updateLogBadge();
  },
  appendLog(entry) {
    appendLogEntry(entry);
  },
};

function renderLibrary(items, folder) {
  items = items || [];
  const list = $("libraryList");
  list.innerHTML = "";
  $("btnDeleteAllRecordings").disabled = items.length === 0 || !!state.busy;
  $("librarySub").textContent = folder
    ? `${items.length} file${items.length === 1 ? "" : "s"} · ${folder}`
    : "Previous takes in your save folder";

  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "library-empty";
    empty.textContent = "No recordings yet. Capture a take and it will show up here.";
    list.appendChild(empty);
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "library-item";

    const meta = document.createElement("div");
    meta.className = "library-meta";
    meta.innerHTML = `<strong></strong><small></small>`;
    meta.querySelector("strong").textContent = item.name;
    meta.querySelector("small").textContent = `${item.mtime_label} · ${item.size_label}`;

    const actions = document.createElement("div");
    actions.className = "library-actions";

    const play = document.createElement("button");
    play.type = "button";
    play.className = "btn-play-item";
    play.textContent = "Play";
    play.addEventListener("click", () => {
      showPreview({ path: item.path, uri: item.uri, ok: true });
      setStatus(`Playing: ${item.name}`);
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-delete";
    del.textContent = "Delete";
    del.addEventListener("click", () => {
      if (state.busy) return;
      if (!confirm(`Delete ${item.name}?`)) return;
      setBusy("working", "Deleting", `Removing ${item.name}…`);
      bridge("delete_recording", { path: item.path });
    });

    actions.appendChild(play);
    actions.appendChild(del);
    row.appendChild(meta);
    row.appendChild(actions);
    list.appendChild(row);
  });

  if (state.currentView === "library" && state.libraryPreviewRequested && items.length) {
    state.libraryPreviewRequested = false;
    showPreview({ path: items[0].path, uri: items[0].uri, ok: true });
  }
}

$("btnStart").addEventListener("click", () => {
  if (state.busy || state.recording) return;
  if ((state.budget.max_seconds || 0) <= 0) {
    setStatus("Not enough free disk space to record.");
    return;
  }
  setBusy("countdown", "Get ready", "Countdown on screen — recording starts after 3…");
  bridge("start", collectConfig());
});
$("btnStop").addEventListener("click", () => {
  if (!state.recording || state.busy === "saving") return;
  setBusy("saving", "Saving recording", "Finalizing your take — please wait…");
  bridge("stop");
});
$("btnUpdate").addEventListener("click", () => {
  if (state.recording || state.busy) return;
  if (!confirm("Install the latest VMSS? Ubuntu will ask for your password in a window.")) return;
  setBusy(
    "working",
    "Updating VMSS",
    "Downloading the latest version. Approve the password prompt if Ubuntu asks.",
  );
  bridge("update");
});
$("btnRefresh").addEventListener("click", () => {
  if (state.busy) return;
  setBusy("working", "Refreshing", "Updating devices and library…");
  bridge("refresh");
  if (!$("libraryPanel").hidden) bridge("list_recordings");
  setTimeout(() => {
    if (state.busy === "working") clearBusy();
  }, 600);
});
$("btnBrowse").addEventListener("click", () => {
  if (state.busy) return;
  bridge("browse");
});
$("teleprompterSpeed").addEventListener("input", () => {
  $("teleprompterSpeedValue").textContent = `${$("teleprompterSpeed").value} px/s`;
});
$("teleprompterText").addEventListener("input", updateTeleprompterNavBadge);
$("btnStartTeleprompter").addEventListener("click", () => {
  if (state.busy) return;
  const text = $("teleprompterText").innerText.trim();
  if (!text) {
    setStatus("Paste or type a script before starting the teleprompter.");
    return;
  }
  bridge("teleprompter_start", {
    teleprompter_html: $("teleprompterText").innerHTML,
    teleprompter_speed: Number($("teleprompterSpeed").value),
  });
  setStatus("Teleprompter started.");
});

function openLocation() {
  if (!state.lastPath || state.busy) return;
  bridge("open_location", { path: state.lastPath });
}

$("btnClosePreview").addEventListener("click", () => {
  clearPreview();
  setStatus("Back to live preview.");
});
$("previewVideo").addEventListener("click", () => {
  const video = $("previewVideo");
  if (video.paused) {
    video.play().catch(() => setStatus("Could not play this recording."));
  } else {
    video.pause();
  }
});
$("btnVideoPlay").addEventListener("click", () => {
  const video = $("previewVideo");
  if (video.paused) {
    video.play().catch(() => setStatus("Could not play this recording."));
  } else {
    video.pause();
  }
});
$("videoSeek").addEventListener("input", () => {
  const video = $("previewVideo");
  video.currentTime = Number($("videoSeek").value);
  updateVideoControls();
});
$("videoVolume").addEventListener("input", () => {
  $("previewVideo").volume = Number($("videoVolume").value);
});
$("btnVideoFullscreen").addEventListener("click", () => {
  if (!state.lastPath) return;
  bridge("open_fullscreen_player", { path: state.lastPath });
});
$("btnOpenLocation").addEventListener("click", openLocation);

$("btnDeleteTake").addEventListener("click", () => {
  if (!state.lastPath || state.busy) return;
  const name = state.lastPath.split("/").pop() || "this recording";
  if (!confirm(`Delete ${name}?`)) return;
  setBusy("working", "Deleting", `Removing ${name}…`);
  bridge("delete_recording", { path: state.lastPath });
});
$("btnDeleteAllRecordings").addEventListener("click", () => {
  if (state.busy || $("btnDeleteAllRecordings").disabled) return;
  if (!confirm("Delete all recordings in this save folder? This cannot be undone.")) return;
  setBusy("working", "Deleting recordings", "Removing all recordings…");
  bridge("delete_all_recordings");
});

$("srcCamera").addEventListener("change", () => {
  updateViewportLayout();
  updateLookCard();
  syncCameraPreview();
  requestSyncProfile();
});
document.querySelectorAll("#shapeChips .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (chip.disabled) return;
    state.look.shape = chip.dataset.shape || "full";
    renderLook();
    saveLook();
  });
});
$("btnRounded").addEventListener("click", () => {
  if ($("btnRounded").disabled) return;
  state.look.rounded = !state.look.rounded;
  renderLook();
  saveLook();
});
document.querySelectorAll("#bgChips .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (chip.disabled) return;
    const previous = state.look.background;
    state.look.background = chip.dataset.bg || "off";
    if (state.look.background === "image" && !state.look.image) {
      state.look.background = previous;
      renderLook();
      bridge("browse_background");
      return;
    }
    renderLook();
    syncCameraPreview();
    saveLook();
  });
});
document.querySelectorAll("#qualityChips .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (chip.disabled) return;
    state.look.quality = chip.dataset.quality || "auto";
    renderLook();
    syncCameraPreview();
    saveLook();
  });
});
$("bgColor").addEventListener("input", () => {
  state.look.color = $("bgColor").value;
  syncCameraPreview();
  saveLook();
});
$("btnBgImage").addEventListener("click", () => {
  if (state.recording || state.busy) return;
  bridge("browse_background");
});
$("srcScreen").addEventListener("change", () => {
  updateViewportLayout();
  syncLivePreview();
  requestSyncProfile();
});
["srcMic", "srcSystem"].forEach((id) => {
  $(id).addEventListener("change", requestSyncProfile);
});

$("syncOffset").addEventListener("input", () => {
  state.sync.audioAdvanceMs = Number($("syncOffset").value);
  state.sync.saved = false;
  renderSyncProfile();
});
$("btnSaveSync").addEventListener("click", () => {
  if (state.recording || state.busy) return;
  bridge("save_sync_profile", {
    ...syncProfileConfig(),
    audio_advance_ms: state.sync.audioAdvanceMs,
  });
});
$("btnResetSync").addEventListener("click", () => {
  if (state.recording || state.busy) return;
  bridge("reset_sync_profile", syncProfileConfig());
});
$("btnClapTest").addEventListener("click", () => {
  if (state.recording || state.busy) return;
  if (!$("srcCamera").checked || !$("srcMic").checked) {
    setStatus("Turn on Camera and Microphone for a clap test.");
    return;
  }
  // Establish the direct-mic baseline before testing the optional system mix.
  $("srcSystem").checked = false;
  requestSyncProfile();
  setBusy("countdown", "Clap calibration", "After the countdown, clap once clearly in camera view.");
  bridge("start_calibration", collectConfig());
});

wireChevron("camChevron", "camMenu");
wireChevron("micChevron", "micMenu");
wireChevron("sysChevron", "sysMenu");

document.addEventListener("click", (e) => {
  if (!e.target.closest(".source-card")) closeAllMenus();
});

document.querySelectorAll(".rail-btn[data-view]").forEach((el) => {
  el.addEventListener("click", () => {
    const view = el.dataset.view;
    if (view === "library") {
      showRightView("library");
      return;
    }
    if (view === "teleprompter") {
      showRightView("teleprompter");
      return;
    }
    if (view === "shortcuts") {
      showRightView("shortcuts");
      return;
    }
    if (view === "logs") {
      showRightView("logs");
      return;
    }
    showRightView("sources");
    if (view === "devices") {
      setStatus("Toggle sources on the right — refresh if you plugged in a camera.");
    }
  });
});

$("btnCopyLogs").addEventListener("click", async () => {
  if (!state.logs.length) {
    setStatus("Nothing to copy yet.");
    return;
  }
  const text = state.logs
    .map((e) => {
      const head = `[${e.time}] ${String(e.level || "info").toUpperCase()} ${e.message}`;
      return e.detail ? `${head}\n${e.detail}` : head;
    })
    .join("\n\n");
  const full = state.logPath ? `${text}\n\nLog file: ${state.logPath}` : text;
  try {
    await navigator.clipboard.writeText(full);
    setStatus("Logs copied to clipboard.");
  } catch (_err) {
    setStatus("Could not copy — select text from the log file instead.");
  }
});

$("btnClearLogs").addEventListener("click", () => {
  bridge("clear_logs");
});

window.addEventListener("error", (event) => {
  bridge("client_log", {
    level: "error",
    message: event.message || "UI error",
    detail: `${event.filename || ""}:${event.lineno || 0}`,
  });
});
window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  bridge("client_log", {
    level: "error",
    message: "Unhandled UI promise rejection",
    detail: reason && reason.stack ? String(reason.stack) : String(reason),
  });
});

document.addEventListener("DOMContentLoaded", () => {
  updateTeleprompterNavBadge();
  setTimeout(() => bridge("ready"), 50);
});
