"use strict";
const $ = (id) => document.getElementById(id);
const MOCK = new URLSearchParams(location.search).has("mock");
const SUN_SVG = '<circle cx="12" cy="12" r="4" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4m11.4-11.4l1.4-1.4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>';
const MOON_SVG = '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" fill="currentColor"/>';

let defaultThreshold = 0.057;
let threshold = 0.057;
let detectorName = "MTCNN";
let activeModelId = "fsl_paper";
let viewedModelId = "fsl_paper";
let modelCatalog = [];
let sampleCatalog = [];
let activeSample = null;
let lastBlob = null;
let lastResult = null;
let camStream = null;
let camTimer = null;
let busy = false;
const history = [];

// ---------- theme (dark default) ----------
function store(k, v) {
  try {
    if (v !== undefined) localStorage.setItem(k, v);
    return localStorage.getItem(k);
  } catch {
    return null;
  }
}

function applyTheme(mode) {
  const dark = mode !== "light";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme-icon").innerHTML = dark ? SUN_SVG : MOON_SVG;
  store("theme", dark ? "dark" : "light");
}

applyTheme(store("theme") || "dark");

// ---------- privacy mode: blur every face image on screen, scores stay visible ----------
function applyPrivacy(on) {
  document.documentElement.classList.toggle("privacy", on);
  $("privacy").setAttribute("aria-pressed", on ? "true" : "false");
  $("privacy").textContent = on ? "Đang làm mờ khuôn mặt" : "Chế độ quay video";
  store("privacy", on ? "1" : "0");
}
applyPrivacy(store("privacy") === "1");
$("privacy").onclick = () => applyPrivacy(!document.documentElement.classList.contains("privacy"));
$("theme").onclick = () => {
  const cur = document.documentElement.dataset.theme || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
};

// ---------- team popover ----------
function toggleTeam(forceState) {
  const pop = $("team-popover");
  const next = typeof forceState === "boolean" ? forceState : pop.hidden;
  pop.hidden = !next;
  $("team-btn").setAttribute("aria-expanded", next ? "true" : "false");
}

$("team-btn").onclick = (e) => {
  e.stopPropagation();
  toggleTeam();
};

document.addEventListener("click", (e) => {
  if (!$("team-popover").hidden && !e.target.closest(".team-wrap")) {
    toggleTeam(false);
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("team-popover").hidden) {
    toggleTeam(false);
    $("team-btn").focus();
  }
});

function renderTeam(team) {
  if (!team || !Array.isArray(team.members)) return;
  $("team-list").innerHTML = team.members
    .map(
      (m) =>
        `<div class="team-row"><span><span class="team-name">${m.name}</span>` +
        `${m.role === "Trưởng nhóm" ? '<span class="team-role">(Trưởng nhóm)</span>' : ""}</span>` +
        `<span class="mono team-mssv">${m.mssv}</span></div>`
    )
    .join("");
}

// ---------- server info, models, samples ----------
function setStatus(state, text) {
  $("status").className = "pill status " + state;
  $("status-text").textContent = text;
}

function formatDetectorLabel(rawName) {
  if (!rawName) return "MTCNN";
  const lower = String(rawName).toLowerCase();
  if (lower.includes("mtcnn")) return "MTCNN";
  if (lower.includes("cascade") || lower.includes("haar")) return "Haar";
  return String(rawName);
}

function pctStr(val) {
  return (val * 100).toFixed(1) + "%";
}

function renderModels() {
  const el = $("model-seg");
  el.innerHTML = modelCatalog
    .map((m) => {
      const isAct = m.id === viewedModelId;
      return (
        `<button type="button" class="seg ${isAct ? "active" : ""}" ` +
        `data-id="${m.id}" role="radio" aria-checked="${isAct}">${m.short}</button>`
      );
    })
    .join("");

  const viewed = modelCatalog.find((m) => m.id === viewedModelId) || modelCatalog[0];
  const running = modelCatalog.find((m) => m.id === activeModelId) || modelCatalog[0];
  if (viewed) {
    $("model-specs").textContent = viewed.params + ", " + viewed.flops;
    const st = $("model-state");
    st.textContent = viewed.ready ? "Sẵn sàng" : "Chờ trọng số SynthASpoof";
    st.className = "state-tag" + (viewed.ready ? " ready" : "");
  }
  if (running) {
    $("active-model-pill").textContent = running.short;
    $("spec-ckpt").textContent = running.checkpoint;
    $("spec-data").textContent = running.dataset;
    $("spec-thr").textContent = pctStr(running.default_threshold);
  }
}

$("model-seg").onclick = (e) => {
  const btn = e.target.closest(".seg");
  if (!btn) return;
  const chosen = modelCatalog.find((m) => m.id === btn.dataset.id);
  if (!chosen) return;
  viewedModelId = chosen.id;
  if (chosen.ready) {
    activeModelId = chosen.id;
    defaultThreshold = chosen.default_threshold;
    applyThreshold(defaultThreshold);
    renderModels();
    if (!camStream && lastBlob) runUpload(false);
  } else {
    renderModels();
  }
};

function renderSamples() {
  if (!sampleCatalog.length) {
    $("samples-wrap").hidden = true;
    return;
  }
  $("samples-wrap").hidden = false;
  $("samples-grid").innerHTML = sampleCatalog
    .map(
      (s) =>
        `<button type="button" class="sample-btn ${activeSample && activeSample.id === s.id ? "active" : ""}" data-id="${s.id}" title="${s.note}">` +
        `<img src="${s.url}" alt="${s.label}" loading="lazy">` +
        `<span class="sample-label">${s.label}</span></button>`
    )
    .join("");
}

$("samples-grid").onclick = async (e) => {
  const btn = e.target.closest(".sample-btn");
  if (!btn) return;
  const spec = sampleCatalog.find((s) => s.id === btn.dataset.id);
  if (!spec) return;
  activeSample = spec;
  renderSamples();
  try {
    const resp = await fetch(spec.url, { cache: "no-store" });
    const blob = await resp.blob();
    const file = new File([blob], spec.id + ".jpg", { type: blob.type || "image/jpeg" });
    await handleFile(file, spec);
  } catch (err) {
    setStatus("err", "Lỗi tải mẫu: " + err.message);
  }
};

async function loadInfo() {
  if (MOCK) return setStatus("ok", "Chế độ thử");
  try {
    const r = await fetch("/api/info", { cache: "no-store" });
    const info = await r.json();
    defaultThreshold = info.default_threshold;
    threshold = defaultThreshold;
    $("thr").value = threshold;
    detectorName = formatDetectorLabel(info.detector);
    activeModelId = info.active_model || "fsl_paper";
    viewedModelId = activeModelId;
    modelCatalog = info.models || [];
    sampleCatalog = info.samples || [];
    renderTeam(info.team);
    renderModels();
    renderSamples();
    updateThresholdUI();

    const s = info.results;
    $("s-auc").textContent = s.test_auc.toFixed(2) + "%";
    $("s-hter").textContent = s.test_hter_at_default.toFixed(2) + "%";
    $("s-apcer").textContent = s.test_apcer_at_default.toFixed(2) + "%";
    $("s-bpcer").textContent = s.test_bpcer_at_default.toFixed(2) + "%";
    const devRaw = info.device ? String(info.device).toUpperCase() : "OK";
    const devLabel = devRaw === "CUDA" ? "GPU" : devRaw;
    setStatus("ok", "Sẵn sàng (" + devLabel + ")");
  } catch {
    setStatus("err", "Mất kết nối");
  }
}

// ---------- prediction ----------
async function predict(blob) {
  if (MOCK) return mockPredict(blob);
  const cropped = $("cropped").checked;
  const fd = new FormData();
  fd.append("image", blob, "frame.jpg");
  fd.append("threshold", threshold);
  fd.append("cropped", cropped ? "1" : "0");
  fd.append("model_id", activeModelId);
  const r = await fetch("/api/predict", { method: "POST", body: fd });
  if (!r.ok) throw new Error("HTTP " + r.status);
  const data = await r.json();
  data._cropped = cropped;
  data._sample = activeSample ? { ...activeSample } : null;
  return data;
}

async function mockPredict(blob) {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  const s = Math.min(bmp.width, bmp.height) * 0.6;
  const x = (bmp.width - s) / 2;
  const y = (bmp.height - s) / 2.2;
  c.getContext("2d").drawImage(bmp, x, y, s, s, 0, 0, 224, 224);
  const p = Math.round(Math.random() ** 2 * 1000) / 1000;
  await new Promise((r) => setTimeout(r, 200));
  return {
    found: true,
    model_id: activeModelId,
    spoof_prob: p,
    label: p >= threshold ? "spoof" : "live",
    threshold,
    box: [x, y, x + s, y + s],
    size: [bmp.width, bmp.height],
    face_jpeg_b64: c.toDataURL("image/jpeg").split(",")[1],
    latency_ms: 42,
    _cropped: $("cropped").checked,
    _sample: activeSample ? { ...activeSample } : null,
  };
}

// ---------- rendering ----------
function placeBox(boxEl, media, res) {
  if (!res || !res.found) {
    boxEl.hidden = true;
    return;
  }
  const nw = media.naturalWidth || media.videoWidth;
  const nh = media.naturalHeight || media.videoHeight;
  if (!nw) return;
  const rect = media.getBoundingClientRect();
  const parent = boxEl.parentElement.getBoundingClientRect();
  const sx = rect.width / nw;
  const sy = rect.height / nh;
  const [x1, y1, x2, y2] = res.box;
  const boxTop = rect.top - parent.top + y1 * sy;
  Object.assign(boxEl.style, {
    left: rect.left - parent.left + x1 * sx + "px",
    top: boxTop + "px",
    width: (x2 - x1) * sx + "px",
    height: (y2 - y1) * sy + "px",
  });
  const isSpoof = res.spoof_prob >= threshold;
  const conf = isSpoof ? res.spoof_prob : 1 - res.spoof_prob;
  boxEl.classList.toggle("spoof", isSpoof);
  boxEl.classList.toggle("label-inside", boxTop < 28);
  boxEl.dataset.label = (isSpoof ? "SPOOF " : "LIVE ") + pctStr(conf);
  boxEl.hidden = false;
}

function updateThresholdUI() {
  const pct = Math.max(0, Math.min(100, threshold * 100));
  $("meter-thr").style.left = pct.toFixed(2) + "%";
  $("meter-thr-label").textContent = "Ngưỡng " + pctStr(threshold);
  $("thr-val").textContent = pctStr(threshold);
  $("thr-reset").hidden = Math.abs(threshold - defaultThreshold) < 0.0005;
}

function render(res) {
  lastResult = res;
  $("empty").hidden = true;
  $("latency").hidden = !res;
  if (res) $("latency").textContent = res.latency_ms + " ms";

  if (!res.found) {
    $("result").hidden = true;
    $("nofaceMsg").hidden = false;
    return;
  }

  $("nofaceMsg").hidden = true;
  $("result").hidden = false;

  const spoof = res.spoof_prob >= threshold;
  const conf = spoof ? res.spoof_prob : 1 - res.spoof_prob;
  $("verdict").classList.toggle("spoof", spoof);
  $("verdict-label").textContent = spoof ? "SPOOF" : "LIVE";
  $("verdict-sub").textContent = spoof ? "Nghi giả mạo" : "Người thật";
  $("prob").textContent = pctStr(conf);
  $("prob-sub").textContent = spoof ? "Độ tin cậy SPOOF" : "Độ tin cậy LIVE";
  $("meter-fill").style.width = Math.max(0, Math.min(100, res.spoof_prob * 100)).toFixed(2) + "%";
  updateThresholdUI();

  $("face").src = "data:image/jpeg;base64," + res.face_jpeg_b64;
  if (res._sample) {
    const expTag = res._sample.expected === "spoof" ? "SPOOF" : "LIVE";
    $("r-expected").textContent = expTag + " (" + res._sample.attack + ")";
    $("r-expected-row").hidden = false;
  } else {
    $("r-expected-row").hidden = true;
  }
  $("r-spoof-pct").textContent = pctStr(res.spoof_prob);
  const isCropped = Boolean(res._cropped);
  $("r-prep").textContent = isCropped ? "Cắt sẵn, 256px" : detectorName + " 1.3x, 256px";
  $("r-size").textContent = res.size[0] + "x" + res.size[1];
}

function renderHistory() {
  if (!history.length) {
    $("history").innerHTML = "";
    $("history-card").hidden = true;
    return;
  }
  $("history-card").hidden = false;
  $("history").innerHTML = history
    .map((h, idx) => {
      const isSpoof = h.spoof_prob >= threshold;
      const conf = isSpoof ? h.spoof_prob : 1 - h.spoof_prob;
      return (
        `<button type="button" class="hist ${isSpoof ? "spoof" : ""}" data-idx="${idx}" title="Xác suất giả ${pctStr(h.spoof_prob)}">` +
        `<img src="data:image/jpeg;base64,${h.face_jpeg_b64}" alt=""><span>${Math.round(conf * 100)}%</span></button>`
      );
    })
    .join("");
}

function pushHistory(res) {
  if (!res.found) return;
  history.unshift(res);
  history.length = Math.min(history.length, 12);
  renderHistory();
}

$("history").onclick = (e) => {
  const btn = e.target.closest(".hist");
  if (!btn) return;
  const item = history[Number(btn.dataset.idx)];
  if (item) render(item);
};

$("clear").onclick = () => {
  history.length = 0;
  renderHistory();
};

// ---------- upload mode ----------
async function handleFile(file, sampleSpec = null) {
  if (!file || !file.type.startsWith("image/")) return;
  activeSample = sampleSpec;
  renderSamples();
  lastBlob = file;
  const url = URL.createObjectURL(file);
  $("preview").src = url;
  document.querySelector(".drop-empty").hidden = true;
  document.querySelector("#drop .stage").hidden = false;
  $("upload-actions").hidden = false;
  $("sample-meta").textContent = sampleSpec ? sampleSpec.attack + ", " + sampleSpec.note : "Thả ảnh mới hoặc nhấn Ctrl+V";
  await new Promise((r) => ($("preview").onload = r));
  await runUpload(true);
}

async function runUpload(addHistory) {
  if (!lastBlob) return;
  try {
    const res = await predict(lastBlob);
    render(res);
    if (addHistory) pushHistory(res);
    requestAnimationFrame(() => placeBox($("box"), $("preview"), res));
  } catch (e) {
    setStatus("err", "Lỗi phân tích: " + e.message);
  }
}

$("file").onchange = (e) => handleFile(e.target.files[0], null);
$("replace-btn").onclick = () => $("file").click();
const drop = $("drop");
["dragenter", "dragover"].forEach((t) =>
  drop.addEventListener(t, (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((t) =>
  drop.addEventListener(t, (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
  })
);
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0], null));
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("file").click();
  }
});
window.addEventListener("paste", (e) => {
  const f = [...e.clipboardData.files][0];
  if (f) handleFile(f, null);
});

// ---------- webcam mode ----------
async function startCam() {
  activeSample = null;
  renderSamples();
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 960, height: 720, facingMode: "user" },
    });
  } catch {
    $("cam-msg").textContent = "Không mở được webcam. Hãy cấp quyền camera cho trình duyệt.";
    return;
  }
  $("video").srcObject = camStream;
  $("cam-msg").hidden = true;
  $("cam-toggle").textContent = "Tắt webcam";
  $("cam-toggle").className = "pill btn-danger";
  camTimer = setInterval(grabFrame, 800);
}

function stopCam() {
  clearInterval(camTimer);
  camTimer = null;
  if (camStream) camStream.getTracks().forEach((t) => t.stop());
  camStream = null;
  $("vbox").hidden = true;
  $("cam-msg").hidden = false;
  $("cam-msg").textContent = "Bật webcam để kiểm tra trực tiếp";
  $("cam-toggle").textContent = "Bật webcam";
  $("cam-toggle").className = "pill btn-primary";
}

async function grabFrame() {
  const v = $("video");
  if (busy || !v.videoWidth) return;
  busy = true;
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  try {
    const res = await predict(blob);
    render(res);
    placeBox($("vbox"), v, res);
    if (res.found && (!history[0] || Date.now() - (history[0]._t || 0) > 4000)) {
      res._t = Date.now();
      pushHistory(res);
    }
  } catch (e) {
    setStatus("err", "Lỗi phân tích: " + e.message);
  }
  busy = false;
}

$("cam-toggle").onclick = () => (camStream ? stopCam() : startCam());

// ---------- mode switch, threshold, disclosure ----------
document.querySelectorAll(".seg[data-mode]").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".seg[data-mode]").forEach((x) => {
      const on = x === b;
      x.classList.toggle("active", on);
      x.setAttribute("aria-selected", on ? "true" : "false");
    });
    const cam = b.dataset.mode === "webcam";
    $("upload-pane").hidden = cam;
    $("webcam-pane").hidden = !cam;
    if (!cam && camStream) stopCam();
  };
});

function applyThreshold(nextVal) {
  threshold = nextVal;
  $("thr").value = threshold;
  updateThresholdUI();
  renderHistory();
  if (lastResult && lastResult.found) {
    lastResult.label = lastResult.spoof_prob >= threshold ? "spoof" : "live";
    render(lastResult);
    placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult);
  }
}

$("thr").oninput = (e) => applyThreshold(parseFloat(e.target.value));
$("thr-reset").onclick = () => applyThreshold(defaultThreshold);
$("cropped").onchange = () => {
  if (!camStream && lastBlob) runUpload(!lastResult || !lastResult.found);
};

$("model-details").addEventListener("toggle", () => {
  const open = $("model-details").open;
  document.querySelector("#model-details .cta-text").textContent = open ? "Thu gọn" : "Chi tiết";
});

const reflow = () =>
  requestAnimationFrame(() => {
    if (lastResult) {
      placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult);
    }
  });
if ("ResizeObserver" in window) {
  const ro = new ResizeObserver(reflow);
  ro.observe($("preview"));
  ro.observe($("preview").parentElement);
  ro.observe($("video"));
  ro.observe($("video").parentElement);
}
window.addEventListener("resize", reflow);

// ---------- enroll / verify / identify (behind the PAD gate) ----------
let vfMode = "enroll";
let vfThreshold = 0.7;
let vfEnabled = false;

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function currentImageBlob() {
  if (camStream) {
    const v = $("video");
    if (!v.videoWidth) return null;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    return await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
  }
  return lastBlob;
}

function renderGallery(entries) {
  const list = $("vf-list");
  $("vf-names").innerHTML = entries.map((e) => `<option value="${escapeHtml(e.name)}"></option>`).join("");
  if (!entries.length) {
    list.textContent = "Chưa có ai.";
    return;
  }
  list.innerHTML = entries
    .map(
      (e) =>
        `<span class="vf-chip">${escapeHtml(e.name)} <span class="mono">x${e.n_samples}</span>` +
        `<button type="button" data-del="${escapeHtml(e.name)}" title="Xóa">&times;</button></span>`
    )
    .join("");
}

async function loadGallery() {
  if (MOCK) return;
  try {
    const r = await fetch("/api/gallery", { cache: "no-store" });
    const g = await r.json();
    vfEnabled = Boolean(g.enabled);
    $("vf-state").textContent = vfEnabled ? "Sẵn sàng" : "Tắt";
    $("vf-state").className = "state-tag" + (vfEnabled ? " ready" : "");
    $("vf-off").hidden = vfEnabled;
    $("vf-off").textContent = vfEnabled ? "" : "Chưa bật xác thực khuôn mặt: " + g.status;
    $("vf-body").hidden = !vfEnabled;
    vfThreshold = g.match_threshold;
    $("vf-thr").value = vfThreshold;
    $("vf-thr-val").textContent = Number(vfThreshold).toFixed(2);
    $("vf-tmpl").textContent = g.template_bytes + " byte (512 x float32)";
    renderGallery(g.entries || []);
  } catch {
    $("vf-state").textContent = "Lỗi";
  }
}

function setVfMode(mode) {
  vfMode = mode;
  document.querySelectorAll("#vf-mode .seg").forEach((b) => {
    const on = b.dataset.vf === mode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  $("vf-name").hidden = mode === "identify";
  $("vf-run").textContent = mode === "enroll" ? "Đăng ký" : mode === "verify" ? "Xác thực" : "Định danh";
}

const REASONS = {
  ok: "Đã lưu template",
  pad_attack: "PAD phát hiện giả mạo, không so khớp",
  match: "Cosine đạt ngưỡng",
  below_match_threshold: "Cosine dưới ngưỡng",
  unknown_identity: "Không ai trong danh sách đạt ngưỡng",
  empty_gallery: "Danh sách trống",
  no_face: "Không tìm thấy khuôn mặt",
};

function renderVf(res) {
  $("vf-result").hidden = false;
  const accept = res.decision === "accept" || res.decision === "enrolled";
  const el = $("vf-decision");
  el.className = "vf-decision " + (accept ? "accept" : "reject");
  let head = accept ? "CHẤP NHẬN" : "TỪ CHỐI";
  if (res.op === "enroll") head = res.enrolled ? "ĐÃ ĐĂNG KÝ " + res.name + " (mẫu " + res.n_samples + ")" : "KHÔNG ĐĂNG KÝ";
  if (res.op === "identify" && res.identity) head += ": " + res.identity;
  if (res.op === "verify") head += " (xưng là " + res.claimed + ")";
  el.textContent = head;
  $("vf-reason").textContent = REASONS[res.reason] || res.reason || "-";
  $("vf-pad").textContent = res.pad
    ? pctStr(res.pad.spoof_prob) + " / ngưỡng " + pctStr(res.pad.threshold) + " (" + res.pad.label.toUpperCase() + ")"
    : "-";
  const hasCos = typeof res.cosine === "number";
  $("vf-cos-row").hidden = !hasCos;
  if (hasCos) $("vf-cos").textContent = res.cosine.toFixed(3) + " / " + Number(res.match_threshold).toFixed(2);
  const cands = res.candidates || [];
  $("vf-cands-row").hidden = !cands.length;
  $("vf-cands").textContent = cands.map((c) => c.name + " " + c.cosine.toFixed(3)).join(", ");
  const t = ["PAD " + (res.pad_ms ?? "-") + " ms"];
  if (res.embed_ms !== undefined) t.push("embed " + res.embed_ms + " ms");
  if (res.match_us !== undefined) t.push("so khớp " + res.match_us + " µs / " + res.comparisons + " phép");
  $("vf-time").textContent = t.join(", ");
}

async function runVf() {
  const blob = await currentImageBlob();
  if (!blob) {
    setStatus("err", "Chưa có ảnh: chọn mẫu, tải ảnh hoặc bật webcam");
    return;
  }
  const fd = new FormData();
  fd.append("image", blob, "probe.jpg");
  fd.append("threshold", threshold);
  fd.append("match_threshold", vfThreshold);
  fd.append("cropped", $("cropped").checked ? "1" : "0");
  fd.append("model_id", activeModelId);
  if (vfMode !== "identify") {
    const name = $("vf-name").value.trim();
    if (!name) {
      $("vf-name").focus();
      return;
    }
    fd.append("name", name);
  }
  $("vf-run").disabled = true;
  try {
    const r = await fetch("/api/" + vfMode, { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
    renderVf(data);
    if (vfMode === "enroll") loadGallery();
  } catch (e) {
    $("vf-result").hidden = false;
    $("vf-decision").className = "vf-decision reject";
    $("vf-decision").textContent = "LỖI";
    $("vf-reason").textContent = e.message;
  }
  $("vf-run").disabled = false;
}

$("vf-mode").onclick = (e) => {
  const b = e.target.closest(".seg");
  if (b) setVfMode(b.dataset.vf);
};
$("vf-run").onclick = runVf;
$("vf-name").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runVf();
});
$("vf-thr").oninput = (e) => {
  vfThreshold = parseFloat(e.target.value);
  $("vf-thr-val").textContent = vfThreshold.toFixed(2);
};
$("vf-list").onclick = async (e) => {
  const b = e.target.closest("button[data-del]");
  if (!b) return;
  await fetch("/api/gallery/" + encodeURIComponent(b.dataset.del), { method: "DELETE" });
  loadGallery();
};
$("vf-clear").onclick = async () => {
  await fetch("/api/gallery/clear", { method: "POST" });
  loadGallery();
};

updateThresholdUI();
loadInfo();
loadGallery();
