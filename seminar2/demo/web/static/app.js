"use strict";
const $ = (id) => document.getElementById(id);
const MOCK = new URLSearchParams(location.search).has("mock");
const SUN_SVG = '<circle cx="12" cy="12" r="4" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4m11.4-11.4l1.4-1.4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>';
const MOON_SVG = '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" fill="currentColor"/>';

let threshold = 0.057;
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
$("theme").onclick = () => {
  const cur = document.documentElement.dataset.theme || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
};

// ---------- server status ----------
function setStatus(state, text) {
  $("status").className = "pill status " + state;
  $("status-text").textContent = text;
}

async function loadInfo() {
  if (MOCK) return setStatus("ok", "Chế độ xem thử");
  try {
    const r = await fetch("/api/info");
    const info = await r.json();
    threshold = info.default_threshold;
    $("thr").value = threshold;
    $("thr-val").textContent = threshold.toFixed(3);
    updateThresholdMarker();
    const s = info.results;
    $("s-auc").textContent = s.test_auc.toFixed(2) + "%";
    $("s-hter").textContent = s.test_hter_at_default.toFixed(2) + "%";
    $("s-apcer").textContent = s.test_apcer_at_default.toFixed(2) + "%";
    $("s-bpcer").textContent = s.test_bpcer_at_default.toFixed(2) + "%";
    const devLabel = info.device ? String(info.device).toUpperCase() : "OK";
    setStatus("ok", "Sẵn sàng, " + devLabel);
  } catch {
    setStatus("err", "Mất kết nối máy chủ");
  }
}

// ---------- prediction ----------
async function predict(blob) {
  if (MOCK) return mockPredict(blob);
  const fd = new FormData();
  fd.append("image", blob, "frame.jpg");
  fd.append("threshold", threshold);
  fd.append("cropped", $("cropped").checked ? "1" : "0");
  const r = await fetch("/api/predict", { method: "POST", body: fd });
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

async function mockPredict(blob) {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  const s = Math.min(bmp.width, bmp.height) * 0.7;
  const x = (bmp.width - s) / 2;
  const y = (bmp.height - s) / 2.4;
  c.getContext("2d").drawImage(bmp, x, y, s, s, 0, 0, 224, 224);
  const p = Math.round(Math.random() ** 2 * 1000) / 1000;
  await new Promise((r) => setTimeout(r, 220));
  return {
    found: true,
    spoof_prob: p,
    label: p >= threshold ? "spoof" : "live",
    threshold,
    box: [x, y, x + s, y + s],
    size: [bmp.width, bmp.height],
    face_jpeg_b64: c.toDataURL("image/jpeg").split(",")[1],
    latency_ms: 42,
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
  boxEl.classList.toggle("spoof", isSpoof);
  boxEl.classList.toggle("label-inside", boxTop < 30);
  boxEl.dataset.label = (isSpoof ? "SPOOF " : "LIVE ") + res.spoof_prob.toFixed(2);
  boxEl.hidden = false;
}

function updateThresholdMarker() {
  const pct = Math.max(0, Math.min(100, threshold * 100));
  $("meter-thr").style.left = pct.toFixed(2) + "%";
  $("meter-thr-label").textContent = "ngưỡng " + threshold.toFixed(3);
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
  $("verdict").classList.toggle("spoof", spoof);
  $("verdict-label").textContent = spoof ? "SPOOF" : "LIVE";
  $("verdict-sub").textContent = spoof ? "Nghi giả mạo (ảnh in, màn hình)" : "Khuôn mặt người thật";
  $("prob").textContent = res.spoof_prob.toFixed(3);
  $("meter-fill").style.width = Math.max(0, Math.min(100, res.spoof_prob * 100)).toFixed(2) + "%";
  updateThresholdMarker();

  $("face").src = "data:image/jpeg;base64," + res.face_jpeg_b64;
  $("r-thr").textContent = threshold.toFixed(3);
  $("r-size").textContent = res.size[0] + "x" + res.size[1];
}

function pushHistory(res) {
  if (!res.found) return;
  history.unshift(res);
  history.length = Math.min(history.length, 12);
  $("history-card").hidden = false;
  $("history").innerHTML = history
    .map(
      (h) =>
        `<div class="hist ${h.spoof_prob >= threshold ? "spoof" : ""}" title="xác suất giả ${h.spoof_prob.toFixed(3)}">` +
        `<img src="data:image/jpeg;base64,${h.face_jpeg_b64}" alt=""><span>${h.spoof_prob.toFixed(2)}</span></div>`
    )
    .join("");
}

$("clear").onclick = () => {
  history.length = 0;
  $("history").innerHTML = "";
  $("history-card").hidden = true;
};

// ---------- upload mode ----------
async function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  lastBlob = file;
  const url = URL.createObjectURL(file);
  $("preview").src = url;
  document.querySelector(".drop-empty").hidden = true;
  document.querySelector("#drop .stage").hidden = false;
  $("upload-actions").hidden = false;
  await new Promise((r) => ($("preview").onload = r));
  await runUpload(true);
}

async function runUpload(addHistory) {
  if (!lastBlob) return;
  try {
    const res = await predict(lastBlob);
    render(res);
    placeBox($("box"), $("preview"), res);
    if (addHistory) pushHistory(res);
  } catch (e) {
    setStatus("err", "Lỗi gọi mô hình: " + e.message);
  }
}

$("file").onchange = (e) => handleFile(e.target.files[0]);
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
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("file").click();
  }
});
window.addEventListener("paste", (e) => {
  const f = [...e.clipboardData.files][0];
  if (f) handleFile(f);
});

// ---------- webcam mode ----------
async function startCam() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 960, height: 720, facingMode: "user" },
    });
  } catch {
    $("cam-msg").textContent = "Không mở được webcam (cần cấp quyền camera trên localhost hoặc HTTPS)";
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
  $("cam-msg").textContent = "Bấm Bật webcam để bắt đầu quét trực tiếp";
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
    setStatus("err", "Lỗi gọi mô hình: " + e.message);
  }
  busy = false;
}

$("cam-toggle").onclick = () => (camStream ? stopCam() : startCam());

// ---------- mode switch, threshold ----------
document.querySelectorAll(".seg").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".seg").forEach((x) => {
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

$("thr").oninput = (e) => {
  threshold = parseFloat(e.target.value);
  $("thr-val").textContent = threshold.toFixed(3);
  updateThresholdMarker();
  if (lastResult && lastResult.found) {
    lastResult.label = lastResult.spoof_prob >= threshold ? "spoof" : "live";
    render(lastResult);
    placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult);
  }
};

$("cropped").onchange = () => runUpload(!lastResult || !lastResult.found);

const reflow = () =>
  requestAnimationFrame(() => {
    if (lastResult) {
      placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult);
    }
  });
if ("ResizeObserver" in window) {
  const ro = new ResizeObserver(reflow);
  ro.observe($("preview"));
  ro.observe($("video"));
}
window.addEventListener("resize", reflow);

updateThresholdMarker();
loadInfo();
