"use strict";
const $ = (id) => document.getElementById(id);
const MOCK = new URLSearchParams(location.search).has("mock"); // UI preview without the model server
const ARC = Math.PI * 90; // length of the gauge arc (radius 90, half circle)
const ICON_LIVE = '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const ICON_SPOOF = '<svg viewBox="0 0 24 24"><path d="M12 8v5m0 3.5v.5M10.3 3.9L2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

let threshold = 0.057, lastBlob = null, lastResult = null, camStream = null, camTimer = null, busy = false;
const history = [];

// ---------- theme ----------
function store(k, v) { try { v === undefined ? 0 : localStorage.setItem(k, v); return localStorage.getItem(k); } catch { return null; } }
const savedTheme = store("theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("theme").onclick = () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  store("theme", document.documentElement.dataset.theme);
};

// ---------- server status ----------
function setStatus(state, text) { $("status").className = "status " + state; $("status-text").textContent = text; }
async function loadInfo() {
  if (MOCK) return setStatus("ok", "Chế độ xem thử (không có mô hình)");
  try {
    const r = await fetch("/api/info"); const info = await r.json();
    threshold = info.default_threshold; $("thr").value = threshold; $("thr-val").textContent = threshold.toFixed(3);
    const s = info.results;
    $("s-auc").textContent = s.test_auc.toFixed(2) + "%"; $("s-hter").textContent = s.test_hter_at_default.toFixed(2) + "%";
    $("s-apcer").textContent = s.test_apcer_at_default.toFixed(2) + "%"; $("s-bpcer").textContent = s.test_bpcer_at_default.toFixed(2) + "%";
    setStatus("ok", "Mô hình sẵn sàng");
  } catch { setStatus("err", "Không kết nối được máy chủ"); }
}

// ---------- prediction ----------
async function predict(blob) {
  if (MOCK) return mockPredict(blob);
  const fd = new FormData();
  fd.append("image", blob, "frame.jpg"); fd.append("threshold", threshold); fd.append("cropped", $("cropped").checked ? "1" : "0");
  const r = await fetch("/api/predict", { method: "POST", body: fd });
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}
async function mockPredict(blob) {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement("canvas"); c.width = c.height = 224;
  const s = Math.min(bmp.width, bmp.height) * 0.7, x = (bmp.width - s) / 2, y = (bmp.height - s) / 2.4;
  c.getContext("2d").drawImage(bmp, x, y, s, s, 0, 0, 224, 224);
  const p = Math.round(Math.random() ** 2 * 1000) / 1000;
  await new Promise((r) => setTimeout(r, 250));
  return { found: true, spoof_prob: p, label: p >= threshold ? "spoof" : "live", threshold, box: [x, y, x + s, y + s],
           size: [bmp.width, bmp.height], face_jpeg_b64: c.toDataURL("image/jpeg").split(",")[1], latency_ms: 42 };
}

// ---------- rendering ----------
function placeBox(boxEl, media, res) {
  if (!res || !res.found) { boxEl.hidden = true; return; }
  const nw = media.naturalWidth || media.videoWidth, nh = media.naturalHeight || media.videoHeight;
  if (!nw) return;
  const rect = media.getBoundingClientRect(), parent = boxEl.parentElement.getBoundingClientRect();
  const sx = rect.width / nw, sy = rect.height / nh, [x1, y1, x2, y2] = res.box;
  Object.assign(boxEl.style, { left: rect.left - parent.left + x1 * sx + "px", top: rect.top - parent.top + y1 * sy + "px",
                               width: (x2 - x1) * sx + "px", height: (y2 - y1) * sy + "px" });
  boxEl.classList.toggle("spoof", res.label === "spoof");
  boxEl.dataset.label = (res.label === "spoof" ? "SPOOF " : "LIVE ") + res.spoof_prob.toFixed(2);
  boxEl.hidden = false;
}
function drawThresholdTick() { $("thr-tick").style.transform = `rotate(${(threshold - 0.5) * 180}deg)`; }
function render(res) {
  lastResult = res;
  $("empty").hidden = true;
  $("latency").hidden = !res; if (res) $("latency").textContent = res.latency_ms + " ms";
  if (!res.found) { $("result").hidden = true; $("nofaceMsg").hidden = false; return; }
  $("nofaceMsg").hidden = true; $("result").hidden = false;
  const spoof = res.spoof_prob >= threshold;
  $("verdict").classList.toggle("spoof", spoof);
  $("verdict-icon").innerHTML = spoof ? ICON_SPOOF : ICON_LIVE;
  $("verdict-label").textContent = spoof ? "SPOOF" : "LIVE";
  $("verdict-sub").textContent = spoof ? "Nghi là mặt giả (ảnh in, màn hình…)" : "Người thật";
  $("prob").textContent = res.spoof_prob.toFixed(3);
  const fill = $("gauge-fill"); fill.style.strokeDasharray = ARC; fill.style.strokeDashoffset = ARC * (1 - res.spoof_prob);
  drawThresholdTick();
  $("face").src = "data:image/jpeg;base64," + res.face_jpeg_b64;
  $("r-thr").textContent = threshold.toFixed(3); $("r-size").textContent = res.size[0] + "×" + res.size[1];
}
function pushHistory(res) {
  if (!res.found) return;
  history.unshift(res); history.length = Math.min(history.length, 12);
  $("history").innerHTML = history.map((h) =>
    `<div class="hist ${h.spoof_prob >= threshold ? "spoof" : ""}" title="xác suất giả ${h.spoof_prob.toFixed(3)}">` +
    `<img src="data:image/jpeg;base64,${h.face_jpeg_b64}" alt=""><span>${h.spoof_prob.toFixed(2)}</span></div>`).join("");
}
$("clear").onclick = () => { history.length = 0; $("history").innerHTML = '<span class="muted small">Chưa có lần kiểm tra nào.</span>'; };

// ---------- upload mode ----------
async function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  lastBlob = file;
  const url = URL.createObjectURL(file);
  $("preview").src = url;
  document.querySelector(".drop-empty").hidden = true; document.querySelector("#drop .stage").hidden = false;
  await new Promise((r) => ($("preview").onload = r));
  await runUpload(true);
}
async function runUpload(addHistory) {
  if (!lastBlob) return;
  try {
    const res = await predict(lastBlob);
    render(res); placeBox($("box"), $("preview"), res); if (addHistory) pushHistory(res);
  } catch (e) { setStatus("err", "Lỗi khi gọi mô hình: " + e.message); }
}
$("file").onchange = (e) => handleFile(e.target.files[0]);
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => { const f = [...e.clipboardData.files][0]; if (f) handleFile(f); });

// ---------- webcam mode ----------
async function startCam() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 720, facingMode: "user" } });
  } catch { $("cam-msg").textContent = "Không mở được webcam (cần quyền truy cập camera, chạy qua localhost hoặc HTTPS)"; return; }
  $("video").srcObject = camStream; $("cam-msg").hidden = true;
  $("cam-toggle").textContent = "Tắt webcam"; $("cam-toggle").className = "btn danger";
  camTimer = setInterval(grabFrame, 800);
}
function stopCam() {
  clearInterval(camTimer); camTimer = null;
  if (camStream) camStream.getTracks().forEach((t) => t.stop());
  camStream = null; $("vbox").hidden = true; $("cam-msg").hidden = false; $("cam-msg").textContent = 'Bấm "Bật webcam" để bắt đầu';
  $("cam-toggle").textContent = "Bật webcam"; $("cam-toggle").className = "btn primary";
}
async function grabFrame() {
  const v = $("video"); if (busy || !v.videoWidth) return;
  busy = true;
  const c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  try {
    const res = await predict(blob);
    render(res); placeBox($("vbox"), v, res);
    if (res.found && (!history[0] || Date.now() - (history[0]._t || 0) > 4000)) { res._t = Date.now(); pushHistory(res); }
  } catch (e) { setStatus("err", "Lỗi khi gọi mô hình: " + e.message); }
  busy = false;
}
$("cam-toggle").onclick = () => (camStream ? stopCam() : startCam());

// ---------- mode switch, threshold ----------
document.querySelectorAll(".seg").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".seg").forEach((x) => x.classList.toggle("active", x === b));
  const cam = b.dataset.mode === "webcam";
  $("upload-pane").hidden = cam; $("webcam-pane").hidden = !cam;
  if (!cam && camStream) stopCam();
}));
$("thr").oninput = (e) => {
  threshold = parseFloat(e.target.value); $("thr-val").textContent = threshold.toFixed(3);
  if (lastResult && lastResult.found) {
    lastResult.label = lastResult.spoof_prob >= threshold ? "spoof" : "live";
    render(lastResult);
    placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult);
  }
};
$("cropped").onchange = () => runUpload(!lastResult || !lastResult.found);
// keep the face box aligned whenever the displayed image or video changes size
const reflow = () => requestAnimationFrame(() => lastResult &&
  placeBox(camStream ? $("vbox") : $("box"), camStream ? $("video") : $("preview"), lastResult));
if ("ResizeObserver" in window) { const ro = new ResizeObserver(reflow); ro.observe($("preview")); ro.observe($("video")); }
window.addEventListener("resize", reflow);
drawThresholdTick();
loadInfo();
