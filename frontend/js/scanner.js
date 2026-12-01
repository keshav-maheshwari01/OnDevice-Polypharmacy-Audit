import { createDemoDetections } from "./mockData.js";
import { addHistory, getHistory, saveHistory, upsertMedicine } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export const scannerState = { imageUrl: "", imageName: "", detections: [], activeScanId: null };

const ALLOWED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024;
let activeReader = null;
let imageLoadVersion = 0;

export function scannerMarkup() {
  const hasImage = Boolean(scannerState.imageUrl);
  const uploadContent = hasImage
    ? `<img src="${escapeAttribute(scannerState.imageUrl)}" alt="Selected pill photo preview"><div class="image-actions"><button class="btn btn-light" data-change-image aria-label="Choose a different image"><i data-lucide="replace"></i> Change</button><button class="btn btn-light danger-text" data-remove-image aria-label="Remove selected image"><i data-lucide="x"></i> Remove</button></div>`
    : `<i data-lucide="image-up" class="upload-icon"></i><strong>Drop a demo image here</strong><span id="upload-help">PNG, JPG or WEBP, up to 5 MB. Images stay in this browser only.</span><button class="btn btn-secondary" data-browse-image><i data-lucide="folder-open"></i> Browse image</button>`;

  return `<section class="page-heading"><div><p class="eyebrow">Offline demo workflow</p><h1>Pill scanner</h1><p>Import a non-patient demo image to preview the capture &rarr; review &rarr; confirmation flow.</p></div><span class="status-pill offline"><i data-lucide="wifi-off"></i> Offline-first demo</span></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Academic prototype only.</strong> Image analysis below is simulated. It cannot identify medicine accurately and should not guide medication use.</div></section>
  <div class="scanner-grid"><section class="panel upload-panel"><div class="panel-heading"><div><h2>1. Capture or import</h2><p>Images remain in this browser session and are never uploaded.</p></div><span class="demo-tag">DEMO</span></div>
    <div class="drop-zone ${hasImage ? "has-image" : ""}" id="drop-zone" tabindex="0" role="button" aria-label="Choose an image or drop one here" aria-describedby="upload-help">${uploadContent}<input id="image-input" type="file" accept="image/png,image/jpeg,image/webp" hidden></div>
    <div class="quality-card ${hasImage ? "quality-ready" : ""}" role="status"><i data-lucide="${hasImage ? "badge-check" : "image"}"></i><div><strong>${hasImage ? "Demo quality check ready" : "Waiting for an image"}</strong><span>${hasImage ? "A simulated check will verify lighting and focus before detection." : "Select a non-sensitive, fictional image to continue."}</span></div></div>
    <button class="btn btn-primary btn-wide" data-start-scan ${hasImage ? "" : "disabled"}><i data-lucide="scan-line"></i> Run simulated detection</button>
  </section>
  <aside class="panel workflow-panel"><div class="panel-heading"><div><h2>How this demo works</h2><p>Future Android integration points are separated from the UI.</p></div></div><ol class="workflow-list"><li><span>01</span><div><strong>Quality check</strong><small>Future: local image validator</small></div></li><li><span>02</span><div><strong>Detect regions</strong><small>Future: on-device detector</small></div></li><li><span>03</span><div><strong>Rank candidates</strong><small>Future: local catalog matcher</small></div></li><li><span>04</span><div><strong>User confirms</strong><small>Only confirmation unlocks the cabinet</small></div></li></ol><div class="mini-note"><i data-lucide="lock-keyhole"></i>No core workflow requests or clinical decisions are made.</div></aside></div>`;
}

export function resultsMarkup() {
  const detections = scannerState.detections;
  if (!detections.length) return `<section class="empty-state"><i data-lucide="scan-search"></i><h1>No scan to review</h1><p>Import a local demo image and run the simulated detector first.</p><button class="btn btn-primary" data-navigate="scanner">Open pill scanner</button></section>`;
  const reviewed = detections.filter((item) => item.status !== "pending").length;
  return `<section class="page-heading"><div><p class="eyebrow">Simulated review</p><h1>Detection results <span class="demo-tag">DEMO</span></h1><p aria-live="polite">${reviewed} of ${detections.length} pill regions reviewed. A prediction is never a confirmation.</p></div><button class="btn btn-secondary" data-navigate="scanner"><i data-lucide="arrow-left"></i> New scan</button></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Not medical identification.</strong> Confidence scores and candidates are fixed mock data for interface testing. Check original packaging or seek professional advice for real medicines.</div></section>
  <section class="panel result-preview"><div class="preview-image-wrap">${scannerState.imageUrl ? `<img src="${escapeAttribute(scannerState.imageUrl)}" alt="Uploaded image with simulated detection areas">` : ""}${detections.map((item, index) => `<span class="bounding-box" style="left:${item.box[0]}%;top:${item.box[1]}%;width:${item.box[2]}%;height:${item.box[3]}%"><b>${index + 1}</b></span>`).join("")}</div><div class="scan-summary"><span class="demo-tag">SIMULATED</span><h2>${detections.length} pill regions detected</h2><p>Boxes are illustrative overlays generated in the browser.</p><div class="review-progress"><span>Review progress</span><strong>${reviewed}/${detections.length}</strong><div><i style="width:${reviewed / detections.length * 100}%"></i></div></div></div></section>
  <div class="result-list">${detections.map((item, index) => detectionCard(item, index)).join("")}</div>`;
}

function detectionCard(item, index) {
  const selected = item.candidates.find((candidate) => candidate.id === item.selectedCandidateId);
  const status = item.status === "confirmed" ? `<span class="status-pill safe" role="status"><i data-lucide="check"></i> Confirmed</span>` : item.status === "rejected" ? `<span class="status-pill muted" role="status">Rejected</span>` : item.status === "unknown" ? `<span class="status-pill warning" role="status">Marked unknown</span>` : `<span class="status-pill pending" role="status">Needs review</span>`;
  const candidates = item.candidates.map((candidate, candidateIndex) => `<button class="candidate ${candidate.id === item.selectedCandidateId ? "selected" : ""}" data-select-candidate="${escapeAttribute(item.id)}|${escapeAttribute(candidate.id)}" aria-pressed="${candidate.id === item.selectedCandidateId}" ${item.status !== "pending" ? "disabled" : ""}><span class="rank">${candidateIndex + 1}</span><span class="candidate-main"><strong>${escapeHtml(candidate.name)}</strong><small>${candidate.strength ? `${escapeHtml(candidate.strength)} &middot; ${escapeHtml(candidate.shape)} &middot; ${escapeHtml(candidate.color)}` : "Catalog coverage gap"}</small></span><span class="confidence">${candidate.confidence}%<small>simulated</small></span></button>`).join("");
  const selectedDetail = selected ? `<span class="eyebrow">Selected demo candidate</span><h3>${escapeHtml(selected.name)}</h3><dl><div><dt>Shape</dt><dd>${escapeHtml(selected.shape)}</dd></div><div><dt>Colour</dt><dd>${escapeHtml(selected.color)}</dd></div><div><dt>Imprint</dt><dd>${escapeHtml(selected.imprint)}</dd></div><div><dt>Confidence</dt><dd>${selected.confidence}% simulated</dd></div></dl>` : `<i data-lucide="mouse-pointer-click"></i><h3>Choose a candidate</h3><p>Compare the suggested attributes against original packaging before any confirmation.</p>`;
  const actions = item.status === "pending" ? `<footer class="detection-actions"><button class="btn btn-primary" data-confirm-pill="${escapeAttribute(item.id)}" ${selected?.ingredient ? "" : "disabled"}><i data-lucide="check"></i> Confirm selected</button><button class="btn btn-ghost" data-reject-pill="${escapeAttribute(item.id)}">Reject</button><button class="btn btn-ghost" data-unknown-pill="${escapeAttribute(item.id)}"><i data-lucide="help-circle"></i> Mark unknown</button></footer>` : "";
  return `<article class="panel detection-card"><header><div class="pill-number">${index + 1}</div><div><h2>${escapeHtml(item.label)}</h2><p>Simulated detected region</p></div>${status}</header><div class="detection-body"><div><h3>Top 5 demo candidates</h3><div class="candidate-list">${candidates}</div></div><aside class="candidate-detail">${selectedDetail}</aside></div>${actions}</article>`;
}

function clearScanState() {
  scannerState.imageUrl = "";
  scannerState.imageName = "";
  scannerState.detections = [];
  scannerState.activeScanId = null;
}

export function loadImage(file) {
  if (!file || file.size === 0) throw new Error("Choose a non-empty PNG, JPG, or WEBP image.");
  if (!ALLOWED_IMAGE_TYPES.has(file.type)) throw new Error("Choose a PNG, JPG, or WEBP image.");
  if (file.size > MAX_IMAGE_SIZE_BYTES) throw new Error("Choose an image smaller than 5 MB.");
  const loadVersion = ++imageLoadVersion;
  if (activeReader?.readyState === FileReader.LOADING) activeReader.abort();
  clearScanState();
  window.dispatchEvent(new CustomEvent("scanner-image-pending"));
  const reader = new FileReader();
  activeReader = reader;
  reader.onload = () => {
    if (loadVersion !== imageLoadVersion || typeof reader.result !== "string") return;
    scannerState.imageUrl = reader.result;
    scannerState.imageName = file.name;
    activeReader = null;
    window.dispatchEvent(new CustomEvent("scanner-image-loaded"));
  };
  reader.onerror = () => {
    if (loadVersion !== imageLoadVersion) return;
    activeReader = null;
    window.dispatchEvent(new CustomEvent("scanner-image-error", { detail: "The selected image could not be read. Please try another file." }));
  };
  reader.onabort = () => { if (activeReader === reader) activeReader = null; };
  try { reader.readAsDataURL(file); } catch (error) { activeReader = null; throw new Error("The selected image could not be read. Please try another file."); }
}

export function removeImage() {
  imageLoadVersion += 1;
  if (activeReader?.readyState === FileReader.LOADING) activeReader.abort();
  activeReader = null;
  clearScanState();
}

export function runDemoScan() {
  scannerState.detections = createDemoDetections();
  const scan = { id: `scan-${crypto.randomUUID()}`, date: new Date().toISOString(), detected: scannerState.detections.length, reviewed: 0, confirmed: 0, status: "Needs review" };
  const saveResult = addHistory(scan);
  if (!saveResult.ok) {
    scannerState.detections = [];
    throw new Error(saveResult.message);
  }
  scannerState.activeScanId = scan.id;
  return scannerState.detections;
}

function updateHistory() {
  const history = getHistory();
  const scan = history.find((item) => item.id === scannerState.activeScanId);
  if (!scan) return;
  scan.confirmed = scannerState.detections.filter((item) => item.status === "confirmed").length;
  scan.reviewed = scannerState.detections.filter((item) => item.status !== "pending").length;
  scan.status = scan.reviewed === scan.detected ? "Completed" : scan.reviewed > 0 ? "Partially reviewed" : "Needs review";
  const saveResult = saveHistory(history);
  if (!saveResult.ok) throw new Error(saveResult.message);
}

export function selectCandidate(pillId, candidateId) {
  const pill = scannerState.detections.find((item) => item.id === pillId);
  if (pill?.status === "pending") pill.selectedCandidateId = candidateId;
}

export function resolvePill(pillId, status) {
  const pill = scannerState.detections.find((item) => item.id === pillId);
  if (!pill || pill.status !== "pending") return null;
  if (status === "confirmed") {
    const candidate = pill.candidates.find((item) => item.id === pill.selectedCandidateId);
    if (!candidate?.ingredient) throw new Error("Select a supported candidate before confirmation.");
    upsertMedicine({ id: `med-${crypto.randomUUID()}`, name: candidate.name, ingredient: candidate.ingredient, strength: candidate.strength, form: candidate.shape === "Caplet" ? "Caplet" : "Tablet", addedAt: new Date().toISOString().slice(0, 10), source: "User-confirmed demo scan" });
  }
  pill.status = status;
  updateHistory();
  return pill;
}
