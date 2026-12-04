import {
  deleteCustomPillApi,
  enrollCustomPillApi,
  fetchCatalog,
  fetchCustomPills,
  fetchDemoSamples,
  fetchHealth,
  fetchModels
} from "./api.js";
import { auditMarkup, runAudit } from "./audit.js";
import { hydrateIcons } from "./icons.js";
import {
  cabinetMarkup,
  deleteMedicine,
  enrollUnseenModalMarkup,
  findMedicine,
  medicineFormMarkup,
  saveMedicineFromForm
} from "./medicines.js";
import {
  applyCompareModelResult,
  compareScreenMarkup,
  enrollDetectionAsSaved,
  loadDemoSample,
  loadImage,
  removeImage,
  resolvePill,
  resultsMarkup,
  runComparisonScan,
  runRealScan,
  scannerMarkup,
  scannerState,
  selectCandidate,
  setAvailableCatalogs,
  setComparisonBenchmarks,
  setDemoSamples,
  setScanCatalog,
  setScanMode
} from "./scanner.js";
import { clearAllLocalData, deleteHistory, getHistory, getMedicines, upsertMedicine } from "./storage.js";
import { escapeAttribute, escapeHtml, userMessage } from "./utils.js";

const state = {
  screen: "dashboard",
  cabinet: { query: "", filter: "all" },
  audit: { selectedIds: [], result: null, liveFlagCount: 0 },
  mobileOpen: false,
  health: {},
  models: {},
  catalog: [],
  customPills: [],
  ingredients: [],
  ingredientLookup: {}
};

const app = document.querySelector("#app");
const modalRoot = document.querySelector("#modal-root");
let activeCameraStream = null;

const navItems = [
  ["dashboard", "layout-dashboard", "Dashboard"],
  ["scanner", "scan-line", "Pill Scanner"],
  ["compare", "layers", "Model Comparison"],
  ["cabinet", "pill", "Medicine Cabinet"],
  ["audit", "shield-alert", "Interaction Audit"],
  ["history", "history", "Scan History"],
  ["settings", "settings-2", "Privacy & Settings"]
];

function icon(name) {
  return `<i data-lucide="${name}"></i>`;
}
function refreshIcons() {
  hydrateIcons(document);
}

function showToast(message, type = "success") {
  const root = document.querySelector("#toast-root");
  if (!root) return;
  const toast = document.createElement("div");
  const safeType = type === "error" ? "error" : "success";
  toast.className = `toast ${safeType}`;
  toast.innerHTML = icon(safeType === "error" ? "circle-alert" : "circle-check");
  const text = document.createElement("span");
  text.textContent = String(message);
  toast.append(text);
  root.append(toast);
  refreshIcons();
  setTimeout(() => toast.remove(), 4200);
}

function statCard(iconName, value, label, tone = "blue") {
  return `<article class="stat-card ${tone}"><div class="stat-icon">${icon(iconName)}</div><div><strong>${value}</strong><span>${label}</span></div></article>`;
}

function reviewedCount(scan) {
  return Number.isFinite(scan.reviewed) ? scan.reviewed : scan.status === "Completed" ? scan.detected : scan.confirmed ?? 0;
}

function statusTone(status) {
  return status === "Completed" ? "safe" : status === "Needs review" ? "muted" : "pending";
}

async function refreshLiveAuditCount() {
  const meds = getMedicines();
  if (!meds.length) {
    state.audit.liveFlagCount = 0;
    return;
  }
  try {
    const res = await runAudit(meds.map((m) => m.id));
    state.audit.liveFlagCount =
      (res?.findings?.length ?? 0) +
      (res?.duplicate_ingredients?.length ?? 0) +
      (res?.duplicate_products?.length ?? 0);
  } catch {
    state.audit.liveFlagCount = 0;
  }
}

function dashboardMarkup() {
  const medicines = getMedicines();
  const history = getHistory();
  const pendingReviews = history.reduce((sum, scan) => sum + Math.max(0, scan.detected - reviewedCount(scan)), 0);
  const catalogCount = (state.health.available_catalogs || ["mediseg_32"]).length;
  const rulesCount = state.health.rules_count ?? 12;

  return `<section class="welcome"><div><p class="eyebrow">Unified local ML &amp; safety web app</p><h1>Keep the review in your hands.</h1><p>Combines EfficientDet-Lite0 multi-pill detection, MEDISEG 32 (.tflite) + ePillID 40–648 models, reference photo comparison, and DailyMed interaction checks locally.</p><div class="welcome-actions"><button class="btn btn-primary" data-navigate="scanner">${icon("scan-line")} Scan pill photo</button><button class="btn btn-secondary" data-navigate="audit">${icon("shield-check")} Run interaction audit</button></div></div><div class="workflow-orbit"><div class="orbit-core">${icon("shield-check")}<strong>${catalogCount} Models</strong><small>32–648 pills · ${rulesCount} rules</small></div><span class="orbit-dot one"></span><span class="orbit-dot two"></span><span class="orbit-dot three"></span></div></section>
  <section class="stat-grid">${statCard("scan-search", history.length, "Local scans")}${statCard("badge-check", medicines.length, "Confirmed medicines", "green")}${statCard("clock-3", pendingReviews, "Pending reviews", "amber")}${statCard("shield-alert", state.audit.liveFlagCount, "Active audit alerts", "red")}</section>
  <div class="dashboard-grid"><section class="panel"><div class="panel-heading"><div><p class="eyebrow">Recent activity</p><h2>Scan history</h2></div><button class="text-button" data-navigate="history">View all ${icon("arrow-up-right")}</button></div><div class="activity-list">${history.slice(0, 4).map((scan) => `<div class="activity-row"><span class="activity-icon">${icon("scan-line")}</span><div><strong>${scan.detected} pill${scan.detected === 1 ? "" : "s"} · ${escapeHtml(scan.catalog || "mediseg_32")}</strong><small>${escapeHtml(formatDateTime(scan.date))} &middot; ${reviewedCount(scan)}/${scan.detected} reviewed</small></div><span class="status-pill ${statusTone(scan.status)}">${escapeHtml(scan.status)}</span></div>`).join("") || `<div class="empty-inline">No local scans yet. Open Pill Scanner to test MEDISEG or ePillID photos.</div>`}</div></section>
  <section class="panel quick-panel"><div class="panel-heading"><div><p class="eyebrow">Start here</p><h2>Quick actions</h2></div></div><button class="quick-action" data-navigate="scanner"><span>${icon("camera")}</span><div><strong>Scan pills</strong><small>Upload, camera, or MEDISEG/ePillID samples</small></div>${icon("arrow-right")}</button><button class="quick-action" data-navigate="cabinet"><span>${icon("pill")}</span><div><strong>Medicine cabinet</strong><small>Review or add confirmed medicines</small></div>${icon("arrow-right")}</button><button class="quick-action" data-navigate="audit"><span>${icon("shield-alert")}</span><div><strong>Safety audit</strong><small>Check DailyMed rules &amp; duplicate NDCs</small></div>${icon("arrow-right")}</button></section></div>
  <section class="info-banner">${icon("wifi-off")}<div><strong>100% offline-capable PWA &amp; local inference</strong><p>All inference runs locally via LiteRT (.tflite) &amp; PyTorch on 127.0.0.1. Zero external CDNs, zero cloud uploads.</p></div></section>`;
}

function formatDateTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }).format(date);
}

function historyMarkup() {
  const history = getHistory();
  const rows = history.length
    ? history
        .map(
          (scan) => `<tr><td><strong>${escapeHtml(formatDateTime(scan.date))}</strong><span class="subtle">${escapeHtml(scan.catalog || "mediseg_32")}</span></td><td>${scan.detected} pills</td><td>${scan.confirmed} pills</td><td>${reviewedCount(scan)} of ${scan.detected}</td><td><span class="status-pill ${statusTone(scan.status)}">${escapeHtml(scan.status)}</span></td><td><div class="table-actions"><button class="icon-btn danger" data-delete-scan="${escapeAttribute(scan.id)}" aria-label="Delete scan">${icon("trash-2")}</button></div></td></tr>`
        )
        .join("")
    : `<tr><td colspan="6"><div class="empty-inline">No scan history yet.</div></td></tr>`;
  return `<section class="page-heading"><div><p class="eyebrow">Local records</p><h1>Scan history</h1><p>Tracks image-review counts locally in your browser. Uploaded images are never persisted.</p></div></section><section class="panel"><div class="table-wrap"><table><thead><tr><th>Scan time</th><th>Detected</th><th>Confirmed</th><th>Reviewed</th><th>Status</th><th><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table></div></section>`;
}

function modelComparisonRows() {
  const comp = state.models.comparison || {};
  const keys = ["mediseg_32", "epillid_40", "epillid_100", "epillid_250", "epillid_648"].filter((k) => comp[k]);
  if (!keys.length) return "";
  const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
  return `<section class="panel" style="padding:21px"><div class="panel-heading"><div><h2>Model Benchmark Comparison</h2><p>MEDISEG LiteRT pipeline vs ePillID PyTorch scaling models (with calibrated unknown thresholds).</p></div></div><div class="table-wrap"><table class="model-table"><thead><tr><th>Model</th><th>Classes</th><th>Test Top-1</th><th>Test Top-5</th><th>Unknown Thr</th><th>OOD Reject</th><th>Detector</th></tr></thead><tbody>${keys
    .map((k) => {
      const m = comp[k];
      const ood = m.ood_epillid_rejection_at_thr ?? m.ood_mediseg_rejection_at_thr;
      const det = m.detector_map50 ? `mAP50 ${pct(m.detector_map50)}` : "Uses MEDISEG / Full-Img";
      return `<tr><td><strong>${escapeHtml(k)}</strong></td><td>${m.num_classes}</td><td>${pct(m.test_top1)}</td><td>${pct(m.test_top5)}</td><td>${pct(m.calibrated_threshold)}</td><td>${pct(ood)}</td><td>${escapeHtml(det)}</td></tr>`;
    })
    .join("")}</tbody></table></div></section>`;
}

function customPillsMarkup() {
  if (!state.customPills.length) {
    return `<section class="panel settings-card"><div class="settings-icon">${icon("plus")}</div><div><h2>Enrolled unseen pills (0)</h2><p>When scanning a medicine outside MEDISEG 32 / ePillID 648, click <strong>Register &amp; teach unseen pill</strong> to store its visual embedding locally for automatic future recognition.</p></div></section>`;
  }
  const rows = state.customPills
    .map((p) => {
      const ings = (p.ingredient_ids || [])
        .map((id) => state.ingredientLookup[id]?.canonical_name || id.replace(/^ing_/, "").replace(/_/g, " "))
        .join(" + ");
      const traits = p.appearance?.color ? `${p.appearance.color} · ${p.appearance.shape}` : "Custom visual crop";
      return `<div class="activity-row">
        <img class="ref-thumb" src="${escapeAttribute(p.ref_url)}" alt="${escapeAttribute(p.display_name)}" onerror="this.style.display='none'">
        <div><strong>${escapeHtml(p.display_name)}${p.strength ? ` · ${escapeHtml(p.strength)}` : ""}</strong><small>${escapeHtml(ings || "Custom")} · ${escapeHtml(traits)}</small></div>
        <button class="icon-btn danger" data-delete-custom="${escapeAttribute(p.custom_id)}" aria-label="Delete ${escapeAttribute(p.display_name)}">${icon("trash-2")}</button>
      </div>`;
    })
    .join("");
  return `<section class="panel" style="padding:21px"><div class="panel-heading"><div><h2>Enrolled Unseen Pills (${state.customPills.length})</h2><p>Few-shot neural embeddings stored locally in <code>local-data/custom_pills.json</code>.</p></div></div><div class="activity-list">${rows}</div></section>`;
}

function settingsMarkup() {
  const detInfo = state.health.detector || {};
  const clsInfo = state.health.classifier || {};
  return `<section class="page-heading"><div><p class="eyebrow">Models, benchmarks &amp; privacy</p><h1>Privacy &amp; settings</h1><p>Manage taught unseen pills, compare loaded models, or delete local browser data.</p></div></section>
  <div class="settings-stack">
    ${customPillsMarkup()}
    ${modelComparisonRows()}
    <section class="panel settings-card"><div class="settings-icon">${icon("wifi-off")}</div><div><h2>Runtime configuration</h2><p>Detector: ${escapeHtml(detInfo.architecture || "tf_efficientdet_lite0")} (${detInfo.size_mb ?? "12.5"} MB .tflite) · MEDISEG Classifier: ${escapeHtml(clsInfo.architecture || "mobilenet_v3_small")} (${clsInfo.size_mb ?? "5.9"} MB .tflite) · ePillID 40–648 (.pt) loaded on demand.</p></div><span class="status-pill safe">Local Engine</span></section>
    <section class="panel settings-card"><div class="settings-icon">${icon("lock-keyhole")}</div><div><h2>Privacy &amp; rule versions</h2><p>Rules: ${escapeHtml(state.health.rule_set_version || "mediseg-dailymed-rules-v1.0")} (reviewed ${escapeHtml(state.health.rules_review_date || "2026-12-04")}). Photos are decoded in RAM only and never written to disk.</p></div></section>
    <section class="panel settings-card"><div class="settings-icon">${icon("database-zap")}</div><div><h2>Quick sample medicines (optional)</h2><p>Load Warfarin + Amiodarone + two Metoprolol brands + Pantoprazole to test duplicate ingredients and DailyMed interaction rules immediately.</p></div><button class="btn btn-secondary" data-seed-samples>${icon("plus")} Load test medicines</button></section>
    <section class="panel danger-zone"><div><p class="eyebrow">Privacy control</p><h2>Delete all local data</h2><p>Permanently deletes all confirmed medicines, scan history, and in-session image previews from this browser.</p></div><button class="btn btn-danger" data-clear-data>${icon("trash-2")} Delete local data</button></section>
  </div>`;
}

function mainMarkup() {
  if (state.screen === "scanner") return scannerMarkup();
  if (state.screen === "results") return resultsMarkup(state.ingredientLookup);
  if (state.screen === "compare") return compareScreenMarkup(state.models.comparison || {}, state.ingredientLookup);
  if (state.screen === "cabinet") return cabinetMarkup(state.cabinet);
  if (state.screen === "audit") return auditMarkup(state.audit.selectedIds, state.audit.result, state.health);
  if (state.screen === "history") return historyMarkup();
  if (state.screen === "settings") return settingsMarkup();
  return dashboardMarkup();
}

function shellMarkup() {
  const crumb = navItems.find(([id]) => id === state.screen)?.[2] ?? "Detection Results";
  return `<div class="app-shell"><aside class="sidebar ${state.mobileOpen ? "open" : ""}"><a class="brand" href="#" data-navigate="dashboard"><img src="assets/logo.svg" alt=""><span>MediLens<em>LOCAL</em></span></a><nav aria-label="Main navigation">${navItems.map(([id, iconName, label]) => `<button class="nav-link ${state.screen === id || (id === "scanner" && state.screen === "results") ? "active" : ""}" data-navigate="${id}">${icon(iconName)}<span>${label}</span></button>`).join("")}</nav><div class="sidebar-bottom"><div class="offline-card">${icon("wifi-off")}<div><strong>Local LiteRT + ePillID</strong><small>No cloud uploads</small></div></div><div class="profile"><div>T84</div><span><strong>Team 84</strong><small>GLA University</small></span>${icon("more-horizontal")}</div></div></aside><div class="mobile-overlay ${state.mobileOpen ? "visible" : ""}" data-close-mobile></div><div class="content-shell"><header class="topbar"><button class="icon-btn menu-btn" data-toggle-mobile aria-label="Open menu">${icon("menu")}</button><div class="crumb"><span>On-device polypharmacy</span>${icon("chevron-right")}<strong>${crumb}</strong></div><div class="topbar-right"><span class="connection"><i></i> Local ML Ready</span><button class="icon-btn" data-navigate="settings" aria-label="Settings">${icon("settings-2")}</button></div></header><main id="main-content" tabindex="-1">${mainMarkup()}</main></div></div>`;
}

function render() {
  app.innerHTML = shellMarkup();
  refreshIcons();
}

function navigate(screen) {
  state.screen = screen;
  state.mobileOpen = false;
  render();
  document.querySelector("#main-content")?.focus({ preventScroll: true });
}

function stopCameraStream() {
  if (activeCameraStream) {
    activeCameraStream.getTracks().forEach((t) => t.stop());
    activeCameraStream = null;
  }
}

function closeModal() {
  stopCameraStream();
  modalRoot.innerHTML = "";
}

function openModal(title, content, extraClass = "") {
  modalRoot.innerHTML = `<div class="modal-backdrop" data-close-modal><section class="modal ${escapeAttribute(extraClass)}" role="dialog" aria-modal="true" aria-labelledby="modal-title"><header><h2 id="modal-title">${escapeHtml(title)}</h2><button class="icon-btn" data-close-modal aria-label="Close dialog">${icon("x")}</button></header>${content}</section></div>`;
  refreshIcons();
}

function confirmModal(title, text, actionLabel, action) {
  openModal(
    title,
    `<div class="confirm-content"><p>${escapeHtml(text)}</p><div class="modal-actions"><button class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-danger" data-confirm-action="${escapeAttribute(action)}">${escapeHtml(actionLabel)}</button></div></div>`
  );
}

async function openCameraModal() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showToast("Camera API is unavailable in this browser. Use Browse image instead.", "error");
    return;
  }
  openModal(
    "Capture pill photo",
    `<div class="camera-modal-body"><video id="camera-video" autoplay playsinline class="camera-preview"></video><div class="modal-actions"><button class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-primary" data-capture-photo>${icon("camera")} Capture photo</button></div></div>`
  );
  try {
    activeCameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    const video = document.querySelector("#camera-video");
    if (video) video.srcObject = activeCameraStream;
  } catch (err) {
    closeModal();
    showToast(`Camera access failed: ${userMessage(err)}`, "error");
  }
}

function captureCameraFrame() {
  const video = document.querySelector("#camera-video");
  if (!video || !video.videoWidth) {
    showToast("Camera stream not ready yet.", "error");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(
    (blob) => {
      if (!blob) {
        showToast("Could not capture image.", "error");
        return;
      }
      const file = new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
      closeModal();
      loadImage(file);
    },
    "image/jpeg",
    0.92
  );
}

async function seedSampleCabinet() {
  const sampleIds = ["HK-41421", "HK-27294", "HK-44466", "HK-49649", "HK-65248"];
  let added = 0;
  for (const cid of sampleIds) {
    const item = state.catalog.find((c) => c.catalog_id === cid);
    if (!item) continue;
    const ingNames = item.ingredient_ids
      .map((id) => state.ingredientLookup[id]?.canonical_name || id.replace(/^ing_/, ""))
      .join(" + ");
    upsertMedicine({
      id: `med-sample-${cid}`,
      catalog_id: item.catalog_id,
      name: item.display_name,
      ingredient: ingNames,
      ingredient_ids: item.ingredient_ids,
      strength: item.strength || "Standard",
      form: "Tablet",
      addedAt: new Date().toISOString().slice(0, 10),
      source: "Sample test entry",
      confirmed_by_user: true
    });
    added += 1;
  }
  await refreshLiveAuditCount();
  showToast(`Loaded ${added} sample MEDISEG medicines into cabinet.`);
  navigate("cabinet");
}

document.addEventListener("click", async (event) => {
  if (event.target.matches(".modal-backdrop")) {
    closeModal();
    return;
  }
  if (event.target.matches(".mobile-overlay")) {
    state.mobileOpen = false;
    render();
    return;
  }
  const target = event.target.closest("button, [role=button], [data-navigate]");
  if (!target) return;
  if (target.dataset.navigate) {
    event.preventDefault();
    navigate(target.dataset.navigate);
    return;
  }
  if (target.dataset.toggleMobile !== undefined) {
    state.mobileOpen = !state.mobileOpen;
    render();
    return;
  }
  if (target.dataset.closeMobile !== undefined) {
    state.mobileOpen = false;
    render();
    return;
  }
  if (target.dataset.closeModal !== undefined) {
    closeModal();
    return;
  }
  if (target.dataset.openCamera !== undefined) {
    await openCameraModal();
    return;
  }
  if (target.dataset.capturePhoto !== undefined) {
    captureCameraFrame();
    return;
  }
  if (target.dataset.browseImage !== undefined || target.dataset.changeImage !== undefined) {
    document.querySelector("#image-input")?.click();
    return;
  }
  if (target.dataset.removeImage !== undefined) {
    removeImage();
    render();
    return;
  }
  if (target.dataset.loadSample) {
    try {
      await loadDemoSample(target.dataset.loadSample);
    } catch (error) {
      showToast(userMessage(error), "error");
    }
    return;
  }
  if (target.dataset.selectModel) {
    setScanCatalog(target.dataset.selectModel);
    render();
    return;
  }
  if (target.dataset.useModel) {
    setScanCatalog(target.dataset.useModel);
    showToast(`Selected ${target.dataset.useModel}. Upload or choose a test photo to scan.`);
    navigate("scanner");
    return;
  }
  if (target.dataset.rescanCatalog) {
    setScanCatalog(target.dataset.rescanCatalog);
    target.disabled = true;
    target.innerHTML = `${icon("loader-circle")} Re-scanning with ${escapeHtml(target.dataset.rescanCatalog)}...`;
    refreshIcons();
    try {
      const outcome = await runRealScan();
      if (!outcome.ok) {
        showToast(outcome.message, "error");
        render();
      } else {
        showToast(`Re-scanned with ${target.dataset.rescanCatalog}: ${outcome.count} region(s).`);
        navigate("results");
      }
    } catch (error) {
      showToast(userMessage(error), "error");
      render();
    }
    return;
  }
  if (target.dataset.compareAll !== undefined) {
    target.disabled = true;
    target.innerHTML = `${icon("loader-circle")} Comparing all 5 models...`;
    refreshIcons();
    try {
      const outcome = await runComparisonScan();
      if (!outcome.ok) {
        showToast(outcome.message, "error");
        render();
      } else {
        showToast(`Compared ${outcome.count} models on the uploaded photo.`);
        navigate("compare");
      }
    } catch (error) {
      showToast(userMessage(error), "error");
      render();
    }
    return;
  }
  if (target.dataset.openCompareModel) {
    try {
      applyCompareModelResult(target.dataset.openCompareModel);
      navigate("results");
    } catch (error) {
      showToast(userMessage(error), "error");
    }
    return;
  }
  if (target.dataset.startScan !== undefined) {
    target.disabled = true;
    target.innerHTML = `${icon("loader-circle")} Running local scan...`;
    refreshIcons();
    try {
      const outcome = await runRealScan();
      if (!outcome.ok) {
        showToast(outcome.message, "error");
        render();
      } else {
        showToast(`Analyzed ${outcome.count} pill region(s). Review each prediction before confirming.`);
        navigate("results");
      }
    } catch (error) {
      showToast(userMessage(error), "error");
      render();
    }
    return;
  }
  if (target.dataset.selectCandidate) {
    const [cropId, catalogId] = target.dataset.selectCandidate.split("|");
    selectCandidate(cropId, catalogId);
    render();
    return;
  }
  if (target.dataset.openEnroll) {
    const det = scannerState.detections.find((d) => d.crop_id === target.dataset.openEnroll);
    if (!det) return;
    openModal("Register & teach unseen pill", enrollUnseenModalMarkup(det, state.ingredients));
    return;
  }
  if (target.dataset.deleteCustom) {
    try {
      await deleteCustomPillApi(target.dataset.deleteCustom);
      state.customPills = state.customPills.filter((c) => c.custom_id !== target.dataset.deleteCustom);
      showToast("Removed enrolled unseen pill.");
      render();
    } catch (error) {
      showToast(userMessage(error), "error");
    }
    return;
  }
  if (target.dataset.confirmPill || target.dataset.rejectPill || target.dataset.unknownPill) {
    const cropId = target.dataset.confirmPill ?? target.dataset.rejectPill ?? target.dataset.unknownPill;
    const status = target.dataset.confirmPill ? "confirmed" : target.dataset.rejectPill ? "rejected" : "unknown";
    try {
      resolvePill(cropId, status, state.ingredientLookup);
      if (status === "confirmed") await refreshLiveAuditCount();
      showToast(status === "confirmed" ? "Confirmed medicine saved to local cabinet." : `Pill marked ${status}.`);
      render();
    } catch (error) {
      showToast(userMessage(error), "error");
    }
    return;
  }
  if (target.dataset.addMedicine !== undefined) {
    openModal("Add manual medicine", medicineFormMarkup({}, state.ingredients));
    return;
  }
  if (target.dataset.editMedicine) {
    openModal("Edit medicine", medicineFormMarkup(findMedicine(target.dataset.editMedicine), state.ingredients));
    return;
  }
  if (target.dataset.deleteMedicine) {
    confirmModal("Delete medicine?", "This removes the selected medicine from your local cabinet.", "Delete medicine", `medicine:${target.dataset.deleteMedicine}`);
    return;
  }
  if (target.dataset.deleteScan) {
    confirmModal("Delete scan record?", "This removes the scan summary record from local history.", "Delete record", `scan:${target.dataset.deleteScan}`);
    return;
  }
  if (target.dataset.runAudit !== undefined) {
    target.disabled = true;
    target.innerHTML = `${icon("loader-circle")} Checking local rules...`;
    refreshIcons();
    try {
      state.audit.result = await runAudit(state.audit.selectedIds);
      render();
    } catch (error) {
      showToast(userMessage(error), "error");
      render();
    }
    return;
  }
  if (target.dataset.seedSamples !== undefined) {
    await seedSampleCabinet();
    return;
  }
  if (target.dataset.clearData !== undefined) {
    confirmModal("Delete all local data?", "This permanently removes all medicines, scan history, and image previews from this browser.", "Delete all", "clear-data");
    return;
  }
  if (target.dataset.confirmAction) {
    const [kind, id] = target.dataset.confirmAction.split(":");
    let operation;
    if (kind === "medicine") operation = deleteMedicine(id);
    if (kind === "scan") operation = deleteHistory(id);
    if (kind === "clear-data") operation = clearAllLocalData();
    if (!operation?.ok) {
      showToast(operation?.message ?? "Could not update local storage.", "error");
      return;
    }
    if (kind === "clear-data") {
      removeImage();
      state.audit = { selectedIds: [], result: null, liveFlagCount: 0 };
      showToast("All local medicines, history, and image previews deleted.");
    }
    if (kind === "medicine") {
      state.audit.selectedIds = state.audit.selectedIds.filter((s) => s !== id);
      state.audit.result = null;
      await refreshLiveAuditCount();
      showToast("Medicine deleted.");
    }
    if (kind === "scan") showToast("Scan record deleted.");
    closeModal();
    render();
  }
});

document.addEventListener("change", (event) => {
  if (event.target.id === "image-input") {
    try {
      loadImage(event.target.files?.[0]);
    } catch (error) {
      showToast(userMessage(error), "error");
    }
  }
  if (event.target.id === "scan-catalog") {
    setScanCatalog(event.target.value);
    render();
  }
  if (event.target.id === "scan-mode") {
    setScanMode(event.target.value);
    render();
  }
  if (event.target.matches(".medicine-check input")) {
    state.audit.selectedIds = [...document.querySelectorAll(".medicine-check input:checked")].map((input) => input.value);
    state.audit.result = null;
    render();
  }
  if (event.target.id === "medicine-filter") {
    state.cabinet.filter = event.target.value;
    render();
  }
});

document.addEventListener("input", (event) => {
  if (event.target.id === "medicine-search") {
    state.cabinet.query = event.target.value;
    const position = event.target.selectionStart;
    render();
    const input = document.querySelector("#medicine-search");
    input?.focus();
    input?.setSelectionRange(position, position);
  }
});

document.addEventListener("submit", async (event) => {
  if (event.target.id === "enroll-unseen-form") {
    event.preventDefault();
    const formData = new FormData(event.target);
    const cropId = String(formData.get("crop_id") || "");
    const cropDataUrl = String(formData.get("crop_data_url") || "");
    const displayName = String(formData.get("display_name") || "").trim();
    const imprint = String(formData.get("imprint") || "").trim();
    const strength = String(formData.get("strength") || "").trim() || "Standard";
    const formVal = String(formData.get("form") || "").trim() || "Tablet";
    const teachAi = formData.get("teach_ai") === "1";

    const checkedIngs = formData.getAll("ingredient_ids").map((v) => String(v).trim()).filter(Boolean);
    const customRaw = String(formData.get("custom_ingredients") || "").trim();
    const customIngs = customRaw
      ? customRaw
          .split(",")
          .map((s) => s.trim().toLowerCase())
          .filter(Boolean)
          .map((s) => `ing_${s.replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "")}`)
          .filter((s) => s !== "ing_")
      : [];
    const ingredientIds = [...new Set([...checkedIngs, ...customIngs])];

    if (!displayName || !ingredientIds.length) {
      showToast("Enter the medicine name and at least one active ingredient.", "error");
      return;
    }
    try {
      let customId = null;
      if (teachAi && cropDataUrl) {
        const res = await enrollCustomPillApi({
          display_name: displayName,
          ingredient_ids: ingredientIds,
          strength,
          imprint,
          form: formVal,
          crop_data_url: cropDataUrl
        });
        if (res?.item) {
          customId = res.item.custom_id;
          state.customPills = [...state.customPills, res.item];
        }
      }
      enrollDetectionAsSaved(
        cropId,
        { customId, displayName, ingredientIds, strength, form: formVal },
        state.ingredientLookup
      );
      closeModal();
      await refreshLiveAuditCount();
      showToast(
        teachAi
          ? `Saved ${displayName} to cabinet & taught local AI to recognize it in future scans.`
          : `Saved ${displayName} to local Medicine Cabinet.`
      );
      render();
    } catch (error) {
      showToast(userMessage(error), "error");
    }
    return;
  }
  if (event.target.id !== "medicine-form") return;
  event.preventDefault();
  try {
    saveMedicineFromForm(event.target, state.ingredientLookup);
    closeModal();
    await refreshLiveAuditCount();
    showToast("Medicine saved locally.");
    render();
  } catch (error) {
    showToast(userMessage(error), "error");
  }
});

document.addEventListener("keydown", (event) => {
  if (event.target.id === "drop-zone" && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    document.querySelector("#image-input")?.click();
  }
});

document.addEventListener("dragover", (event) => {
  const zone = event.target.closest("#drop-zone");
  if (zone) {
    event.preventDefault();
    zone.classList.add("dragging");
  }
});

document.addEventListener("dragleave", (event) => event.target.closest("#drop-zone")?.classList.remove("dragging"));
document.addEventListener("drop", (event) => {
  const zone = event.target.closest("#drop-zone");
  if (!zone) return;
  event.preventDefault();
  zone.classList.remove("dragging");
  try {
    loadImage(event.dataTransfer.files?.[0]);
  } catch (error) {
    showToast(userMessage(error), "error");
  }
});

window.addEventListener("scanner-image-pending", () => render());
window.addEventListener("scanner-image-loaded", () => {
  render();
  showToast("Photo loaded locally. Click Run local scan.");
});
window.addEventListener("scanner-image-error", (event) => {
  render();
  showToast(event.detail || "The selected image could not be read.", "error");
});
window.addEventListener("storage-error", (event) => showToast(event.detail || "Browser storage is unavailable.", "error"));

async function bootstrap() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
  render();
  try {
    const [health, modelsData, catalogData, samplesData, customData] = await Promise.all([
      fetchHealth(),
      fetchModels(),
      fetchCatalog(),
      fetchDemoSamples(),
      fetchCustomPills().catch(() => ({ items: [] }))
    ]);
    state.health = health;
    state.models = modelsData;
    state.catalog = catalogData.items || [];
    state.customPills = customData.items || [];
    state.ingredients = catalogData.ingredients || [];
    state.ingredientLookup = Object.fromEntries(state.ingredients.map((i) => [i.ingredient_id, i]));
    setAvailableCatalogs(health.available_catalogs || ["mediseg_32"]);
    setComparisonBenchmarks(modelsData.comparison || {});
    setDemoSamples(samplesData.samples || []);
    await refreshLiveAuditCount();
    render();
  } catch (error) {
    showToast(`Local API connection issue: ${userMessage(error)}`, "error");
  }
}

bootstrap();
