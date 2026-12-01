import { auditMarkup, runAudit } from "./audit.js";
import { cabinetMarkup, deleteMedicine, findMedicine, medicineFormMarkup, saveMedicineFromForm } from "./medicines.js";
import { clearDemoData, deleteHistory, getHistory, getMedicines, initializeDemoData } from "./storage.js";
import { loadImage, removeImage, resolvePill, resultsMarkup, runDemoScan, scannerMarkup, selectCandidate } from "./scanner.js";
import { escapeAttribute, escapeHtml, userMessage } from "./utils.js";

const state = { screen: "dashboard", cabinet: { query: "", filter: "all" }, audit: { selectedIds: [], result: null }, mobileOpen: false };
const app = document.querySelector("#app");
const modalRoot = document.querySelector("#modal-root");
const navItems = [
  ["dashboard", "layout-dashboard", "Dashboard"], ["scanner", "scan-line", "Pill Scanner"], ["cabinet", "pill", "Medicine Cabinet"],
  ["audit", "shield-alert", "Interaction Audit"], ["history", "history", "Scan History"], ["settings", "settings-2", "Privacy & Settings"]
];

function icon(name) { return `<i data-lucide="${name}"></i>`; }
function refreshIcons() { window.lucide?.createIcons(); }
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
  setTimeout(() => toast.remove(), 3800);
}

const initializationResult = initializeDemoData();
if (!initializationResult.ok) showToast(initializationResult.message, "error");

function statCard(iconName, value, label, tone = "blue") { return `<article class="stat-card ${tone}"><div class="stat-icon">${icon(iconName)}</div><div><strong>${value}</strong><span>${label}</span></div></article>`; }
function reviewedCount(scan) { return Number.isFinite(scan.reviewed) ? scan.reviewed : scan.status === "Completed" ? scan.detected : scan.confirmed ?? 0; }
function statusTone(status) { return status === "Completed" ? "safe" : status === "Needs review" ? "muted" : "pending"; }

function dashboardMarkup() {
  const medicines = getMedicines();
  const history = getHistory();
  const alerts = runAudit(medicines.map((medicine) => medicine.id)).findings.length;
  const pendingReviews = history.reduce((sum, scan) => sum + Math.max(0, scan.detected - reviewedCount(scan)), 0);
  return `<section class="welcome"><div><p class="eyebrow">Good afternoon</p><h1>Keep the review in your hands.</h1><p>MediLens Local is an offline-first academic prototype for a careful, confirmation-led pill review workflow.</p><div class="welcome-actions"><button class="btn btn-primary" data-navigate="scanner">${icon("scan-line")} Scan demo pills</button><button class="btn btn-secondary" data-navigate="audit">${icon("shield-check")} Run local audit</button></div></div><div class="workflow-orbit"><div class="orbit-core">${icon("shield-check")}<strong>Local demo</strong><small>No uploads</small></div><span class="orbit-dot one"></span><span class="orbit-dot two"></span><span class="orbit-dot three"></span></div></section>
  <section class="stat-grid">${statCard("scan-search", history.length, "Total demo scans")}${statCard("badge-check", medicines.length, "Confirmed medicines", "green")}${statCard("clock-3", pendingReviews, "Pending reviews", "amber")}${statCard("shield-alert", alerts, "Illustrative audit flags", "red")}</section>
  <div class="dashboard-grid"><section class="panel"><div class="panel-heading"><div><p class="eyebrow">Recent activity</p><h2>Scan history</h2></div><button class="text-button" data-navigate="history">View all ${icon("arrow-up-right")}</button></div><div class="activity-list">${history.slice(0, 4).map((scan) => `<div class="activity-row"><span class="activity-icon">${icon("scan-line")}</span><div><strong>${scan.detected} pills detected</strong><small>${escapeHtml(formatDateTime(scan.date))} &middot; ${reviewedCount(scan)}/${scan.detected} reviewed</small></div><span class="status-pill ${statusTone(scan.status)}">${escapeHtml(scan.status)}</span></div>`).join("") || `<div class="empty-inline">No demo scans yet.</div>`}</div></section>
  <section class="panel quick-panel"><div class="panel-heading"><div><p class="eyebrow">Start here</p><h2>Quick actions</h2></div></div><button class="quick-action" data-navigate="scanner"><span>${icon("camera")}</span><div><strong>Scan pills</strong><small>Import a local demo image</small></div>${icon("arrow-right")}</button><button class="quick-action" data-navigate="cabinet"><span>${icon("pill")}</span><div><strong>Medicine list</strong><small>Review confirmed entries</small></div>${icon("arrow-right")}</button><button class="quick-action" data-navigate="audit"><span>${icon("shield-alert")}</span><div><strong>Safety audit</strong><small>Run limited demo rules</small></div>${icon("arrow-right")}</button></section></div>
  <section class="info-banner"><i data-lucide="wifi-off"></i><div><strong>Core demo workflow is local</strong><p>No backend or API is used. The optional Lucide icon CDN may make an initial network request; text labels remain usable if it is unavailable.</p></div></section>`;
}

function formatDateTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }).format(date);
}

function historyMarkup() {
  const history = getHistory();
  const rows = history.length ? history.map((scan) => `<tr><td><strong>${escapeHtml(formatDateTime(scan.date))}</strong><span class="subtle">Demo-only record</span></td><td>${scan.detected} pills</td><td>${scan.confirmed} pills</td><td>${reviewedCount(scan)} of ${scan.detected}</td><td><span class="status-pill ${statusTone(scan.status)}">${escapeHtml(scan.status)}</span></td><td><div class="table-actions"><button class="icon-btn" data-view-scan="${escapeAttribute(scan.id)}" aria-label="View scan details">${icon("eye")}</button><button class="icon-btn danger" data-delete-scan="${escapeAttribute(scan.id)}" aria-label="Delete scan">${icon("trash-2")}</button></div></td></tr>`).join("") : `<tr><td colspan="6"><div class="empty-inline">No scan history yet.</div></td></tr>`;
  return `<section class="page-heading"><div><p class="eyebrow">Local demo records</p><h1>Scan history</h1><p>History tracks simulated image-review sessions. Images are not retained in this history.</p></div></section><section class="panel"><div class="table-wrap"><table><thead><tr><th>Scan time</th><th>Detected</th><th>Confirmed</th><th>Reviewed</th><th>Status</th><th><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table></div></section>`;
}

function settingsMarkup() {
  return `<section class="page-heading"><div><p class="eyebrow">Prototype controls</p><h1>Privacy & settings</h1><p>Understand how the browser-based academic demo handles its temporary local data.</p></div></section><div class="settings-stack"><section class="panel settings-card"><div class="settings-icon">${icon("wifi-off")}</div><div><h2>Offline-first core workflow</h2><p>The scanner, cabinet, and audit use no API endpoints or backend. Lucide icons load from an optional CDN when the browser is online; the interface uses system font fallbacks and remains labeled if icons are unavailable.</p></div><span class="status-pill safe">Local core</span></section><section class="panel settings-card"><div class="settings-icon">${icon("lock-keyhole")}</div><div><h2>Local data handling</h2><p>Selected image previews stay in the current browser session. Medicine entries and demo history are saved only in this browser&rsquo;s LocalStorage to demonstrate persistence.</p></div></section><section class="panel settings-card"><div class="settings-icon">${icon("shield-alert")}</div><div><h2>Medical safety notice</h2><p>This is not a clinical tool. All detection and audit information is fictional demo content, coverage is limited, and users must never act on it as medical advice.</p></div></section><section class="panel danger-zone"><div><p class="eyebrow">Demo data</p><h2>Clear local demo data</h2><p>Replaces browser-stored medicine entries and scan history with the original sample dataset for this prototype.</p></div><button class="btn btn-danger" data-clear-data>${icon("trash-2")} Clear demo data</button></section></div>`;
}

function mainMarkup() {
  if (state.screen === "scanner") return scannerMarkup();
  if (state.screen === "results") return resultsMarkup();
  if (state.screen === "cabinet") return cabinetMarkup(state.cabinet);
  if (state.screen === "audit") return auditMarkup(state.audit.selectedIds, state.audit.result);
  if (state.screen === "history") return historyMarkup();
  if (state.screen === "settings") return settingsMarkup();
  return dashboardMarkup();
}

function shellMarkup() {
  const crumb = navItems.find(([id]) => id === state.screen)?.[2] ?? "Detection Results";
  return `<div class="app-shell"><aside class="sidebar ${state.mobileOpen ? "open" : ""}"><a class="brand" href="#" data-navigate="dashboard"><img src="assets/logo.svg" alt=""><span>MediLens<em>LOCAL</em></span></a><nav aria-label="Main navigation">${navItems.map(([id, iconName, label]) => `<button class="nav-link ${state.screen === id || (id === "scanner" && state.screen === "results") ? "active" : ""}" data-navigate="${id}">${icon(iconName)}<span>${label}</span></button>`).join("")}</nav><div class="sidebar-bottom"><div class="offline-card">${icon("wifi-off")}<div><strong>Offline demo</strong><small>Local browser storage</small></div></div><div class="profile"><div>TM</div><span><strong>Team 84</strong><small>Academic prototype</small></span>${icon("more-horizontal")}</div></div></aside><div class="mobile-overlay ${state.mobileOpen ? "visible" : ""}" data-close-mobile></div><div class="content-shell"><header class="topbar"><button class="icon-btn menu-btn" data-toggle-mobile aria-label="Open menu">${icon("menu")}</button><div class="crumb"><span>On-device polypharmacy</span><i data-lucide="chevron-right"></i><strong>${crumb}</strong></div><div class="topbar-right"><span class="connection"><i></i> Offline</span><button class="icon-btn" data-navigate="settings" aria-label="Settings">${icon("settings-2")}</button></div></header><main id="main-content" tabindex="-1">${mainMarkup()}</main></div></div>`;
}

function render() { app.innerHTML = shellMarkup(); refreshIcons(); }
function navigate(screen) { state.screen = screen; state.mobileOpen = false; render(); document.querySelector("#main-content")?.focus({ preventScroll: true }); }
function closeModal() { modalRoot.innerHTML = ""; }
function openModal(title, content, extraClass = "") { modalRoot.innerHTML = `<div class="modal-backdrop" data-close-modal><section class="modal ${escapeAttribute(extraClass)}" role="dialog" aria-modal="true" aria-labelledby="modal-title"><header><h2 id="modal-title">${escapeHtml(title)}</h2><button class="icon-btn" data-close-modal aria-label="Close dialog">${icon("x")}</button></header>${content}</section></div>`; refreshIcons(); }
function confirmModal(title, text, actionLabel, action) { openModal(title, `<div class="confirm-content"><p>${escapeHtml(text)}</p><div class="modal-actions"><button class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-danger" data-confirm-action="${escapeAttribute(action)}">${escapeHtml(actionLabel)}</button></div></div>`); }

document.addEventListener("click", (event) => {
  if (event.target.matches(".modal-backdrop")) { closeModal(); return; }
  if (event.target.matches(".mobile-overlay")) { state.mobileOpen = false; render(); return; }
  const target = event.target.closest("button, [role=button], [data-navigate]");
  if (!target) return;
  if (target.dataset.navigate) { event.preventDefault(); navigate(target.dataset.navigate); return; }
  if (target.dataset.toggleMobile !== undefined) { state.mobileOpen = !state.mobileOpen; render(); return; }
  if (target.dataset.closeMobile !== undefined) { state.mobileOpen = false; render(); return; }
  if (target.dataset.closeModal !== undefined) { closeModal(); return; }
  if (target.dataset.browseImage !== undefined || target.dataset.changeImage !== undefined) { document.querySelector("#image-input")?.click(); return; }
  if (target.dataset.removeImage !== undefined) { removeImage(); render(); return; }
  if (target.dataset.startScan !== undefined) {
    target.disabled = true;
    target.innerHTML = `${icon("loader-circle")} Simulating quality check...`;
    refreshIcons();
    setTimeout(() => { if (target.isConnected) { target.innerHTML = `${icon("loader-circle")} Simulating pill detection...`; refreshIcons(); } }, 800);
    setTimeout(() => { try { runDemoScan(); showToast("Demo scan complete. Review each prediction manually."); navigate("results"); } catch (error) { showToast(userMessage(error), "error"); render(); } }, 1800);
    return;
  }
  if (target.dataset.selectCandidate) { const [pillId, candidateId] = target.dataset.selectCandidate.split("|"); selectCandidate(pillId, candidateId); render(); return; }
  if (target.dataset.confirmPill || target.dataset.rejectPill || target.dataset.unknownPill) {
    const pillId = target.dataset.confirmPill ?? target.dataset.rejectPill ?? target.dataset.unknownPill;
    const status = target.dataset.confirmPill ? "confirmed" : target.dataset.rejectPill ? "rejected" : "unknown";
    try { resolvePill(pillId, status); showToast(status === "confirmed" ? "Demo medicine added to the local cabinet." : `Pill ${status}.`); render(); } catch (error) { showToast(userMessage(error), "error"); }
    return;
  }
  if (target.dataset.addMedicine !== undefined) { openModal("Add manual demo medicine", medicineFormMarkup()); return; }
  if (target.dataset.editMedicine) { openModal("Edit demo medicine", medicineFormMarkup(findMedicine(target.dataset.editMedicine))); return; }
  if (target.dataset.deleteMedicine) { confirmModal("Delete medicine?", "This removes the selected local demo entry. This action cannot be undone in this browser.", "Delete medicine", `medicine:${target.dataset.deleteMedicine}`); return; }
  if (target.dataset.deleteScan) { confirmModal("Delete scan record?", "This removes the local demo history record. It does not affect medicine cabinet entries.", "Delete record", `scan:${target.dataset.deleteScan}`); return; }
  if (target.dataset.viewScan) { showToast("This demo history stores summary details only; image previews are not retained."); return; }
  if (target.dataset.runAudit !== undefined) { state.audit.result = runAudit(state.audit.selectedIds); render(); return; }
  if (target.dataset.clearData !== undefined) { confirmModal("Clear local demo data?", "This replaces LocalStorage records with the initial sample dataset. Image previews are cleared from the current session.", "Clear and restore", "clear-data"); return; }
  if (target.dataset.confirmAction) {
    const [kind, id] = target.dataset.confirmAction.split(":");
    let operation;
    if (kind === "medicine") operation = deleteMedicine(id);
    if (kind === "scan") operation = deleteHistory(id);
    if (kind === "clear-data") operation = clearDemoData();
    if (!operation?.ok) { showToast(operation?.message ?? "The change could not be saved.", "error"); return; }
    if (kind === "clear-data") { removeImage(); state.audit = { selectedIds: [], result: null }; showToast("Demo data restored to its initial sample state."); }
    if (kind === "medicine") showToast("Demo medicine deleted.");
    if (kind === "scan") showToast("Demo scan record deleted.");
    closeModal();
    render();
  }
});

document.addEventListener("change", (event) => {
  if (event.target.id === "image-input") { try { loadImage(event.target.files?.[0]); } catch (error) { showToast(userMessage(error), "error"); } }
  if (event.target.matches(".medicine-check input")) { state.audit.selectedIds = [...document.querySelectorAll(".medicine-check input:checked")].map((input) => input.value); state.audit.result = null; render(); }
  if (event.target.id === "medicine-filter") { state.cabinet.filter = event.target.value; render(); }
});
document.addEventListener("input", (event) => { if (event.target.id === "medicine-search") { state.cabinet.query = event.target.value; const position = event.target.selectionStart; render(); const input = document.querySelector("#medicine-search"); input?.focus(); input?.setSelectionRange(position, position); } });
document.addEventListener("submit", (event) => { if (event.target.id !== "medicine-form") return; event.preventDefault(); try { saveMedicineFromForm(event.target); closeModal(); showToast("Demo medicine saved locally."); render(); } catch (error) { showToast(userMessage(error), "error"); } });
document.addEventListener("keydown", (event) => { if (event.target.id === "drop-zone" && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); document.querySelector("#image-input")?.click(); } });
document.addEventListener("dragover", (event) => { const zone = event.target.closest("#drop-zone"); if (zone) { event.preventDefault(); zone.classList.add("dragging"); } });
document.addEventListener("dragleave", (event) => event.target.closest("#drop-zone")?.classList.remove("dragging"));
document.addEventListener("drop", (event) => { const zone = event.target.closest("#drop-zone"); if (!zone) return; event.preventDefault(); zone.classList.remove("dragging"); try { loadImage(event.dataTransfer.files?.[0]); } catch (error) { showToast(userMessage(error), "error"); } });
window.addEventListener("scanner-image-pending", () => render());
window.addEventListener("scanner-image-loaded", () => { render(); showToast("Image loaded locally. Ready for simulated quality check."); });
window.addEventListener("scanner-image-error", (event) => { render(); showToast(event.detail || "The selected image could not be read.", "error"); });
window.addEventListener("storage-error", (event) => showToast(event.detail || "Browser storage is unavailable.", "error"));

render();
