import { compareModelsScan, fetchDemoSampleFile, scanPillImage } from "./api.js";
import { addHistory, getHistory, saveHistory, upsertMedicine } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export const scannerState = {
  imageUrl: "",
  imageName: "",
  selectedFile: null,
  catalog: "mediseg_32",
  scanMode: "auto",
  availableCatalogs: ["mediseg_32"],
  comparisonBenchmarks: {},
  comparisonScan: null,
  qualityReport: null,
  timingMs: null,
  cropSource: "detector",
  unknownThreshold: 0.85,
  detections: [],
  activeScanId: null,
  samples: []
};

const CATALOG_LABELS = {
  mediseg_32: "MEDISEG 32 (Multi-Pill + DailyMed Ingredients)",
  epillid_40: "ePillID 40 (US NDC Catalog · 72.5% Top-1)",
  epillid_100: "ePillID 100 (US NDC Catalog · 63.0% Top-1)",
  epillid_250: "ePillID 250 (US NDC Catalog · 63.2% Top-1)",
  epillid_648: "ePillID 648 (US NDC Catalog · 57.4% Top-1)"
};

const MODEL_CARDS = {
  mediseg_32: { title: "MEDISEG 32", classes: "32 classes", sub: "LiteRT · 87.9% T1" },
  epillid_40: { title: "ePillID 40", classes: "40 classes", sub: "PyTorch · 72.5% T1" },
  epillid_100: { title: "ePillID 100", classes: "100 classes", sub: "PyTorch · 63.0% T1" },
  epillid_250: { title: "ePillID 250", classes: "250 classes", sub: "PyTorch · 63.2% T1" },
  epillid_648: { title: "ePillID 648", classes: "648 classes", sub: "PyTorch · 57.4% T1" }
};

const ALLOWED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;
let activeReader = null;
let imageLoadVersion = 0;

export function setDemoSamples(samples) {
  scannerState.samples = Array.isArray(samples) ? samples : [];
}

export function setAvailableCatalogs(catalogs) {
  if (Array.isArray(catalogs) && catalogs.length) {
    scannerState.availableCatalogs = catalogs;
    if (!catalogs.includes(scannerState.catalog)) {
      scannerState.catalog = catalogs[0];
    }
  }
}

export function setComparisonBenchmarks(benchmarks) {
  scannerState.comparisonBenchmarks = benchmarks && typeof benchmarks === "object" ? benchmarks : {};
}

export function setScanCatalog(catalog) {
  if (scannerState.availableCatalogs.includes(catalog)) {
    scannerState.catalog = catalog;
  }
}

export function setScanMode(mode) {
  if (["auto", "multi_pill", "single_pill"].includes(mode)) {
    scannerState.scanMode = mode;
  }
}

function qualityBannerMarkup() {
  const q = scannerState.qualityReport;
  if (!q) {
    const hasImage = Boolean(scannerState.imageUrl);
    return `<div class="quality-card ${hasImage ? "quality-ready" : ""}" role="status"><i data-lucide="${hasImage ? "badge-check" : "image"}"></i><div><strong>${hasImage ? "Photo ready for local scan" : "Waiting for a pill photo"}</strong><span>${hasImage ? "Quality check (&ge;128x128px) + local inference will run on this device." : "Upload any pill photo, use your webcam, or test a held-out sample below."}</span></div></div>`;
  }
  const ok = q.status === "OK";
  const m = q.metrics || {};
  const metricText = m.width ? `${m.width}x${m.height}px · Brightness ${m.mean_brightness} · Blur variance ${m.blur_variance}` : "";
  const reasons = q.reasons?.length ? ` (${q.reasons.join(", ")})` : "";
  return `<div class="quality-card ${ok ? "quality-ready" : "quality-failed"}" role="status"><i data-lucide="${ok ? "badge-check" : "triangle-alert"}"></i><div><strong>Quality status: ${escapeHtml(q.status)}${escapeHtml(reasons)}</strong><span>${escapeHtml(q.message)}${metricText ? ` · ${escapeHtml(metricText)}` : ""}</span></div></div>`;
}

export function scannerMarkup() {
  const hasImage = Boolean(scannerState.imageUrl);
  const uploadContent = hasImage
    ? `<img src="${escapeAttribute(scannerState.imageUrl)}" alt="Selected pill photo preview"><div class="image-actions"><button class="btn btn-light" data-change-image aria-label="Choose a different image"><i data-lucide="replace"></i> Change</button><button class="btn btn-light danger-text" data-remove-image aria-label="Remove selected image"><i data-lucide="x"></i> Remove</button></div>`
    : `<i data-lucide="image-up" class="upload-icon"></i><strong>Drop a pill photo here</strong><span id="upload-help">PNG, JPG or WEBP (&ge;128px, up to 10 MB). Processed in RAM, never saved to disk.</span><div class="upload-btns"><button class="btn btn-secondary" data-browse-image><i data-lucide="folder-open"></i> Browse image</button><button class="btn btn-ghost" data-open-camera><i data-lucide="camera"></i> Use camera</button></div>`;

  const modelCards = scannerState.availableCatalogs
    .map((c) => {
      const meta = MODEL_CARDS[c] || { title: c, classes: "", sub: "" };
      const b = scannerState.comparisonBenchmarks[c];
      const top1Text = b?.test_top1 != null ? `${(b.test_top1 * 100).toFixed(1)}% T1 · ${(b.test_top5 * 100).toFixed(1)}% T5` : meta.sub;
      return `<button type="button" class="model-chip-card ${scannerState.catalog === c ? "active" : ""}" data-select-model="${escapeAttribute(c)}" aria-pressed="${scannerState.catalog === c}"><div class="model-chip-top"><strong>${escapeHtml(meta.title)}</strong><span class="model-class-pill">${escapeHtml(meta.classes)}</span></div><small>${escapeHtml(c === "mediseg_32" ? "LiteRT .tflite" : "PyTorch .pt")} · ${escapeHtml(top1Text)}</small></button>`;
    })
    .join("");

  const samplesMarkup = scannerState.samples.length
    ? `<div class="sample-bar"><span>Or load a held-out test photo:</span><div class="sample-chips">${scannerState.samples.map((s) => `<button class="btn btn-ghost btn-sm" data-load-sample="${escapeAttribute(s.id)}"><i data-lucide="image"></i> ${escapeHtml(s.label)}</button>`).join("")}</div></div>`
    : "";

  return `<section class="page-heading"><div><p class="eyebrow">Unified local inference engine</p><h1>Pill scanner</h1><p>Select any trained model (32, 40, 100, 250, or 648 classes) or run all 5 side-by-side on one photo.</p></div><span class="status-pill offline"><i data-lucide="wifi-off"></i> 100% local inference</span></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Academic prototype only.</strong> Model predictions are candidate suggestions. Compare against the reference image and original packaging before confirming.</div></section>
  <div class="scanner-grid"><section class="panel upload-panel"><div class="panel-heading"><div><h2>1. Choose model &amp; import photo</h2><p>Pick one model below or click Compare all 5 models for your presentation demo.</p></div><span class="demo-tag">${scannerState.catalog === "mediseg_32" ? "LITE-RT" : "PYTORCH"}</span></div>
    <div class="model-picker-grid" role="group" aria-label="Choose catalog model">${modelCards}</div>
    <div class="scan-controls" style="grid-template-columns:1fr">
      <label class="select-stack"><span>Detection mode</span><select id="scan-mode"><option value="auto" ${scannerState.scanMode === "auto" ? "selected" : ""}>Auto (Detect + Single-Pill Fallback)</option><option value="multi_pill" ${scannerState.scanMode === "multi_pill" ? "selected" : ""}>Multi-Pill Detector (EfficientDet-Lite0)</option><option value="single_pill" ${scannerState.scanMode === "single_pill" ? "selected" : ""}>Single-Pill Close-Up (Direct)</option></select></label>
    </div>
    <div class="drop-zone ${hasImage ? "has-image" : ""}" id="drop-zone" tabindex="0" role="button" aria-label="Choose an image or drop one here" aria-describedby="upload-help">${uploadContent}<input id="image-input" type="file" accept="image/png,image/jpeg,image/webp" capture="environment" hidden></div>
    ${samplesMarkup}
    ${qualityBannerMarkup()}
    <div class="scan-action-row">
      <button class="btn btn-primary" data-start-scan ${hasImage ? "" : "disabled"}><i data-lucide="scan-line"></i> Run ${escapeHtml(MODEL_CARDS[scannerState.catalog]?.title || scannerState.catalog)}</button>
      <button class="btn btn-secondary" data-compare-all ${hasImage ? "" : "disabled"}><i data-lucide="layers"></i> Compare all 5 models</button>
    </div>
  </section>
  <aside class="panel workflow-panel"><div class="panel-heading"><div><h2>Best-of-Both Pipeline</h2><p>Combines MEDISEG detection &amp; ePillID scale.</p></div></div><ol class="workflow-list"><li><span>01</span><div><strong>Quality &amp; EXIF check</strong><small>Accepts &ge;128px sharp crops &amp; tabletop photos</small></div></li><li><span>02</span><div><strong>EfficientDet-Lite0</strong><small>Locates loose pills + removes duplicate overlapping boxes</small></div></li><li><span>03</span><div><strong>Dual-Catalog Classifier</strong><small>MEDISEG 32 (.tflite) or ePillID 40–648 (.pt) + reference photo</small></div></li><li><span>04</span><div><strong>User confirms</strong><small>Only confirmed entries enter audit</small></div></li></ol><div class="mini-note"><i data-lucide="lock-keyhole"></i>Zero external API calls. Reference photos load from local disk.</div></aside></div>`;
}

export function resultsMarkup(ingredientLookup = {}) {
  const detections = scannerState.detections;
  if (!detections.length) {
    return `<section class="empty-state"><i data-lucide="scan-search"></i><h1>No scan results yet</h1><p>Upload or select a pill photo and run the local scanner first.</p><button class="btn btn-primary" data-navigate="scanner">Open pill scanner</button></section>`;
  }
  const reviewed = detections.filter((item) => item.status !== "pending").length;
  const timing = scannerState.timingMs
    ? `Detector ${scannerState.timingMs.detector} ms · Classifier ${scannerState.timingMs.classifier_all_crops} ms · Total ${scannerState.timingMs.total} ms`
    : "Local execution";
  const sourceBadge =
    scannerState.cropSource === "detector"
      ? "EFFICIENTDET-LITE0"
      : scannerState.cropSource === "full_image_fallback"
      ? "FULL-IMAGE FALLBACK"
      : "SINGLE-PILL DIRECT";

  const allLowConf = detections.every((d) => d.classification_status === "LOW_CONFIDENCE_UNKNOWN");
  const switchTip =
    allLowConf && scannerState.catalog === "mediseg_32" && scannerState.availableCatalogs.includes("epillid_648")
      ? ` <button class="btn btn-secondary btn-sm" data-rescan-catalog="epillid_648" style="margin-left:8px"><i data-lucide="layers"></i> Re-scan with ePillID 648</button>`
      : "";

  return `<section class="page-heading"><div><p class="eyebrow">Human-in-the-loop review · ${escapeHtml(CATALOG_LABELS[scannerState.catalog] || scannerState.catalog)}</p><h1>Detection results <span class="demo-tag">${sourceBadge}</span></h1><p aria-live="polite">${reviewed} of ${detections.length} pill region${detections.length === 1 ? "" : "s"} reviewed. Compare against reference images before confirming.</p></div><div class="header-actions">${scannerState.selectedFile ? `<button class="btn btn-secondary" data-compare-all><i data-lucide="layers"></i> Compare all 5 models</button>` : ""}<button class="btn btn-secondary" data-navigate="scanner"><i data-lucide="arrow-left"></i> New scan</button></div></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Verify every prediction.</strong> Regions marked <em>Low confidence</em> fall below the calibrated unknown threshold (${Math.round(scannerState.unknownThreshold * 100)}%). Mark unrecognized pills as Unknown.${switchTip}</div></section>
  <section class="panel result-preview"><div class="preview-image-wrap">${scannerState.imageUrl ? `<div class="preview-frame"><img src="${escapeAttribute(scannerState.imageUrl)}" alt="Uploaded image with detected pill regions">${detections.map((item, index) => `<span class="bounding-box ${item.classification_status === "LOW_CONFIDENCE_UNKNOWN" ? "low-conf" : ""}" style="left:${item.box_pct[0]}%;top:${item.box_pct[1]}%;width:${item.box_pct[2]}%;height:${item.box_pct[3]}%"><b>${index + 1}</b></span>`).join("")}</div>` : ""}</div><div class="scan-summary"><span class="demo-tag">${sourceBadge}</span><h2>${detections.length} pill${detections.length === 1 ? "" : "s"} analyzed</h2><p>${escapeHtml(timing)}</p><div class="review-progress"><span>Review progress</span><strong>${reviewed}/${detections.length}</strong><div><i style="width:${reviewed / detections.length * 100}%"></i></div></div></div></section>
  <div class="result-list">${detections.map((item, index) => detectionCard(item, index, ingredientLookup)).join("")}</div>`;
}

function formatIngredients(ingIds, ingredientLookup) {
  if (!Array.isArray(ingIds) || !ingIds.length) return "NDC code only (no ingredient mapping)";
  return ingIds.map((id) => ingredientLookup[id]?.canonical_name || id.replace(/^ing_/, "")).join(" + ");
}

function detectionCard(item, index, ingredientLookup) {
  const selected = item.candidates.find((c) => c.catalog_id === item.selectedCandidateId);
  const lowConf = item.classification_status === "LOW_CONFIDENCE_UNKNOWN";
  const customMatch = item.classification_status === "CUSTOM_ENROLLED_MATCH";
  const status =
    item.status === "confirmed"
      ? `<span class="status-pill safe" role="status"><i data-lucide="check"></i> Confirmed</span>`
      : item.status === "rejected"
      ? `<span class="status-pill muted" role="status">Rejected</span>`
      : item.status === "unknown"
      ? `<span class="status-pill warning" role="status">Marked unknown</span>`
      : customMatch
      ? `<span class="status-pill safe" role="status"><i data-lucide="badge-check"></i> Enrolled unseen pill match</span>`
      : lowConf
      ? `<span class="status-pill warning" role="status"><i data-lucide="help-circle"></i> Unseen / Low confidence (&lt;${Math.round(scannerState.unknownThreshold * 100)}%)</span>`
      : `<span class="status-pill pending" role="status">Needs review</span>`;

  const candidates = item.candidates
    .map((candidate, candidateIndex) => {
      const pct = Math.round((candidate.score || 0) * 1000) / 10;
      const ingText = candidate.ingredient_ids?.length
        ? formatIngredients(candidate.ingredient_ids, ingredientLookup)
        : candidate.active_ingredients?.length
        ? candidate.active_ingredients.join(" + ")
        : "Ingredient lookup unavailable";
      const subLabel = candidate.is_custom
        ? `User-enrolled${candidate.imprint ? ` · Imprint ${candidate.imprint}` : ""} · ${ingText}${candidate.strength ? ` · ${candidate.strength}` : ""}`
        : candidate.ndc
        ? `NDC ${candidate.ndc} · ${ingText}${candidate.strength ? ` · ${candidate.strength}` : ""} · ID: ${candidate.catalog_id}`
        : `${candidate.catalog_id} · ${ingText}${candidate.strength ? ` · ${candidate.strength}` : ""}`;
      const refThumb = candidate.ref_url
        ? `<img class="ref-thumb" src="${escapeAttribute(candidate.ref_url)}" alt="Reference pill" loading="lazy" onerror="this.style.display='none'">`
        : "";
      return `<button class="candidate ${candidate.catalog_id === item.selectedCandidateId ? "selected" : ""}" data-select-candidate="${escapeAttribute(item.crop_id)}|${escapeAttribute(candidate.catalog_id)}" aria-pressed="${candidate.catalog_id === item.selectedCandidateId}" ${item.status !== "pending" ? "disabled" : ""}><span class="rank">${candidateIndex + 1}</span>${refThumb}<span class="candidate-main"><strong>${escapeHtml(candidate.display_name)}</strong><small>${escapeHtml(subLabel)}</small></span><span class="confidence">${pct}%<small>score</small></span></button>`;
    })
    .join("");

  const cropPreview = item.crop_data_url
    ? `<div class="compare-pair"><div><span class="micro-lbl">Your photo</span><img class="crop-thumb" src="${escapeAttribute(item.crop_data_url)}" alt="Cropped pill ${index + 1}"></div>${selected?.ref_url ? `<div><span class="micro-lbl">${selected.is_custom ? "Enrolled reference" : "Catalog reference"}</span><img class="crop-thumb" src="${escapeAttribute(selected.ref_url)}" alt="Reference pill" onerror="this.parentElement.style.display='none'"></div>` : ""}</div>`
    : "";

  const appearanceText = item.appearance?.color ? `${item.appearance.color} · ${item.appearance.shape} (${item.appearance.aspect_ratio}:1)` : "";
  const selectedDetail = selected
    ? `${cropPreview}<span class="eyebrow">${selected.is_custom ? "Enrolled unseen pill match" : "Selected candidate"}</span><h3>${escapeHtml(selected.display_name)}</h3><dl><div><dt>Catalog ID</dt><dd>${escapeHtml(selected.catalog_id)}</dd></div>${appearanceText ? `<div><dt>Visual traits</dt><dd>${escapeHtml(appearanceText)}</dd></div>` : ""}${selected.ndc ? `<div><dt>NDC Code</dt><dd>${escapeHtml(selected.ndc)}</dd></div>` : ""}<div><dt>Ingredients</dt><dd>${escapeHtml(selected.ingredient_ids?.length ? formatIngredients(selected.ingredient_ids, ingredientLookup) : selected.active_ingredients?.length ? selected.active_ingredients.join(" + ") : "NDC code only")}</dd></div><div><dt>${selected.ndc ? "Strength / Labeler" : "Strength"}</dt><dd>${escapeHtml(selected.ndc ? `${selected.strength || "Standard"} · Labeler ${selected.labeler}` : selected.strength || "See label")}</dd></div><div><dt>Confidence</dt><dd>${Math.round((selected.score || 0) * 1000) / 10}%</dd></div></dl>`
    : `${cropPreview}<i data-lucide="mouse-pointer-click"></i><h3>Choose or register unseen pill</h3><p>${lowConf ? "Not matched inside the pre-trained closed set. Register this unseen pill so local AI remembers it next time." : "Compare the pill crop and reference photo before confirming."}</p>`;

  const actions =
    item.status === "pending"
      ? `<footer class="detection-actions"><button class="btn btn-primary" data-confirm-pill="${escapeAttribute(item.crop_id)}" ${selected ? "" : "disabled"}><i data-lucide="check"></i> Confirm selected</button><button class="btn btn-secondary" data-open-enroll="${escapeAttribute(item.crop_id)}"><i data-lucide="plus"></i> Register &amp; teach unseen pill</button><button class="btn btn-ghost" data-reject-pill="${escapeAttribute(item.crop_id)}">Reject</button><button class="btn btn-ghost" data-unknown-pill="${escapeAttribute(item.crop_id)}"><i data-lucide="help-circle"></i> Mark unknown</button></footer>`
      : "";

  const subtitleBase =
    item.crop_source === "detector"
      ? `Detector confidence: ${Math.round((item.detection_score || 0) * 100)}%`
      : item.crop_source === "full_image_fallback"
      ? "Direct full-image classification (detector found 0 boxes)"
      : "Direct single-pill classification";
  const subtitle = appearanceText ? `${subtitleBase} · Visual traits: ${appearanceText}` : subtitleBase;

  return `<article class="panel detection-card"><header><div class="pill-number">${index + 1}</div><div><h2>Pill ${index + 1} (${escapeHtml(item.crop_id)})</h2><p>${escapeHtml(subtitle)}</p></div>${status}</header><div class="detection-body"><div><h3>Top-5 ranked matches</h3><div class="candidate-list">${candidates}</div></div><aside class="candidate-detail">${selectedDetail}</aside></div>${actions}</article>`;
}

export function clearScanState() {
  scannerState.imageUrl = "";
  scannerState.imageName = "";
  scannerState.selectedFile = null;
  scannerState.comparisonScan = null;
  scannerState.qualityReport = null;
  scannerState.timingMs = null;
  scannerState.detections = [];
  scannerState.activeScanId = null;
}

export async function runComparisonScan() {
  if (!scannerState.selectedFile) throw new Error("Select a pill photo first.");
  const res = await compareModelsScan(scannerState.selectedFile, scannerState.scanMode);
  scannerState.qualityReport = res.quality || null;
  if (res.status === "LOW_QUALITY") {
    scannerState.comparisonScan = null;
    return { ok: false, status: "LOW_QUALITY", message: res.quality?.message || "Image quality too low." };
  }
  scannerState.comparisonScan = res;
  return { ok: true, status: "OK", count: res.results?.length || 0 };
}

export function applyCompareModelResult(catalog) {
  const entry = scannerState.comparisonScan?.results?.find((r) => r.catalog === catalog);
  if (!entry) throw new Error(`Comparison result for ${catalog} not found.`);
  scannerState.catalog = entry.catalog;
  scannerState.timingMs = entry.timing_ms || null;
  scannerState.cropSource = entry.crop_source || "detector";
  scannerState.unknownThreshold = entry.unknown_threshold ?? 0.5;
  scannerState.detections = (entry.detections || []).map((d) => ({
    ...d,
    status: "pending",
    selectedCandidateId: d.candidates?.length ? d.candidates[0].catalog_id : null
  }));
  const scanRecord = {
    id: `scan-${crypto.randomUUID()}`,
    date: new Date().toISOString(),
    catalog: entry.catalog,
    detected: scannerState.detections.length,
    reviewed: 0,
    confirmed: 0,
    status: "Needs review"
  };
  const saveResult = addHistory(scanRecord);
  if (saveResult.ok) scannerState.activeScanId = scanRecord.id;
}

export function compareScreenMarkup(benchmarks = {}, ingredientLookup = {}) {
  const benchData = Object.keys(benchmarks).length ? benchmarks : scannerState.comparisonBenchmarks;
  const order = ["mediseg_32", "epillid_40", "epillid_100", "epillid_250", "epillid_648"];
  const keys = order.filter((k) => benchData[k]);
  const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

  const tableRows = keys
    .map((k) => {
      const m = benchData[k];
      const ood = m.ood_epillid_rejection_at_thr ?? m.ood_mediseg_rejection_at_thr;
      const t1 = m.test_top1 ?? 0;
      const t5 = m.test_top5 ?? 0;
      const detLabel = m.detector_map50 ? `EfficientDet-Lite0 (mAP50 ${pct(m.detector_map50)})` : "MEDISEG Det / Full-Img";
      return `<tr>
        <td><strong>${escapeHtml(MODEL_CARDS[k]?.title || k)}</strong><small class="subtle">${escapeHtml(k === "mediseg_32" ? "MEDISEG 32pills (.tflite)" : "ePillID NIH (.pt)")}</small></td>
        <td><strong>${m.num_classes}</strong></td>
        <td><div class="metric-bar"><div class="track"><i style="width:${Math.round(t1 * 100)}%"></i></div><span>${pct(t1)}</span></div></td>
        <td><div class="metric-bar"><div class="track"><i style="width:${Math.round(t5 * 100)}%;background:#159467"></i></div><span>${pct(t5)}</span></div></td>
        <td>${pct(m.calibrated_threshold)}</td>
        <td>${pct(ood)}</td>
        <td>${escapeHtml(detLabel)}</td>
        <td><button class="btn btn-ghost btn-sm" data-use-model="${escapeAttribute(k)}">Try in Scanner <i data-lucide="arrow-right"></i></button></td>
      </tr>`;
    })
    .join("");

  const comp = scannerState.comparisonScan;
  let liveSection = "";
  if (comp?.results?.length) {
    const cards = comp.results
      .map((entry) => {
        const dets = entry.detections || [];
        const detRows = dets.length
          ? dets
              .map((det) => {
                const top1 = det.candidates?.[0];
                if (!top1) return "";
                const scorePct = Math.round((top1.score || 0) * 1000) / 10;
                const okConf = det.classification_status === "CANDIDATES_AVAILABLE";
                const sub = top1.ndc
                  ? `${top1.catalog_id} · Labeler ${top1.labeler}`
                  : formatIngredients(top1.ingredient_ids, ingredientLookup);
                return `<div class="compare-det-row">
                  ${top1.ref_url ? `<img src="${escapeAttribute(top1.ref_url)}" alt="Reference" onerror="this.style.display='none'">` : ""}
                  <div class="compare-det-info">
                    <strong>${escapeHtml(det.crop_id)}: ${escapeHtml(top1.display_name)}</strong>
                    <small>${escapeHtml(sub)}</small>
                  </div>
                  <span class="status-pill ${okConf ? "safe" : "warning"}">${scorePct}%</span>
                </div>`;
              })
              .join("")
          : `<div class="empty-inline">0 pills detected in ${escapeHtml(entry.crop_source)} mode.</div>`;

        return `<article class="panel compare-model-card">
          <div class="compare-model-head">
            <div>
              <strong>${escapeHtml(MODEL_CARDS[entry.catalog]?.title || entry.catalog)}</strong>
              <small class="subtle">${entry.num_classes} classes · ${escapeHtml(entry.runtime)} · ${entry.timing_ms?.total ?? 0} ms</small>
            </div>
            <span class="model-class-pill">${dets.length} det${dets.length === 1 ? "" : "s"}</span>
          </div>
          <div class="compare-det-list">${detRows}</div>
          <button class="btn btn-secondary btn-sm" data-open-compare-model="${escapeAttribute(entry.catalog)}">Inspect Top-5 &amp; Confirm <i data-lucide="arrow-right"></i></button>
        </article>`;
      })
      .join("");

    liveSection = `<section class="panel" style="padding:20px">
      <div class="panel-heading">
        <div>
          <p class="eyebrow">Live comparison on current photo (${comp.image_size?.width ?? "?"}x${comp.image_size?.height ?? "?"}px · total ${comp.timing_ms?.total ?? 0} ms)</p>
          <h2>Real output across all ${comp.results.length} trained models</h2>
        </div>
        <div class="header-actions">
          <button class="btn btn-primary btn-sm" data-navigate="scanner"><i data-lucide="scan-line"></i> Test another photo</button>
        </div>
      </div>
      <div class="compare-live-grid">${cards}</div>
    </section>`;
  } else {
    liveSection = `<section class="panel settings-card">
      <div class="settings-icon"><i data-lucide="layers"></i></div>
      <div>
        <h2>Live multi-model comparison</h2>
        <p>${scannerState.selectedFile ? "Your photo is ready! Click Compare all 5 models to run MEDISEG 32 and ePillID 40 / 100 / 250 / 648 side-by-side right now." : "Load any pill photo in Pill Scanner and click 'Compare all 5 models' to see real predictions from 32, 40, 100, 250, and 648 classes side by side."}</p>
      </div>
      ${scannerState.selectedFile ? `<button class="btn btn-primary" data-compare-all><i data-lucide="layers"></i> Compare all 5 models</button>` : `<button class="btn btn-primary" data-navigate="scanner"><i data-lucide="scan-line"></i> Open Pill Scanner</button>`}
    </section>`;
  }

  return `<section class="page-heading"><div><p class="eyebrow">Dataset &amp; class-count scaling study</p><h1>Model Comparison (32 → 648 classes)</h1><p>Compare held-out accuracy, OOD rejection, and live predictions across MEDISEG and ePillID datasets.</p></div></section>
  ${liveSection}
  <section class="panel" style="padding:21px;margin-top:16px">
    <div class="panel-heading"><div><h2>Held-Out Test Benchmark Summary</h2><p>MEDISEG 32 (.tflite multi-pill) vs ePillID 40 / 100 / 250 / 648 (.pt scaling checkpoints).</p></div></div>
    <div class="table-wrap"><table class="model-table"><thead><tr><th>Model</th><th>Classes</th><th>Test Top-1</th><th>Test Top-5</th><th>Calibrated Thr</th><th>OOD Reject</th><th>Detector</th><th>Action</th></tr></thead><tbody>${tableRows}</tbody></table></div>
  </section>`;
}

export function loadImage(file) {
  if (!file || file.size === 0) throw new Error("Choose a non-empty PNG, JPG, or WEBP image.");
  if (!ALLOWED_IMAGE_TYPES.has(file.type)) throw new Error("Choose a PNG, JPG, or WEBP image.");
  if (file.size > MAX_IMAGE_SIZE_BYTES) throw new Error("Choose an image smaller than 10 MB.");
  const loadVersion = ++imageLoadVersion;
  if (activeReader?.readyState === FileReader.LOADING) activeReader.abort();
  clearScanState();
  scannerState.selectedFile = file;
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
    window.dispatchEvent(new CustomEvent("scanner-image-error", { detail: "The selected image could not be read." }));
  };
  reader.onabort = () => {
    if (activeReader === reader) activeReader = null;
  };
  reader.readAsDataURL(file);
}

export async function loadDemoSample(sampleId) {
  const sample = scannerState.samples.find((s) => s.id === sampleId);
  if (!sample) throw new Error("Sample not found.");
  if (sample.catalog && scannerState.availableCatalogs.includes(sample.catalog)) {
    scannerState.catalog = sample.catalog;
  }
  const file = await fetchDemoSampleFile(sample);
  loadImage(file);
}

export function removeImage() {
  imageLoadVersion += 1;
  if (activeReader?.readyState === FileReader.LOADING) activeReader.abort();
  activeReader = null;
  clearScanState();
}

export async function runRealScan() {
  if (!scannerState.selectedFile) throw new Error("Select a pill photo first.");
  const res = await scanPillImage(scannerState.selectedFile, scannerState.catalog, scannerState.scanMode);
  scannerState.qualityReport = res.quality || null;
  scannerState.timingMs = res.timing_ms || null;
  scannerState.cropSource = res.crop_source || "detector";
  scannerState.unknownThreshold = res.unknown_threshold ?? 0.5;

  if (res.status === "LOW_QUALITY") {
    scannerState.detections = [];
    return { ok: false, status: "LOW_QUALITY", message: res.quality?.message || "Image quality too low." };
  }
  if (!res.detections?.length) {
    scannerState.detections = [];
    return { ok: false, status: "UNKNOWN", message: "No pills were detected. Try 'Single-Pill Close-Up' mode." };
  }

  scannerState.detections = res.detections.map((d) => ({
    ...d,
    status: "pending",
    selectedCandidateId: d.candidates?.length ? d.candidates[0].catalog_id : null
  }));

  const scanRecord = {
    id: `scan-${crypto.randomUUID()}`,
    date: new Date().toISOString(),
    catalog: scannerState.catalog,
    detected: scannerState.detections.length,
    reviewed: 0,
    confirmed: 0,
    status: "Needs review"
  };
  const saveResult = addHistory(scanRecord);
  if (!saveResult.ok) throw new Error(saveResult.message);
  scannerState.activeScanId = scanRecord.id;
  return { ok: true, status: "OK", count: scannerState.detections.length };
}

function updateHistory() {
  const history = getHistory();
  const scan = history.find((item) => item.id === scannerState.activeScanId);
  if (!scan) return;
  scan.confirmed = scannerState.detections.filter((item) => item.status === "confirmed").length;
  scan.reviewed = scannerState.detections.filter((item) => item.status !== "pending").length;
  scan.status =
    scan.reviewed === scan.detected
      ? "Completed"
      : scan.reviewed > 0
      ? "Partially reviewed"
      : "Needs review";
  const saveResult = saveHistory(history);
  if (!saveResult.ok) throw new Error(saveResult.message);
}

export function selectCandidate(cropId, catalogId) {
  const pill = scannerState.detections.find((item) => item.crop_id === cropId);
  if (pill?.status === "pending") pill.selectedCandidateId = catalogId;
}

export function resolvePill(cropId, status, ingredientLookup = {}) {
  const pill = scannerState.detections.find((item) => item.crop_id === cropId);
  if (!pill || pill.status !== "pending") return null;
  if (status === "confirmed") {
    const candidate = pill.candidates.find((c) => c.catalog_id === pill.selectedCandidateId);
    if (!candidate) throw new Error("Select a candidate before confirmation.");
    const ingNames = candidate.ingredient_ids?.length
      ? formatIngredients(candidate.ingredient_ids, ingredientLookup)
      : candidate.active_ingredients?.length
      ? candidate.active_ingredients.join(" + ")
      : candidate.ndc
      ? `NDC ${candidate.ndc} (unmapped)`
      : "Unknown ingredient";
    upsertMedicine({
      id: `med-${crypto.randomUUID()}`,
      catalog_id: candidate.catalog_id,
      name: candidate.display_name,
      ingredient: ingNames,
      ingredient_ids: candidate.ingredient_ids || [],
      ndc: candidate.ndc || "",
      labeler: candidate.labeler ?? null,
      product: candidate.product ?? null,
      strength: candidate.strength || "Standard",
      form: candidate.form || "Tablet",
      addedAt: new Date().toISOString().slice(0, 10),
      source: `User-confirmed (${scannerState.catalog})`,
      confirmed_by_user: true
    });
  }
  pill.status = status;
  updateHistory();
  return pill;
}

export function enrollDetectionAsSaved(cropId, { customId = null, displayName, ingredientIds, strength, form = "Tablet" }, ingredientLookup = {}) {
  const pill = scannerState.detections.find((item) => item.crop_id === cropId);
  const ingNames = ingredientIds
    .map((id) => ingredientLookup[id]?.canonical_name || id.replace(/^ing_/, "").replace(/_/g, " "))
    .join(" + ");
  upsertMedicine({
    id: `med-${crypto.randomUUID()}`,
    catalog_id: customId,
    name: displayName,
    ingredient: ingNames,
    ingredient_ids: ingredientIds,
    strength: strength || "Standard",
    form: form || "Tablet",
    addedAt: new Date().toISOString().slice(0, 10),
    source: customId ? "User-enrolled unseen pill" : "Manual unseen entry",
    confirmed_by_user: true
  });
  if (pill && pill.status === "pending") {
    pill.status = "confirmed";
    updateHistory();
  }
}
