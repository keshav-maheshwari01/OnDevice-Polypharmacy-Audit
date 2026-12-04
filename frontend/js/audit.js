import { runLocalAuditApi } from "./api.js";
import { getMedicines } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export async function runAudit(selectedIds) {
  const medicines = getMedicines().filter((medicine) => selectedIds.includes(medicine.id));
  if (!medicines.length) return null;
  const payload = medicines.map((m) => ({
    entry_id: m.id,
    catalog_id: m.catalog_id || null,
    display_name: m.name,
    ingredient_ids: m.ingredient_ids || [],
    strength: m.strength || "",
    confirmed_by_user: Boolean(m.confirmed_by_user),
    source: m.source || "user_confirmed",
    ndc: m.ndc || "",
    labeler: m.labeler ?? null,
    product: m.product ?? null
  }));
  return runLocalAuditApi(payload);
}

export function auditMarkup(selectedIds = [], auditResult = null, healthInfo = {}) {
  const medicines = getMedicines();
  const picker = medicines.length
    ? medicines
        .map(
          (medicine) => `<label class="medicine-check"><input type="checkbox" value="${escapeAttribute(medicine.id)}" ${selectedIds.includes(medicine.id) ? "checked" : ""}><span><strong>${escapeHtml(medicine.name)}</strong><small>${escapeHtml(medicine.ingredient)} · ${escapeHtml(medicine.strength)}</small></span><i data-lucide="check"></i></label>`
        )
        .join("")
    : `<div class="empty-inline"><i data-lucide="pill"></i>Confirm medicines from a scan or add them manually before running an audit.</div>`;

  const rulesVersion = healthInfo.rule_set_version || "mediseg-dailymed-rules-v1.0";
  const rulesReview = healthInfo.rules_review_date || "2026-12-04";
  const rulesCount = healthInfo.rules_count ?? 12;

  return `<section class="page-heading"><div><p class="eyebrow">Local rule-based safety check</p><h1>Interaction audit <span class="demo-tag">DAILYMED</span></h1><p>Check user-confirmed medicines for duplicate ingredients, duplicate NDC/product codes, and curated DailyMed interaction rules.</p></div><span class="status-pill offline"><i data-lucide="wifi-off"></i> Local rules engine</span></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Not medical advice.</strong> This academic prototype covers selected curated pairs only. Absence of a matched rule never means a combination is safe.</div></section>
  <div class="audit-layout"><section class="panel audit-picker"><div class="panel-heading"><div><h2>Choose confirmed medicines</h2><p>Only user-confirmed entries from the cabinet are eligible for audit.</p></div><span class="count-label">${medicines.length} available</span></div><div class="medicine-checks">${picker}</div><button class="btn btn-primary btn-wide" data-run-audit ${selectedIds.length ? "" : "disabled"}><i data-lucide="shield-alert"></i> Run local interaction audit</button></section>
  <aside class="panel coverage-card"><i data-lucide="database-zap"></i><span class="eyebrow">Rule set metadata</span><h2>Curated local rules</h2><p>Evaluates normalized active ingredients (MEDISEG/Manual) and NDC product codes (ePillID). Uncovered pairs are explicitly flagged.</p><dl><div><dt>Rules version</dt><dd>${escapeHtml(rulesVersion)}</dd></div><div><dt>Last reviewed</dt><dd>${escapeHtml(rulesReview)}</dd></div><div><dt>Curated pairs</dt><dd>${rulesCount} rules</dd></div></dl></aside></div>
  ${auditResult ? auditResultsMarkup(auditResult) : `<section class="empty-audit"><i data-lucide="scan-search"></i><h2>Select medicines to audit</h2><p>Select confirmed medicines to check pairwise DailyMed interactions, duplicate ingredients, and duplicate NDCs.</p></section>`}`;
}

function severityIcon(severity) {
  return severity === "High" ? "octagon-alert" : severity === "Moderate" ? "triangle-alert" : "info";
}

function auditResultsMarkup(result) {
  const dupIngs = result.duplicate_ingredients || [];
  const dupProds = result.duplicate_products || [];
  const findingsList = result.findings || [];
  const uncoveredList = result.uncovered_pairs || [];
  const unmappedList = result.unmapped_entries || [];

  const duplicateMarkup =
    dupIngs.length || dupProds.length
      ? `<div class="finding-group"><h2>Duplicate ingredient &amp; product alerts</h2>${dupIngs
          .map(
            (dup) => `<article class="finding moderate"><div class="finding-icon"><i data-lucide="copy-plus"></i></div><div><span class="severity-label moderate">Duplicate Ingredient · ${dup.count}x</span><h3>${escapeHtml(dup.ingredient_name)} appears ${dup.count} times</h3><p>${escapeHtml(dup.message)}</p><div class="finding-meta"><span>Entries: ${escapeHtml(dup.entries.map((e) => e.display_name).join(", "))}</span></div></div></article>`
          )
          .join("")}${dupProds
          .map(
            (dp) => `<article class="finding moderate"><div class="finding-icon"><i data-lucide="copy-plus"></i></div><div><span class="severity-label moderate">${dp.type === "duplicate_pill" ? "Duplicate NDC" : "Same Product Code"}</span><h3>${escapeHtml(dp.catalog_id)}</h3><p>${escapeHtml(dp.message)}</p><div class="finding-meta"><span>Entries: ${escapeHtml(dp.entries.map((e) => e.display_name).join(", "))}</span></div></div></article>`
          )
          .join("")}</div>`
      : "";

  const findingsMarkup = findingsList.length
    ? `<div class="finding-group"><h2>Matched DailyMed interaction rules</h2>${findingsList
        .map(
          (f) => `<article class="finding ${escapeAttribute(f.severity.toLowerCase())}"><div class="finding-icon"><i data-lucide="${severityIcon(f.severity)}"></i></div><div><span class="severity-label ${escapeAttribute(f.severity.toLowerCase())}">${escapeHtml(f.severity)} · ${escapeHtml(f.rule_id)}</span><h3>${escapeHtml(f.ingredient_1_name)} + ${escapeHtml(f.ingredient_2_name)}</h3><p>${escapeHtml(f.summary)}</p><div class="finding-meta"><span><i data-lucide="book-open"></i>${escapeHtml(f.source)} (${escapeHtml(f.label_id)})</span><span><i data-lucide="calendar"></i>Reviewed: ${escapeHtml(f.review_date)}</span></div></div></article>`
        )
        .join("")}</div>`
    : "";

  const uncoveredMarkup =
    uncoveredList.length || unmappedList.length
      ? `<div class="finding-group"><h2>Coverage limitations</h2><article class="uncovered"><i data-lucide="circle-help"></i><div><span class="severity-label muted">NOT COVERED BY AVAILABLE RULES</span><h3>${uncoveredList.length} ingredient pair${uncoveredList.length === 1 ? "" : "s"}${unmappedList.length ? ` &amp; ${unmappedList.length} NDC-only entr${unmappedList.length === 1 ? "y" : "ies"}` : ""} not covered</h3><p>This is a database coverage limitation, never a safety confirmation:</p>${uncoveredList.length ? `<ul class="uncovered-list">${uncoveredList.map((u) => `<li>${escapeHtml(u.ingredient_1_name)} + ${escapeHtml(u.ingredient_2_name)}</li>`).join("")}</ul>` : ""}${unmappedList.length ? `<ul class="uncovered-list">${unmappedList.map((u) => `<li>${escapeHtml(u.display_name)}: ${escapeHtml(u.reason)}</li>`).join("")}</ul>` : ""}</div></article></div>`
      : "";

  return `<section class="audit-results"><div class="section-label"><span>Local audit result (${escapeHtml(result.status)})</span><p>${result.checked_entries.length} confirmed medicine${result.checked_entries.length === 1 ? "" : "s"} checked against ${escapeHtml(result.rule_set_version)}.</p></div>${duplicateMarkup}${findingsMarkup}${uncoveredMarkup}<p class="audit-footnote"><i data-lucide="info"></i>${escapeHtml(result.disclaimer)}</p></section>`;
}
