import { auditRules, mockConfig } from "./mockData.js";
import { getMedicines } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export function runAudit(selectedIds) {
  const medicines = getMedicines().filter((medicine) => selectedIds.includes(medicine.id));
  const ingredientCounts = medicines.reduce((counts, medicine) => ({ ...counts, [medicine.ingredient]: (counts[medicine.ingredient] ?? 0) + 1 }), {});
  const duplicates = Object.entries(ingredientCounts).filter(([, count]) => count > 1).map(([ingredient, count]) => ({ ingredient, count }));
  const ingredients = new Set(medicines.map((medicine) => medicine.ingredient));
  const findings = auditRules.filter((rule) => rule.ingredients.every((ingredient) => ingredients.has(ingredient)));
  return { medicines, findings, duplicates, covered: findings.length > 0 || duplicates.length > 0 };
}

export function auditMarkup(selectedIds = [], auditResult = null) {
  const medicines = getMedicines();
  const picker = medicines.length
    ? medicines.map((medicine) => `<label class="medicine-check"><input type="checkbox" value="${escapeAttribute(medicine.id)}" ${selectedIds.includes(medicine.id) ? "checked" : ""}><span><strong>${escapeHtml(medicine.name)}</strong><small>${escapeHtml(medicine.ingredient)} &middot; ${escapeHtml(medicine.strength)}</small></span><i data-lucide="check"></i></label>`).join("")
    : `<div class="empty-inline"><i data-lucide="pill"></i>Add confirmed medicines before running an audit.</div>`;
  return `<section class="page-heading"><div><p class="eyebrow">Local rule demonstration</p><h1>Interaction audit <span class="demo-tag">DEMO</span></h1><p>Select confirmed local entries and run an illustrative, limited rules check.</p></div><span class="status-pill offline"><i data-lucide="wifi-off"></i> Local only</span></section>
  <section class="disclaimer"><i data-lucide="triangle-alert"></i><div><strong>Not medical advice.</strong> This academic demo has a small, illustrative rule set and cannot determine whether medicines are safe to take together.</div></section>
  <div class="audit-layout"><section class="panel audit-picker"><div class="panel-heading"><div><h2>Choose medicines</h2><p>Only items from the confirmed local cabinet are selectable.</p></div><span class="count-label">${medicines.length} available</span></div><div class="medicine-checks">${picker}</div><button class="btn btn-primary btn-wide" data-run-audit ${selectedIds.length ? "" : "disabled"}><i data-lucide="shield-alert"></i> Run simulated local check</button></section>
  <aside class="panel coverage-card"><i data-lucide="database-zap"></i><span class="eyebrow">Coverage status</span><h2>Limited demo rules</h2><p>Rule matches are illustrative and incomplete. An absence of a warning does not mean a combination is safe.</p><dl><div><dt>Rules version</dt><dd>${escapeHtml(mockConfig.rulesVersion)}</dd></div><div><dt>Last reviewed</dt><dd>${escapeHtml(mockConfig.lastReview)}</dd></div><div><dt>Coverage</dt><dd>Selected pairs only</dd></div></dl></aside></div>
  ${auditResult ? auditResultsMarkup(auditResult) : `<section class="empty-audit"><i data-lucide="scan-search"></i><h2>Ready to check selected entries</h2><p>The result will label local coverage clearly and show a &ldquo;not covered&rdquo; state when no sample rule matches.</p></section>`}`;
}

function severityIcon(severity) { return severity === "High" ? "octagon-alert" : severity === "Moderate" ? "triangle-alert" : "info"; }

function auditResultsMarkup(result) {
  const duplicateMarkup = result.duplicates.length ? `<div class="finding-group"><h2>Possible duplicate ingredients</h2>${result.duplicates.map((duplicate) => `<article class="finding low"><div class="finding-icon"><i data-lucide="copy-plus"></i></div><div><span class="severity-label low">Low &middot; Demo flag</span><h3>${escapeHtml(duplicate.ingredient)} appears ${duplicate.count} times</h3><p>Review this repeated ingredient against original packaging. This is a duplicate-entry check, not a treatment recommendation.</p></div></article>`).join("")}</div>` : "";
  const findingsMarkup = result.findings.length ? `<div class="finding-group"><h2>Illustrative interaction flags</h2>${result.findings.map((finding) => `<article class="finding ${escapeAttribute(finding.severity.toLowerCase())}"><div class="finding-icon"><i data-lucide="${severityIcon(finding.severity)}"></i></div><div><span class="severity-label ${escapeAttribute(finding.severity.toLowerCase())}">${escapeHtml(finding.severity)} &middot; DEMO</span><h3>${escapeHtml(finding.title)}</h3><p>${escapeHtml(finding.detail)}</p><div class="finding-meta"><span><i data-lucide="book-open"></i>${escapeHtml(finding.source)}</span><span><i data-lucide="calendar"></i>Reference date: ${escapeHtml(finding.referenceDate)}</span></div></div></article>`).join("")}</div>` : "";
  const uncovered = !result.covered ? `<article class="uncovered"><i data-lucide="circle-help"></i><div><span class="severity-label muted">NOT COVERED BY AVAILABLE RULES</span><h3>No illustrative rule matched this selection</h3><p>This demo rule set has limited coverage. No result must never be interpreted as a safety confirmation.</p></div></article>` : "";
  return `<section class="audit-results"><div class="section-label"><span>Simulated audit result</span><p>${result.medicines.length} selected medicine${result.medicines.length === 1 ? "" : "s"} checked against a limited local demo set.</p></div>${duplicateMarkup}${findingsMarkup}${uncovered}<p class="audit-footnote"><i data-lucide="info"></i>Sources and reference dates are prototype metadata only. Verify any real question with a pharmacist or qualified clinician.</p></section>`;
}
