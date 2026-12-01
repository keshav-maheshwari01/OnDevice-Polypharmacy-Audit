import { deleteMedicine, getMedicines, upsertMedicine } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export function formatDate(value) {
  const date = new Date(`${value}T12:00:00`);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric" }).format(date);
}

export function medicineFormMarkup(medicine = {}) {
  return `<form id="medicine-form" class="form-grid" novalidate>
    <input type="hidden" name="id" value="${escapeAttribute(medicine.id ?? "")}">
    <label>Medicine name<input name="name" required value="${escapeAttribute(medicine.name ?? "")}" placeholder="e.g. Metformin"></label>
    <label>Active ingredient<input name="ingredient" required value="${escapeAttribute(medicine.ingredient ?? "")}" placeholder="e.g. metformin"></label>
    <label>Strength<input name="strength" required value="${escapeAttribute(medicine.strength ?? "")}" placeholder="e.g. 500 mg"></label>
    <label>Form<input name="form" required value="${escapeAttribute(medicine.form ?? "Tablet")}" placeholder="e.g. Tablet"></label>
    <p class="form-note">Manual entries are demo data. Verify any medicine against its original packaging.</p>
    <div class="modal-actions"><button type="button" class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-primary" type="submit"><i data-lucide="save"></i> Save medicine</button></div>
  </form>`;
}

export function cabinetMarkup({ query = "", filter = "all" } = {}) {
  const normalizedQuery = String(query).toLowerCase();
  const medicines = getMedicines().filter((medicine) => {
    return (!normalizedQuery || Object.values(medicine).join(" ").toLowerCase().includes(normalizedQuery)) && (filter === "all" || String(medicine.form).toLowerCase() === filter);
  });
  const rows = medicines.length ? medicines.map((medicine) => `<tr>
    <td><strong>${escapeHtml(medicine.name)}</strong><span class="subtle">${escapeHtml(medicine.source ?? "Confirmed demo entry")}</span></td>
    <td>${escapeHtml(medicine.ingredient)}</td><td>${escapeHtml(medicine.strength)}</td><td>${escapeHtml(medicine.form)}</td><td>${escapeHtml(formatDate(medicine.addedAt))}</td>
    <td><div class="table-actions"><button class="icon-btn" data-edit-medicine="${escapeAttribute(medicine.id)}" aria-label="Edit ${escapeAttribute(medicine.name)}"><i data-lucide="pencil"></i></button><button class="icon-btn danger" data-delete-medicine="${escapeAttribute(medicine.id)}" aria-label="Delete ${escapeAttribute(medicine.name)}"><i data-lucide="trash-2"></i></button></div></td>
  </tr>`).join("") : `<tr><td colspan="6"><div class="empty-inline"><i data-lucide="search-x"></i>No medicines match this view.</div></td></tr>`;
  return `<section class="page-heading"><div><p class="eyebrow">Local medicine list</p><h1>Medicine cabinet</h1><p>Only user-confirmed items and clearly marked manual demo entries appear here.</p></div><button class="btn btn-primary" data-add-medicine><i data-lucide="plus"></i> Add medicine</button></section>
  <section class="info-banner compact"><i data-lucide="shield-check"></i><div><strong>Confirmation required.</strong> Suggested image matches never enter this list until you confirm them.</div></section>
  <section class="panel"><div class="toolbar"><label class="search-field"><i data-lucide="search"></i><input id="medicine-search" value="${escapeAttribute(query)}" placeholder="Search name or ingredient" aria-label="Search medicines"></label><label class="select-field">Filter form<select id="medicine-filter"><option value="all">All forms</option><option value="tablet" ${filter === "tablet" ? "selected" : ""}>Tablet</option><option value="caplet" ${filter === "caplet" ? "selected" : ""}>Caplet</option><option value="capsule" ${filter === "capsule" ? "selected" : ""}>Capsule</option></select></label><span class="count-label" role="status">${medicines.length} local entries</span></div>
    <div class="table-wrap"><table><thead><tr><th>Medicine</th><th>Ingredient</th><th>Strength</th><th>Form</th><th>Added</th><th><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table></div>
  </section>`;
}

export function saveMedicineFromForm(form) {
  const data = Object.fromEntries(new FormData(form));
  const medicine = {
    id: data.id || `med-${crypto.randomUUID()}`,
    name: String(data.name ?? "").trim(),
    ingredient: String(data.ingredient ?? "").trim().toLowerCase(),
    strength: String(data.strength ?? "").trim(),
    form: String(data.form ?? "").trim(),
    addedAt: new Date().toISOString().slice(0, 10),
    source: data.id ? "Edited demo entry" : "Manual demo entry"
  };
  if (!medicine.name || !medicine.ingredient || !medicine.strength || !medicine.form) throw new Error("Complete every medicine field.");
  return upsertMedicine(medicine);
}

export const findMedicine = (id) => getMedicines().find((medicine) => medicine.id === id);
export { deleteMedicine };
