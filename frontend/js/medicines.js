import { deleteMedicine, getMedicines, upsertMedicine } from "./storage.js";
import { escapeAttribute, escapeHtml } from "./utils.js";

export function formatDate(value) {
  const date = new Date(`${value}T12:00:00`);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric" }).format(date);
}

export function medicineFormMarkup(medicine = {}, ingredients = []) {
  const selectedIds = new Set(medicine.ingredient_ids || []);
  const knownIds = new Set(ingredients.map((i) => i.ingredient_id));
  const extraCustom = (medicine.ingredient_ids || [])
    .filter((id) => !knownIds.has(id))
    .map((id) => id.replace(/^ing_/, "").replace(/_/g, " "));
  const ingOptions = ingredients.length
    ? `<div class="form-full"><span class="field-label">DailyMed active ingredients (check matching ones)</span><div class="ingredient-grid">${ingredients
        .map(
          (ing) => `<label class="ing-chip"><input type="checkbox" name="ingredient_ids" value="${escapeAttribute(ing.ingredient_id)}" ${selectedIds.has(ing.ingredient_id) ? "checked" : ""}><span>${escapeHtml(ing.canonical_name)}</span></label>`
        )
        .join("")}</div></div>
      <label class="form-full">Or enter any custom ingredient(s) (comma-separated)<input name="custom_ingredients" value="${escapeAttribute(extraCustom.join(", "))}" placeholder="e.g. paracetamol, tadalafil, metformin"></label>`
    : `<label>Active ingredient<input name="ingredient" required value="${escapeAttribute(medicine.ingredient ?? "")}" placeholder="e.g. metformin"></label>`;

  return `<form id="medicine-form" class="form-grid" novalidate>
    <input type="hidden" name="id" value="${escapeAttribute(medicine.id ?? "")}">
    <input type="hidden" name="catalog_id" value="${escapeAttribute(medicine.catalog_id ?? "")}">
    <label>Medicine name<input name="name" required value="${escapeAttribute(medicine.name ?? "")}" placeholder="e.g. WARFARIN TAB 1MG"></label>
    <label>Strength<input name="strength" required value="${escapeAttribute(medicine.strength ?? "")}" placeholder="e.g. 1MG"></label>
    <label>Form<input name="form" required value="${escapeAttribute(medicine.form ?? "Tablet")}" placeholder="e.g. Tablet"></label>
    ${ingOptions}
    <p class="form-note">Only user-confirmed and manual entries enter the interaction audit. Verify against original packaging.</p>
    <div class="modal-actions"><button type="button" class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-primary" type="submit"><i data-lucide="save"></i> Save medicine</button></div>
  </form>`;
}

export function cabinetMarkup({ query = "", filter = "all" } = {}) {
  const normalizedQuery = String(query).toLowerCase();
  const medicines = getMedicines().filter((medicine) => {
    const searchable = [medicine.name, medicine.ingredient, medicine.catalog_id, medicine.strength, medicine.source]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return (!normalizedQuery || searchable.includes(normalizedQuery)) && (filter === "all" || String(medicine.form).toLowerCase() === filter);
  });

  const rows = medicines.length
    ? medicines
        .map(
          (medicine) => `<tr>
    <td><strong>${escapeHtml(medicine.name)}</strong><span class="subtle">${escapeHtml(medicine.source ?? "Confirmed entry")}${medicine.catalog_id ? ` · ${escapeHtml(medicine.catalog_id)}` : ""}</span></td>
    <td>${escapeHtml(medicine.ingredient)}</td><td>${escapeHtml(medicine.strength)}</td><td>${escapeHtml(medicine.form)}</td><td>${escapeHtml(formatDate(medicine.addedAt))}</td>
    <td><div class="table-actions"><button class="icon-btn" data-edit-medicine="${escapeAttribute(medicine.id)}" aria-label="Edit ${escapeAttribute(medicine.name)}"><i data-lucide="pencil"></i></button><button class="icon-btn danger" data-delete-medicine="${escapeAttribute(medicine.id)}" aria-label="Delete ${escapeAttribute(medicine.name)}"><i data-lucide="trash-2"></i></button></div></td>
  </tr>`
        )
        .join("")
    : `<tr><td colspan="6"><div class="empty-inline"><i data-lucide="search-x"></i>No confirmed medicines yet. Scan pills or add an entry manually.</div></td></tr>`;

  return `<section class="page-heading"><div><p class="eyebrow">Confirmed local medicine list</p><h1>Medicine cabinet</h1><p>Only user-confirmed scan predictions and manual entries are stored here.</p></div><button class="btn btn-primary" data-add-medicine><i data-lucide="plus"></i> Add medicine</button></section>
  <section class="info-banner compact"><i data-lucide="shield-check"></i><div><strong>Confirmation gate enforced.</strong> Model suggestions never enter this cabinet or the interaction audit until you confirm them.</div></section>
  <section class="panel"><div class="toolbar"><label class="search-field"><i data-lucide="search"></i><input id="medicine-search" value="${escapeAttribute(query)}" placeholder="Search name, catalog ID, or ingredient" aria-label="Search medicines"></label><label class="select-field">Filter form<select id="medicine-filter"><option value="all">All forms</option><option value="tablet" ${filter === "tablet" ? "selected" : ""}>Tablet</option><option value="caplet" ${filter === "caplet" ? "selected" : ""}>Caplet</option><option value="capsule" ${filter === "capsule" ? "selected" : ""}>Capsule</option></select></label><span class="count-label" role="status">${medicines.length} confirmed entries</span></div>
    <div class="table-wrap"><table><thead><tr><th>Medicine</th><th>Active Ingredient(s)</th><th>Strength</th><th>Form</th><th>Added</th><th><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table></div>
  </section>`;
}

export function saveMedicineFromForm(form, ingredientLookup = {}) {
  const formData = new FormData(form);
  const data = Object.fromEntries(formData);
  const checkedIngIds = formData.getAll("ingredient_ids").map((v) => String(v).trim()).filter(Boolean);
  const customRaw = String(data.custom_ingredients ?? data.ingredient ?? "").trim();
  const customSlugs = customRaw
    ? customRaw
        .split(",")
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean)
        .map((s) => `ing_${s.replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "")}`)
        .filter((s) => s !== "ing_")
    : [];

  const ingredientIds = [...new Set([...checkedIngIds, ...customSlugs])];
  const ingredientNames = ingredientIds
    .map((id) => ingredientLookup[id]?.canonical_name || id.replace(/^ing_/, "").replace(/_/g, " "))
    .join(" + ");

  const medicine = {
    id: data.id || `med-${crypto.randomUUID()}`,
    catalog_id: data.catalog_id || null,
    name: String(data.name ?? "").trim(),
    ingredient: ingredientNames,
    ingredient_ids: ingredientIds,
    strength: String(data.strength ?? "").trim(),
    form: String(data.form ?? "").trim(),
    addedAt: new Date().toISOString().slice(0, 10),
    source: data.id ? "Edited user entry" : "Manual user entry",
    confirmed_by_user: true
  };
  if (!medicine.name || !medicine.ingredient_ids.length || !medicine.strength || !medicine.form) {
    throw new Error("Complete medicine name, strength, form, and at least one active ingredient.");
  }
  return upsertMedicine(medicine);
}

export const findMedicine = (id) => getMedicines().find((medicine) => medicine.id === id);
export { deleteMedicine };

export function enrollUnseenModalMarkup(detection, ingredients = []) {
  const app = detection.appearance || {};
  const traits = app.color ? `${app.color} · ${app.shape} (${app.aspect_ratio ?? 1}:1)` : "Cropped pill";
  const ingChips = ingredients
    .map(
      (ing) => `<label class="ing-chip"><input type="checkbox" name="ingredient_ids" value="${escapeAttribute(ing.ingredient_id)}"><span>${escapeHtml(ing.canonical_name)}</span></label>`
    )
    .join("");
  return `<form id="enroll-unseen-form" class="form-grid" novalidate>
    <input type="hidden" name="crop_id" value="${escapeAttribute(detection.crop_id)}">
    <input type="hidden" name="crop_data_url" value="${escapeAttribute(detection.crop_data_url || "")}">
    <div class="form-full enroll-preview-row">
      ${detection.crop_data_url ? `<img class="crop-thumb" src="${escapeAttribute(detection.crop_data_url)}" alt="Unseen pill crop">` : ""}
      <div>
        <strong>Detected visual appearance</strong>
        <p class="subtle">${escapeHtml(traits)}</p>
      </div>
    </div>
    <label>Medicine name<input name="display_name" required placeholder="e.g. Dolo 650 / Cialis 20mg"></label>
    <label>Imprint / marking<input name="imprint" placeholder="e.g. TL 20 or DOLO 650"></label>
    <label>Strength<input name="strength" required placeholder="e.g. 650 MG" value="Standard"></label>
    <label>Form<input name="form" required value="Tablet" placeholder="Tablet / Capsule"></label>
    <div class="form-full"><span class="field-label">DailyMed active ingredients (optional if unlisted below)</span><div class="ingredient-grid">${ingChips}</div></div>
    <label class="form-full">Or type unseen ingredient(s) (comma-separated)<input name="custom_ingredients" placeholder="e.g. paracetamol, tadalafil, ibuprofen"></label>
    <label class="form-full ing-chip"><input type="checkbox" name="teach_ai" value="1" checked><span><strong>Teach local AI this unseen pill</strong> — stores neural embedding offline so future scans recognize it automatically</span></label>
    <div class="modal-actions"><button type="button" class="btn btn-ghost" data-close-modal>Cancel</button><button class="btn btn-primary" type="submit"><i data-lucide="save"></i> Enroll &amp; Save Medicine</button></div>
  </form>`;
}
