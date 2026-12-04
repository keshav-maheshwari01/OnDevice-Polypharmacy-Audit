async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

export const fetchHealth = () => requestJson("/api/health");
export const fetchModels = () => requestJson("/api/models");
export const fetchCatalog = () => requestJson("/api/catalog");
export const fetchDemoSamples = () => requestJson("/api/demo-samples");

export async function fetchDemoSampleFile(sample) {
  const response = await fetch(`/api/demo-samples/${encodeURIComponent(sample.id)}`);
  if (!response.ok) throw new Error("Could not load sample test image.");
  const blob = await response.blob();
  return new File([blob], sample.file_name, { type: blob.type || "image/jpeg" });
}

export async function scanPillImage(file, catalog = "mediseg_32", scanMode = "auto") {
  const form = new FormData();
  form.append("image", file);
  form.append("catalog", catalog);
  form.append("scan_mode", scanMode);
  return requestJson("/api/scan", { method: "POST", body: form });
}

export async function compareModelsScan(file, scanMode = "auto") {
  const form = new FormData();
  form.append("image", file);
  form.append("scan_mode", scanMode);
  return requestJson("/api/compare-scan", { method: "POST", body: form });
}

export async function runLocalAuditApi(entries) {
  return requestJson("/api/audit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entries })
  });
}

export const fetchCustomPills = () => requestJson("/api/custom-pills");

export async function enrollCustomPillApi(payload) {
  return requestJson("/api/custom-pills/enroll", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
}

export async function deleteCustomPillApi(customId) {
  return requestJson(`/api/custom-pills/${encodeURIComponent(customId)}`, { method: "DELETE" });
}
