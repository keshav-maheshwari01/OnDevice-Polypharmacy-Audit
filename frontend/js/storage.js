const KEYS = { medicines: "medilens-local-medicines", history: "medilens-local-history" };
let lastStorageError = "";

function result(ok, message = "") {
  return { ok, message };
}

function setError(message) {
  lastStorageError = message;
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("storage-error", { detail: message }));
  }
  return result(false, message);
}

function safeRead(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    if (value === null) return fallback;
    return JSON.parse(value);
  } catch {
    setError("Saved local data could not be read. Existing browser data was left unchanged.");
    return fallback;
  }
}

function safeWrite(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    lastStorageError = "";
    return result(true);
  } catch {
    return setError("Browser storage is unavailable or full. Your change was not saved.");
  }
}

function readArray(key) {
  const value = safeRead(key, []);
  if (Array.isArray(value)) return value;
  setError("Saved local data has an unexpected format.");
  return [];
}

export const getMedicines = () =>
  readArray(KEYS.medicines).map((m) => ({
    ...m,
    ingredient_ids: Array.isArray(m.ingredient_ids) ? m.ingredient_ids : [],
    confirmed_by_user: Boolean(m.confirmed_by_user ?? true)
  }));

export const getHistory = () => readArray(KEYS.history);
export const saveMedicines = (medicines) => safeWrite(KEYS.medicines, medicines);
export const saveHistory = (history) => safeWrite(KEYS.history, history);
export const getLastStorageError = () => lastStorageError;

export function upsertMedicine(medicine) {
  if (!medicine.confirmed_by_user) {
    throw new Error("Unconfirmed predictions cannot be saved to the cabinet.");
  }
  const medicines = getMedicines();
  const index = medicines.findIndex((item) => item.id === medicine.id);
  if (index >= 0) medicines[index] = medicine;
  else medicines.unshift(medicine);
  const saveResult = saveMedicines(medicines);
  if (!saveResult.ok) throw new Error(saveResult.message);
  return medicine;
}

export function deleteMedicine(id) {
  return saveMedicines(getMedicines().filter((medicine) => medicine.id !== id));
}

export function deleteHistory(id) {
  return saveHistory(getHistory().filter((scan) => scan.id !== id));
}

export function addHistory(scan) {
  const history = getHistory();
  history.unshift(scan);
  return saveHistory(history);
}

export function clearAllLocalData() {
  const r1 = saveMedicines([]);
  const r2 = saveHistory([]);
  if (r1.ok && r2.ok) return result(true);
  return setError("Local browser data could not be deleted.");
}
