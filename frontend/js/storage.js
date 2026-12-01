import { demoHistory, demoMedicines } from "./mockData.js";

const KEYS = { medicines: "medilens-demo-medicines", history: "medilens-demo-history", initialized: "medilens-demo-initialized" };
let lastStorageError = "";

function result(ok, message = "") { return { ok, message }; }

function setError(message) {
  lastStorageError = message;
  if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent("storage-error", { detail: message }));
  return result(false, message);
}

function safeRead(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    if (value === null) return fallback;
    return JSON.parse(value);
  } catch (error) {
    setError("Saved demo data could not be read. Your existing browser data was left unchanged.");
    return fallback;
  }
}

function safeWrite(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    lastStorageError = "";
    return result(true);
  } catch (error) {
    return setError("Browser storage is unavailable or full. Your change was not saved.");
  }
}

function safeSetRaw(key, value) {
  try {
    localStorage.setItem(key, value);
    lastStorageError = "";
    return result(true);
  } catch (error) {
    return setError("Browser storage is unavailable or full. Your change was not saved.");
  }
}

function safeRemove(key) {
  try {
    localStorage.removeItem(key);
    lastStorageError = "";
    return result(true);
  } catch (error) {
    return setError("Browser storage is unavailable. The existing demo data was not removed.");
  }
}

function normalizeHistory(history) {
  if (!Array.isArray(history)) return [];
  return history.map((scan) => {
    const detected = Number.isFinite(scan.detected) ? scan.detected : 0;
    const confirmed = Number.isFinite(scan.confirmed) ? scan.confirmed : 0;
    const reviewed = Number.isFinite(scan.reviewed)
      ? Math.min(Math.max(scan.reviewed, confirmed), detected)
      : scan.status === "Completed" ? detected : scan.status === "Needs review" ? 0 : confirmed;
    return { ...scan, detected, confirmed, reviewed };
  });
}

function readArray(key) {
  const value = safeRead(key, []);
  if (Array.isArray(value)) return value;
  setError("Saved demo data has an unexpected format. Your existing browser data was left unchanged.");
  return [];
}

export function initializeDemoData() {
  try {
    if (localStorage.getItem(KEYS.initialized) !== null) return result(true);
  } catch (error) {
    return setError("Browser storage is unavailable. Demo data cannot be initialized or saved.");
  }

  let existingMedicines;
  let existingHistory;
  try {
    existingMedicines = localStorage.getItem(KEYS.medicines);
    existingHistory = localStorage.getItem(KEYS.history);
  } catch (error) {
    return setError("Browser storage is unavailable. Demo data cannot be initialized or saved.");
  }
  if (existingMedicines === null) {
    const medicinesResult = safeWrite(KEYS.medicines, structuredClone(demoMedicines));
    if (!medicinesResult.ok) return medicinesResult;
  }
  if (existingHistory === null) {
    const historyResult = safeWrite(KEYS.history, structuredClone(demoHistory));
    if (!historyResult.ok) return historyResult;
  }
  const initializedResult = safeSetRaw(KEYS.initialized, "true");
  if (!initializedResult.ok) return initializedResult;
  return result(true);
}

export const getMedicines = () => readArray(KEYS.medicines);
export const getHistory = () => normalizeHistory(readArray(KEYS.history));
export const saveMedicines = (medicines) => safeWrite(KEYS.medicines, medicines);
export const saveHistory = (history) => safeWrite(KEYS.history, history);
export const getLastStorageError = () => lastStorageError;

export function upsertMedicine(medicine) {
  const medicines = getMedicines();
  const index = medicines.findIndex((item) => item.id === medicine.id);
  if (index >= 0) medicines[index] = medicine; else medicines.unshift(medicine);
  const saveResult = saveMedicines(medicines);
  if (!saveResult.ok) throw new Error(saveResult.message);
  return medicine;
}

export function deleteMedicine(id) { return saveMedicines(getMedicines().filter((medicine) => medicine.id !== id)); }
export function deleteHistory(id) { return saveHistory(getHistory().filter((scan) => scan.id !== id)); }
export function addHistory(scan) { const history = getHistory(); history.unshift(scan); return saveHistory(history); }

export function clearDemoData() {
  const snapshot = {};
  try {
    Object.entries(KEYS).forEach(([name, key]) => { snapshot[name] = localStorage.getItem(key); });
  } catch (error) {
    return setError("Browser storage is unavailable. Demo data could not be reset.");
  }
  const writes = [
    safeWrite(KEYS.medicines, structuredClone(demoMedicines)),
    safeWrite(KEYS.history, structuredClone(demoHistory)),
    safeSetRaw(KEYS.initialized, "true")
  ];
  if (writes.every((write) => write.ok)) return result(true);

  Object.entries(KEYS).forEach(([name, key]) => {
    if (snapshot[name] === null) safeRemove(key); else safeSetRaw(key, snapshot[name]);
  });
  return setError("Demo data could not be reset. The previous browser data was restored.");
}
