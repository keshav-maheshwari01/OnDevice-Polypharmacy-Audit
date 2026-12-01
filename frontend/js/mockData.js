export const demoMedicines = [
  { id: "med-1", name: "Metformin", ingredient: "metformin", strength: "500 mg", form: "Tablet", addedAt: "2026-11-28", source: "Demo confirmation" },
  { id: "med-2", name: "Lisinopril", ingredient: "lisinopril", strength: "10 mg", form: "Tablet", addedAt: "2026-11-29", source: "Demo confirmation" },
  { id: "med-3", name: "Ibuprofen", ingredient: "ibuprofen", strength: "200 mg", form: "Caplet", addedAt: "2026-11-30", source: "Manual demo entry" }
];

export const demoHistory = [
  { id: "scan-1", date: "2026-11-30T10:30:00", detected: 3, reviewed: 2, confirmed: 2, status: "Partially reviewed" },
  { id: "scan-2", date: "2026-11-28T15:10:00", detected: 2, reviewed: 2, confirmed: 2, status: "Completed" }
];

const candidateSets = [
  [
    { id: "cand-metformin", name: "Metformin", ingredient: "metformin", strength: "500 mg", shape: "Round", color: "White", imprint: "93 72", confidence: 94 },
    { id: "cand-acetaminophen", name: "Acetaminophen", ingredient: "acetaminophen", strength: "500 mg", shape: "Capsule", color: "White", imprint: "L484", confidence: 72 },
    { id: "cand-atorvastatin", name: "Atorvastatin", ingredient: "atorvastatin", strength: "20 mg", shape: "Oval", color: "White", imprint: "AT 20", confidence: 41 },
    { id: "cand-glipizide", name: "Glipizide", ingredient: "glipizide", strength: "5 mg", shape: "Round", color: "White", imprint: "M G 5", confidence: 28 },
    { id: "cand-unknown-1", name: "No supported match", ingredient: "", strength: "", shape: "—", color: "—", imprint: "—", confidence: 12 }
  ],
  [
    { id: "cand-lisinopril", name: "Lisinopril", ingredient: "lisinopril", strength: "10 mg", shape: "Round", color: "Pink", imprint: "L 10", confidence: 89 },
    { id: "cand-amlodipine", name: "Amlodipine", ingredient: "amlodipine", strength: "5 mg", shape: "Round", color: "White", imprint: "A 5", confidence: 68 },
    { id: "cand-rosuvastatin", name: "Rosuvastatin", ingredient: "rosuvastatin", strength: "10 mg", shape: "Round", color: "Pink", imprint: "RSV 10", confidence: 37 },
    { id: "cand-losartan", name: "Losartan", ingredient: "losartan", strength: "50 mg", shape: "Oval", color: "White", imprint: "L 50", confidence: 31 },
    { id: "cand-unknown-2", name: "No supported match", ingredient: "", strength: "", shape: "—", color: "—", imprint: "—", confidence: 10 }
  ],
  [
    { id: "cand-ibuprofen", name: "Ibuprofen", ingredient: "ibuprofen", strength: "200 mg", shape: "Caplet", color: "Brown", imprint: "I-2", confidence: 82 },
    { id: "cand-naproxen", name: "Naproxen", ingredient: "naproxen", strength: "220 mg", shape: "Oval", color: "Blue", imprint: "N 220", confidence: 56 },
    { id: "cand-vitamin-d", name: "Vitamin D3", ingredient: "cholecalciferol", strength: "1000 IU", shape: "Round", color: "Yellow", imprint: "D3", confidence: 34 },
    { id: "cand-omeprazole", name: "Omeprazole", ingredient: "omeprazole", strength: "20 mg", shape: "Capsule", color: "Purple", imprint: "OM 20", confidence: 19 },
    { id: "cand-unknown-3", name: "No supported match", ingredient: "", strength: "", shape: "—", color: "—", imprint: "—", confidence: 8 }
  ]
];

export function createDemoDetections() {
  return candidateSets.map((candidates, index) => ({
    id: `pill-${index + 1}`,
    label: `Pill ${index + 1}`,
    box: [[14, 25, 21, 31], [52, 18, 25, 34], [39, 59, 22, 28]][index],
    candidates: structuredClone(candidates),
    status: "pending",
    selectedCandidateId: null
  }));
}

export const auditRules = [
  {
    id: "demo-rule-001", ingredients: ["ibuprofen", "lisinopril"], severity: "Moderate",
    title: "Illustrative local rule: NSAID + ACE inhibitor", source: "Demo rule set derived for prototype review", referenceDate: "2026-10-09",
    detail: "This demo pairing is shown only to demonstrate the local rules workflow. Check packaging and consult a qualified professional for real medication decisions."
  },
  {
    id: "demo-rule-002", ingredients: ["ibuprofen", "naproxen"], severity: "High",
    title: "Illustrative local rule: duplicate NSAID class", source: "Demo rule set derived for prototype review", referenceDate: "2026-10-09",
    detail: "This is sample content for an academic prototype, not a complete medication safety rule."
  },
  {
    id: "demo-rule-003", ingredients: ["metformin", "contrast-media"], severity: "Moderate",
    title: "Illustrative local rule: coverage example", source: "Demo rule set derived for prototype review", referenceDate: "2026-10-09",
    detail: "No contrast-media entry is present in this demo list; this demonstrates limited rule coverage."
  }
];

export const mockConfig = {
  catalogVersion: "Demo catalog 0.1",
  rulesVersion: "Illustrative local rules 0.1",
  lastReview: "09 Oct 2026"
};
