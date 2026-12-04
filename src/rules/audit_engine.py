"""Local medicine store and DailyMed-sourced drug interaction audit engine."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any


_INGREDIENT_SYNONYMS = {
    "acetaminophen": "ing_paracetamol",
    "paracetamol": "ing_paracetamol",
    "frusemide": "ing_furosemide",
    "warfarin_sodium": "ing_warfarin",
    "amiodarone_hydrochloride": "ing_amiodarone",
    "clopidogrel_bisulfate": "ing_clopidogrel",
    "atorvastatin_calcium": "ing_atorvastatin",
}


def normalize_ingredient_id(raw: str) -> str:
    """Normalizes free-text ingredient names or salt variants into canonical ing_* IDs."""
    text = str(raw).strip().lower()
    if not text:
        return ""
    if text.startswith("ing_"):
        slug = re.sub(r"[^a-z0-9]+", "_", text[4:]).strip("_")
        return _INGREDIENT_SYNONYMS.get(slug, f"ing_{slug}")
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return _INGREDIENT_SYNONYMS.get(slug, f"ing_{slug}")


@dataclass
class ConfirmedMedicineEntry:
    """A medicine explicitly confirmed or manually entered by the user."""

    entry_id: str
    catalog_id: str | None
    display_name: str
    ingredient_ids: list[str]
    strength: str = ""
    confirmed_by_user: bool = True
    added_at: str = field(default_factory=lambda: date.today().isoformat())
    source: str = "user_confirmed"
    ndc: str = ""
    labeler: int | None = None
    product: int | None = None


@dataclass
class StoreResult:
    status: str  # SAVED | UNKNOWN | INVALID
    entry: ConfirmedMedicineEntry | None = None
    message: str = ""


class MedicineStore:
    """In-memory / JSON-backed local store enforcing explicit user confirmation."""

    def __init__(self, catalog_path: str | Path) -> None:
        self.catalog_path = Path(catalog_path)
        catalog_data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.catalog_by_id: dict[str, dict[str, Any]] = {
            item["catalog_id"]: item for item in catalog_data.get("items", [])
        }
        self._entries: dict[str, ConfirmedMedicineEntry] = {}

    def confirm(
        self,
        catalog_id: str | None,
        user_confirmed: bool,
        decision: str = "confirm",  # confirm | reject | unknown
        custom_name: str | None = None,
        custom_ingredient_ids: list[str] | None = None,
        strength: str = "",
    ) -> StoreResult:
        """Only saves a medicine when user_confirmed=True and decision=='confirm'."""
        if decision == "unknown":
            return StoreResult(status="UNKNOWN", message="Marked as unknown; not added to medicine list.")
        if decision == "reject" or not user_confirmed:
            return StoreResult(status="INVALID", message="User confirmation is required before saving.")

        if catalog_id is not None:
            if catalog_id not in self.catalog_by_id:
                return StoreResult(status="INVALID", message=f"Unsupported catalog_id: {catalog_id}")
            item = self.catalog_by_id[catalog_id]
            entry = ConfirmedMedicineEntry(
                entry_id=f"entry-{uuid.uuid4().hex[:8]}",
                catalog_id=catalog_id,
                display_name=item["display_name"],
                ingredient_ids=list(item["ingredient_ids"]),
                strength=strength or item.get("strength", ""),
                confirmed_by_user=True,
                source="user_confirmed_catalog",
            )
            self._entries[entry.entry_id] = entry
            return StoreResult(status="SAVED", entry=entry, message="Confirmed medicine saved locally.")

        if not custom_name or not custom_ingredient_ids:
            return StoreResult(
                status="INVALID",
                message="Manual entries require both display_name and ingredient_ids.",
            )

        entry = ConfirmedMedicineEntry(
            entry_id=f"entry-{uuid.uuid4().hex[:8]}",
            catalog_id=None,
            display_name=custom_name.strip(),
            ingredient_ids=[ing.strip() for ing in custom_ingredient_ids if ing.strip()],
            strength=strength.strip(),
            confirmed_by_user=True,
            source="manual_user_entry",
        )
        self._entries[entry.entry_id] = entry
        return StoreResult(status="SAVED", entry=entry, message="Manual medicine entry saved locally.")

    def list_entries(self) -> list[ConfirmedMedicineEntry]:
        return list(self._entries.values())

    def delete_entry(self, entry_id: str) -> bool:
        return self._entries.pop(entry_id, None) is not None

    def clear_all(self) -> None:
        self._entries.clear()


class InteractionAudit:
    """Rule-based local audit over user-confirmed active ingredients and NDC product codes."""

    DISCLAIMER = (
        "Academic prototype only. Not for diagnosis, prescribing, dosage advice, or clinical "
        "decision-making. Absence of a matched rule never implies a combination is safe."
    )

    def __init__(self, ingredients_path: str | Path, rules_path: str | Path) -> None:
        ing_data = json.loads(Path(ingredients_path).read_text(encoding="utf-8"))
        rules_data = json.loads(Path(rules_path).read_text(encoding="utf-8"))

        self.ingredients_by_id: dict[str, dict[str, Any]] = {
            item["ingredient_id"]: item for item in ing_data.get("ingredients", [])
        }
        self.rule_set_version: str = rules_data.get("rule_set_version", "unknown")
        self.rules: list[dict[str, Any]] = rules_data.get("rules", [])
        self._rules_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for rule in self.rules:
            pair = tuple(sorted([rule["ingredient_1"], rule["ingredient_2"]]))
            self._rules_by_pair.setdefault((pair[0], pair[1]), []).append(rule)

    def check(self, entries: list[ConfirmedMedicineEntry]) -> dict[str, Any]:
        confirmed = [e for e in entries if e.confirmed_by_user]
        if len(confirmed) != len(entries):
            raise ValueError("Unconfirmed predictions cannot enter the interaction audit.")

        # 1. Duplicate canonical active ingredients across confirmed entries
        ing_occurrences: dict[str, list[ConfirmedMedicineEntry]] = {}
        unmapped_entries: list[dict[str, str]] = []
        for entry in confirmed:
            if not entry.ingredient_ids:
                unmapped_entries.append(
                    {
                        "entry_id": entry.entry_id,
                        "display_name": entry.display_name,
                        "catalog_id": entry.catalog_id or "",
                        "reason": "NDC-only entry has no active ingredient mapping for DailyMed rules.",
                    }
                )
                continue
            for raw_ing in entry.ingredient_ids:
                ing_id = normalize_ingredient_id(raw_ing)
                if ing_id:
                    ing_occurrences.setdefault(ing_id, []).append(entry)

        duplicate_ingredients = []
        for ing_id, owners in sorted(ing_occurrences.items()):
            if len(owners) > 1:
                ing_info = self.ingredients_by_id.get(ing_id, {})
                duplicate_ingredients.append(
                    {
                        "ingredient_id": ing_id,
                        "ingredient_name": ing_info.get("canonical_name", ing_id),
                        "count": len(owners),
                        "entries": [
                            {"entry_id": o.entry_id, "display_name": o.display_name} for o in owners
                        ],
                        "message": (
                            f"Repeated active ingredient '{ing_info.get('canonical_name', ing_id)}' "
                            f"appears in {len(owners)} confirmed entries."
                        ),
                    }
                )

        # 2. Duplicate NDC / product-code checks (for ePillID / catalog entries)
        by_catalog: dict[str, list[ConfirmedMedicineEntry]] = {}
        by_prod: dict[tuple[int, int], list[ConfirmedMedicineEntry]] = {}
        for entry in confirmed:
            if entry.catalog_id:
                by_catalog.setdefault(entry.catalog_id, []).append(entry)
            if entry.labeler is not None and entry.product is not None:
                by_prod.setdefault((entry.labeler, entry.product), []).append(entry)

        duplicate_products: list[dict[str, Any]] = []
        for cid, owners in sorted(by_catalog.items()):
            if len(owners) > 1:
                duplicate_products.append(
                    {
                        "type": "duplicate_pill",
                        "catalog_id": cid,
                        "count": len(owners),
                        "entries": [
                            {"entry_id": o.entry_id, "display_name": o.display_name} for o in owners
                        ],
                        "message": f"Same catalog pill ({owners[0].ndc or cid}) appears {len(owners)} times.",
                    }
                )
        for (lab, prod), owners in sorted(by_prod.items()):
            distinct_cids = {o.catalog_id for o in owners if o.catalog_id}
            if len(distinct_cids) > 1:
                duplicate_products.append(
                    {
                        "type": "same_product",
                        "catalog_id": f"{lab}-{prod}",
                        "count": len(owners),
                        "entries": [
                            {"entry_id": o.entry_id, "display_name": o.display_name} for o in owners
                        ],
                        "message": (
                            f"{len(owners)} confirmed pills share product code ({lab}-{prod}) "
                            "and may represent variants of the same medication."
                        ),
                    }
                )

        # 3. Unique ingredient pair generation & DailyMed rule matching
        unique_ings = sorted(ing_occurrences.keys())
        findings: list[dict[str, Any]] = []
        covered_pairs: list[list[str]] = []
        uncovered_pairs: list[dict[str, str]] = []

        for ing_a, ing_b in combinations(unique_ings, 2):
            pair_key = (ing_a, ing_b) if ing_a <= ing_b else (ing_b, ing_a)
            matched = self._rules_by_pair.get(pair_key, [])
            if matched:
                covered_pairs.append([pair_key[0], pair_key[1]])
                for rule in matched:
                    findings.append(
                        {
                            "rule_id": rule["rule_id"],
                            "ingredient_1": pair_key[0],
                            "ingredient_1_name": self.ingredients_by_id.get(pair_key[0], {}).get(
                                "canonical_name", pair_key[0]
                            ),
                            "ingredient_2": pair_key[1],
                            "ingredient_2_name": self.ingredients_by_id.get(pair_key[1], {}).get(
                                "canonical_name", pair_key[1]
                            ),
                            "severity": rule["severity"],
                            "summary": rule["summary"],
                            "source": rule["source"],
                            "label_id": rule["label_id"],
                            "review_date": rule["review_date"],
                        }
                    )
            else:
                uncovered_pairs.append(
                    {
                        "ingredient_1": pair_key[0],
                        "ingredient_1_name": self.ingredients_by_id.get(pair_key[0], {}).get(
                            "canonical_name", pair_key[0]
                        ),
                        "ingredient_2": pair_key[1],
                        "ingredient_2_name": self.ingredients_by_id.get(pair_key[1], {}).get(
                            "canonical_name", pair_key[1]
                        ),
                        "coverage_status": "NOT_COVERED",
                    }
                )

        has_any_flag = bool(findings or duplicate_ingredients or duplicate_products)
        status = "COMPLETE" if (has_any_flag or (not uncovered_pairs and not unmapped_entries)) else "UNCOVERED"
        if (uncovered_pairs or unmapped_entries) and not has_any_flag:
            status = "UNCOVERED"

        return {
            "status": status,
            "rule_set_version": self.rule_set_version,
            "checked_entries": [asdict(e) for e in confirmed],
            "duplicate_ingredients": duplicate_ingredients,
            "duplicate_products": duplicate_products,
            "findings": findings,
            "covered_pairs": covered_pairs,
            "uncovered_pairs": uncovered_pairs,
            "unmapped_entries": unmapped_entries,
            "disclaimer": self.DISCLAIMER,
        }
