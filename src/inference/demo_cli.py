"""Offline CLI demonstration of the full Scan -> Confirm -> Audit pipeline using TFLite models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference.pipeline import ImageScanner
from src.rules.audit_engine import InteractionAudit, MedicineStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline TFLite pill scan and interaction audit.")
    parser.add_argument("--image", required=True, help="Path to a multi-pill image.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--confirm-top1",
        action="store_true",
        help="Simulate user confirming each candidate with status CANDIDATES_AVAILABLE.",
    )
    args = parser.parse_args()

    scanner = ImageScanner(args.config)
    scan_result = scanner.scan(args.image)

    output: dict[str, object] = {"scan": scan_result}

    if args.confirm_top1 and scan_result.get("detections"):
        store = MedicineStore(Path(scanner.cfg["paths"]["local_data_root"]) / "pill_catalog.json")
        audit = InteractionAudit(
            Path(scanner.cfg["paths"]["local_data_root"]) / "ingredients.json",
            Path(scanner.cfg["paths"]["local_data_root"]) / "interaction_rules.json",
        )
        for det in scan_result["detections"]:
            if det["classification_status"] == "CANDIDATES_AVAILABLE" and det["candidates"]:
                store.confirm(det["candidates"][0]["catalog_id"], user_confirmed=True, decision="confirm")
            else:
                store.confirm(None, user_confirmed=True, decision="unknown")
        output["audit"] = audit.check(store.list_entries())

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
