from __future__ import annotations

import json
from pathlib import Path

from agentshield_fw.core.schemas import ActionIntent, FirewallDecision


def export_schema(schema: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def export_phase02_schemas(schema_dir: Path = Path("docs/schemas")) -> list[Path]:
    outputs = [
        schema_dir / "action_intent.schema.json",
        schema_dir / "firewall_decision.schema.json",
    ]
    export_schema(ActionIntent.model_json_schema(), outputs[0])
    export_schema(FirewallDecision.model_json_schema(), outputs[1])
    return outputs
