"""Refresh per-route curve labels from the current Lima edge inventory.

This updates only the ``curves`` annotation in P0--P3 ``all_routes`` files.
Predicted and projected times are preserved. The edge inventory is the sole
source of curve labels, so stale route-level curve lists cannot enter reports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


PHASE_FILES = (
    "all_routes_gat.csv",
    "all_routes_gatv2.csv",
    "p1_all_routes_gat.csv",
    "p1_all_routes_gatv2.csv",
    "p2_all_routes_gat.csv",
    "p2_all_routes_gatv2.csv",
    "p3_all_routes_gat.csv",
    "p3_all_routes_gatv2.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_hops(value: Any, route_key: str) -> list[str]:
    try:
        hops = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{route_key}: hops no contiene JSON válido.") from exc
    if not isinstance(hops, list) or len(hops) < 2:
        raise ValueError(f"{route_key}: se requieren al menos dos estaciones en hops.")
    return [str(hop) for hop in hops]


def _edge_curve_lookup(edges_path: Path) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    with edges_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"u", "v", "curve_type"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{edges_path}: faltan columnas {sorted(missing)}.")
        for row in reader:
            u, v = str(row["u"]), str(row["v"])
            curve = str(row["curve_type"]).strip()
            if not curve:
                raise ValueError(f"Arista {u!r}--{v!r} sin curve_type.")
            for pair in ((u, v), (v, u)):
                previous = lookup.setdefault(pair, curve)
                if previous != curve:
                    raise ValueError(f"Etiquetas incompatibles para el par {pair!r}.")
    return lookup


def _atomic_update_routes(path: Path, lookup: dict[tuple[str, str], str]) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or ())
        if not fields or "hops" not in fields:
            raise ValueError(f"{path}: falta la columna hops.")
        rows = list(reader)
    if "curves" not in fields:
        fields.append("curves")

    for row_index, row in enumerate(rows, start=2):
        route_key = ":".join(
            str(row.get(column, ""))
            for column in ("scenario_id", "line", "start_stop_id", "end_stop_id")
        )
        hops = _read_hops(row.get("hops", ""), f"{path.name}:{row_index} ({route_key})")
        labels: list[str] = []
        for u, v in zip(hops, hops[1:]):
            curve = lookup.get((u, v))
            if curve is None:
                raise ValueError(f"{path.name}:{row_index}: falta arista {u!r}--{v!r} en edges.csv.")
            labels.append(curve)
        row["curves"] = json.dumps(labels, ensure_ascii=False, separators=(",", ":"))

    handle, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return len(rows)


def refresh_route_curves(
    outputs_dir: Path = Path("src/outputs"),
    edges_path: Path = Path("src/data/processedLima/edges.csv"),
    audit_path: Path | None = None,
) -> dict[str, Any]:
    outputs_dir = Path(outputs_dir)
    edges_path = Path(edges_path)
    lookup = _edge_curve_lookup(edges_path)
    refreshed: dict[str, int] = {}
    hashes: dict[str, str] = {str(edges_path): _sha256(edges_path)}

    for filename in PHASE_FILES:
        path = outputs_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Falta una salida de ruta requerida: {path}")
        refreshed[filename] = _atomic_update_routes(path, lookup)
        hashes[str(path)] = _sha256(path)

    audit = {
        "source": str(edges_path),
        "edge_label_pairs": len(lookup) // 2,
        "refreshed_route_rows": refreshed,
        "input_and_output_sha256": hashes,
        "updated_columns": ["curves"],
        "preserved_columns": "All route fields except curves retain their values.",
    }
    if audit_path is not None:
        audit_path = Path(audit_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--edges", type=Path, default=Path("src/data/processedLima/edges.csv"))
    parser.add_argument(
        "--audit", type=Path,
        default=Path("src/outputs/lima/curve_refresh_audit.json"),
    )
    args = parser.parse_args()
    result = refresh_route_curves(args.outputs_dir, args.edges, args.audit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
