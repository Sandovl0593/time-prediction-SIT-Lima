"""Genera curve_type para las aristas y curvas P1 para las rutas de Lima."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


CURVE_DISTRIBUTION: dict[str, float] = {
    "R": 0.50,
    "SL": 0.15,
    "SN": 0.03,
    "CL": 0.12,
    "CR": 0.17,
    "CF": 0.03,
}


def _curve_counts(n_edges: int) -> dict[str, int]:
    """Calcula cantidades enteras con la distribución solicitada."""
    raw_counts = {
        curve_type: percentage * n_edges
        for curve_type, percentage in CURVE_DISTRIBUTION.items()
    }
    counts = {curve_type: int(count) for curve_type, count in raw_counts.items()}
    remaining = n_edges - sum(counts.values())
    by_remainder = sorted(
        raw_counts,
        key=lambda curve_type: raw_counts[curve_type] - counts[curve_type],
        reverse=True,
    )
    for curve_type in by_remainder[:remaining]:
        counts[curve_type] += 1
    return counts


def assign_curve_types(edges: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Asigna curve_type aleatoriamente y de forma reproducible a cada arista."""
    if edges.empty:
        raise ValueError("edges.csv no contiene aristas.")

    result = edges.copy()
    curve_types = [
        curve_type
        for curve_type, count in _curve_counts(len(result)).items()
        for _ in range(count)
    ]
    random.Random(seed).shuffle(curve_types)
    result["curve_type"] = curve_types
    return result


def _parse_hops(value: Any) -> list[str]:
    if isinstance(value, list):
        hops = value
    else:
        hops = json.loads(str(value))
    if not isinstance(hops, list) or len(hops) < 2:
        raise ValueError(f"hops inválido: {value!r}")
    return [str(stop_id) for stop_id in hops]


def _edge_curve_lookup(edges: pd.DataFrame) -> dict[tuple[str, str], str]:
    required = {"u", "v", "curve_type"}
    missing = required.difference(edges.columns)
    if missing:
        raise ValueError(f"edges.csv sin columnas requeridas: {sorted(missing)}")

    lookup: dict[tuple[str, str], str] = {}
    for _, edge in edges.iterrows():
        key = (str(edge["u"]), str(edge["v"]))
        reverse_key = (key[1], key[0])
        lookup.setdefault(key, str(edge["curve_type"]))
        lookup.setdefault(reverse_key, str(edge["curve_type"]))
    return lookup


def curves_for_hops(hops: Any, edge_lookup: dict[tuple[str, str], str]) -> list[str]:
    """Obtiene un curve_type por cada par consecutivo de hops."""
    hop_ids = _parse_hops(hops)
    curves: list[str] = []
    for start, end in zip(hop_ids, hop_ids[1:]):
        curve_type = edge_lookup.get((start, end))
        if curve_type is None:
            raise ValueError(f"No existe arista para el hop {start!r} -> {end!r}")
        curves.append(curve_type)
    return curves


def annotate_routes(
    routes: pd.DataFrame, edge_lookup: dict[tuple[str, str], str]
) -> pd.DataFrame:
    """Agrega o reemplaza curves usando los hops de cada ruta."""
    if "hops" not in routes.columns:
        raise ValueError("El CSV de rutas no contiene la columna 'hops'.")
    result = routes.copy()
    result["curves"] = result["hops"].map(
        lambda hops: json.dumps(curves_for_hops(hops, edge_lookup), ensure_ascii=False)
    )
    return result


def generate_p1(
    processed_dir: Path = Path("src/data/processedLima"),
    output_dir: Path = Path("src/outputs"),
    seed: int = 42,
) -> None:
    """Genera curve_type en edges.csv y curves en los dos CSV de rutas."""
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)
    edges_path = processed_dir / "edges.csv"
    edges = pd.read_csv(edges_path, low_memory=False)
    edges_with_curves = assign_curve_types(edges, seed=seed)
    edge_lookup = _edge_curve_lookup(edges_with_curves)
    edges_with_curves.to_csv(edges_path, index=False)

    for filename in ("all_routes_gat.csv", "all_routes_gatv2.csv"):
        routes_path = output_dir / filename
        routes = pd.read_csv(routes_path, low_memory=False)
        annotate_routes(routes, edge_lookup).to_csv(routes_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-dir", type=Path, default=Path("src/data/processedLima")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_p1(args.processed_dir, args.output_dir, seed=args.seed)
    print("P1 generado: curve_type en edges.csv y curves en ambos all_routes.")


if __name__ == "__main__":
    main()
