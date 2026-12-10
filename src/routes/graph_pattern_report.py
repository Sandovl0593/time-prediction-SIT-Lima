"""Read-only graph-pattern analysis of frozen P0-P3 route predictions.

The report joins the eight existing all_routes files to the processed Lima
graph. It never imports or changes a model and never writes to an input file.
Run from the repository root with:

    python -m src.routes.graph_pattern_report
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm


PHASE_FILES = {
    "P0": {"GAT": "all_routes_gat.csv", "GATv2": "all_routes_gatv2.csv"},
    "P1": {"GAT": "p1_all_routes_gat.csv", "GATv2": "p1_all_routes_gatv2.csv"},
    "P2": {"GAT": "p2_all_routes_gat.csv", "GATv2": "p2_all_routes_gatv2.csv"},
    "P3": {"GAT": "p3_all_routes_gat.csv", "GATv2": "p3_all_routes_gatv2.csv"},
}
ROUTE_KEY = ("scenario_id", "route_type", "line", "start_stop_id", "end_stop_id", "hops")
PREDICTION_COLUMNS = ("target", "pred", "length_real_km", "edge_predictions_s", "edge_targets_s")
MODELS = ("GAT", "GATv2")
PHASES = tuple(PHASE_FILES)
PHASE_COLORS = {"P0": "#7f7f7f", "P1": "#4c78a8", "P2": "#2a9d8f", "P3": "#f58518"}
MODEL_COLORS = {"GAT": "#1f77b4", "GATv2": "#d62728"}
CENTRALITY_TERCILES = ("Baja", "Media", "Alta")


@dataclass(frozen=True)
class ReportPaths:
    output_dir: Path
    route_features: Path
    route_predictions: Path
    edge_observations: Path
    edge_hotspots: Path
    graph_strata: Path
    phase_deltas: Path
    route_choices: Path
    route_choice_summary: Path
    audit: Path
    topology_figure: Path
    edge_residual_figure: Path
    graph_strata_figure: Path
    route_choice_figure: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_pair(first: object, second: object) -> tuple[str, str]:
    return tuple(sorted((str(first), str(second))))


def _route_id(key: tuple[str, ...]) -> str:
    return hashlib.sha1("\x1f".join(key).encode("utf-8")).hexdigest()[:16]


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "si", "sí"}


def _parse_list(value: object, column: str) -> list[str]:
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"{column} no contiene una lista JSON válida: {value!r}") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{column} debe contener una lista: {value!r}")
    return [str(item) for item in parsed]


def _read_prediction_file(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    required = set(ROUTE_KEY) | set(PREDICTION_COLUMNS) | {"has_target", "covered", "route_type", "line"}
    frame = pd.read_csv(path, low_memory=False)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path}: faltan columnas: {missing}")
    before = len(frame)
    eligible = frame["has_target"].map(_as_bool) & frame["covered"].map(_as_bool)
    for column in ("target", "pred", "length_real_km"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        eligible &= np.isfinite(frame[column])
    frame = frame.loc[eligible].copy()
    if frame.empty:
        raise ValueError(f"{path}: no hay rutas cubiertas con target y predicción finitos.")
    frame[list(ROUTE_KEY)] = frame[list(ROUTE_KEY)].astype(str)
    if frame.duplicated(list(ROUTE_KEY)).any():
        raise ValueError(f"{path}: hay claves de ruta duplicadas.")
    frame = frame.sort_values(list(ROUTE_KEY)).reset_index(drop=True)
    return frame, {"rows_in_file": int(before), "rows_used": int(len(frame)), "rows_excluded": int(before - len(frame))}


def _route_key(row: Any) -> tuple[str, ...]:
    return tuple(str(getattr(row, name)) for name in ROUTE_KEY)


def _haversine_km(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = np.radians(first)
    lon2, lat2 = np.radians(second)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    value = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0))))


def _bearing_degrees(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = np.radians(first)
    lon2, lat2 = np.radians(second)
    delta_lon = lon2 - lon1
    y = np.sin(delta_lon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    return float(np.degrees(np.arctan2(y, x)))


def _angle_difference(first: float, second: float) -> float:
    return abs((second - first + 180.0) % 360.0 - 180.0)


def _load_graph(nodes_path: Path, edges_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]], nx.Graph, dict[str, dict[str, float]]]:
    nodes = pd.read_csv(nodes_path, low_memory=False)
    edges = pd.read_csv(edges_path, low_memory=False)
    required_nodes = {"GTFS Stop ID", "GTFS Latitude", "GTFS Longitude"}
    required_edges = {"u", "v", "line", "edge_type", "length_m", "travel_time_s"}
    if required_nodes.difference(nodes.columns) or required_edges.difference(edges.columns):
        raise ValueError("nodes.csv o edges.csv no tienen las columnas requeridas para el análisis.")
    nodes["GTFS Stop ID"] = nodes["GTFS Stop ID"].astype(str)
    node_attrs: dict[str, dict[str, Any]] = {}
    density_columns = [column for column in nodes.columns if column.casefold().startswith("density")]
    for row in nodes.to_dict("records"):
        stop_id = str(row["GTFS Stop ID"])
        attrs: dict[str, Any] = dict(row)
        attrs["lon"] = float(row["GTFS Longitude"])
        attrs["lat"] = float(row["GTFS Latitude"])
        for column in density_columns:
            attrs[column] = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        node_attrs[stop_id] = attrs

    if density_columns:
        density = nodes.set_index("GTFS Stop ID")[density_columns].apply(pd.to_numeric, errors="coerce")
        density = density.fillna(density.median()).fillna(0.0)
        spread = density.std(ddof=0).replace(0, 1.0)
        standardized = (density - density.mean()) / spread
        density_score = standardized.mean(axis=1).to_dict()
    else:
        density_score = {}

    edge_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    graph = nx.Graph(name="Lima structural graph for report")
    graph.add_nodes_from(node_attrs)
    for row in edges.to_dict("records"):
        first, second = str(row["u"]), str(row["v"])
        pair = _canonical_pair(first, second)
        attrs: dict[str, Any] = dict(row)
        attrs["u"] = first
        attrs["v"] = second
        attrs["edge_type"] = str(row.get("edge_type", "in_line"))
        attrs["line"] = str(row.get("line", ""))
        attrs["length_m"] = float(pd.to_numeric(pd.Series([row.get("length_m")]), errors="coerce").iloc[0])
        attrs["travel_time_s"] = float(pd.to_numeric(pd.Series([row.get("travel_time_s")]), errors="coerce").iloc[0])
        attrs["transfer_basis"] = str(row.get("transfer_basis", ""))
        attrs["projection_quality"] = str(row.get("projection_quality", "unknown"))
        attrs["projection_distance"] = float(pd.to_numeric(pd.Series([row.get("projection_distance")]), errors="coerce").iloc[0])
        attrs["reference_count"] = float(pd.to_numeric(pd.Series([row.get("reference_count")]), errors="coerce").iloc[0])
        attrs["edge_id"] = f"{pair[0]}::{pair[1]}::{attrs['edge_type']}::{attrs['line']}"
        edge_lookup.setdefault(pair, []).append(attrs)
        if not graph.has_edge(first, second) or attrs["length_m"] < graph[first][second].get("length_m", float("inf")):
            graph.add_edge(first, second, length_m=attrs["length_m"], edge_id=attrs["edge_id"])

    simple_metrics: dict[str, dict[str, float]] = {}
    if graph.number_of_nodes():
        degree = dict(graph.degree())
        betweenness = nx.betweenness_centrality(graph, weight="length_m", normalized=True)
        core = nx.core_number(graph) if graph.number_of_edges() else {node: 0 for node in graph}
        clustering = nx.clustering(graph)
        articulation = set(nx.articulation_points(graph)) if graph.number_of_edges() else set()
        bridges = {_canonical_pair(first, second) for first, second in nx.bridges(graph)} if graph.number_of_edges() else set()
        edge_betweenness_raw = nx.edge_betweenness_centrality(graph, weight="length_m", normalized=True) if graph.number_of_edges() else {}
        edge_betweenness = {_canonical_pair(first, second): float(value) for (first, second), value in edge_betweenness_raw.items()}
        for node in graph:
            simple_metrics[node] = {
                "degree": float(degree.get(node, 0)),
                "betweenness": float(betweenness.get(node, 0.0)),
                "core_number": float(core.get(node, 0)),
                "clustering": float(clustering.get(node, 0.0)),
                "is_articulation": float(node in articulation),
            }
        graph.graph["bridge_pairs"] = bridges
        graph.graph["edge_betweenness"] = edge_betweenness
        graph.graph["density_score"] = density_score
    return nodes, edges, node_attrs, edge_lookup, graph, simple_metrics


def _select_edge(candidates: list[dict[str, Any]], route_type: str, line: str) -> dict[str, Any]:
    expected_type = "transfer" if route_type.casefold() == "transfer" else "in_line"
    matches = [item for item in candidates if item["edge_type"].casefold() == expected_type]
    if expected_type == "in_line":
        line_matches = [item for item in matches if item["line"] == line]
        if line_matches:
            matches = line_matches
    if not matches:
        raise ValueError(f"No se encuentra la arista ({route_type}, {line}) entre los nodos de la ruta.")
    if len(matches) > 1:
        matches = sorted(matches, key=lambda item: (item["line"] != line, item["edge_id"]))
    return matches[0]


def _route_features(
    reference: pd.DataFrame,
    node_attrs: dict[str, dict[str, Any]],
    edge_lookup: dict[tuple[str, str], list[dict[str, Any]]],
    graph: nx.Graph,
    node_metrics: dict[str, dict[str, float]],
    density_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    route_records: list[dict[str, Any]] = []
    route_edges: dict[str, list[dict[str, Any]]] = {}
    bridge_pairs = graph.graph.get("bridge_pairs", set())
    edge_betweenness = graph.graph.get("edge_betweenness", {})
    density_score = graph.graph.get("density_score", {})
    for row in reference.itertuples(index=False):
        key = _route_key(row)
        route_id = _route_id(key)
        hops = _parse_list(getattr(row, "hops"), "hops")
        if len(hops) < 2:
            raise ValueError(f"Ruta {route_id}: secuencia de estaciones vacía o incompleta.")
        mapped_edges: list[dict[str, Any]] = []
        for first, second in zip(hops, hops[1:]):
            candidates = edge_lookup.get(_canonical_pair(first, second), [])
            selected = _select_edge(candidates, str(getattr(row, "route_type")), str(getattr(row, "line")))
            mapped_edges.append(selected)
        line_names = [item["line"] for item in mapped_edges if item["edge_type"] != "transfer" and item["line"] != "TRANSFER"]
        transitions = sum(1 for a, b in zip(line_names, line_names[1:]) if a != b)
        route_nodes = [node_attrs[stop] for stop in hops]
        coordinates = [(float(item["lon"]), float(item["lat"])) for item in route_nodes]
        endpoint_distance_km = _haversine_km(coordinates[0], coordinates[-1])
        graph_length_km = float(sum(item["length_m"] for item in mapped_edges) / 1000.0)
        route_length_km = float(getattr(row, "length_real_km"))
        bearings = [_bearing_degrees(a, b) for a, b in zip(coordinates, coordinates[1:])]
        turns = [_angle_difference(a, b) for a, b in zip(bearings, bearings[1:])]
        node_values = [node_metrics.get(stop, {}) for stop in hops]
        pairs = [_canonical_pair(item["u"], item["v"]) for item in mapped_edges]
        transfer_edges = [item for item in mapped_edges if item["edge_type"] == "transfer"]
        qualities = [item["projection_quality"] for item in mapped_edges]
        quality_counts = Counter(qualities)
        if any(value == "mode_fallback" for value in qualities):
            quality_class = "Incluye respaldo por modo"
        elif transfer_edges and all(value == "rule_based_transfer" for value in qualities):
            quality_class = "Transferencia basada en regla"
        elif qualities and all(value.startswith("knn") for value in qualities):
            quality_class = "Referencias KNN"
        else:
            quality_class = "Mixta u otra"
        route_density = [float(density_score.get(stop, np.nan)) for stop in hops]
        numeric_projection_distances = [item["projection_distance"] for item in mapped_edges if np.isfinite(item["projection_distance"])]
        numeric_reference_counts = [item["reference_count"] for item in mapped_edges if np.isfinite(item["reference_count"])]
        route_records.append({
            "route_id": route_id,
            **{name: getattr(row, name) for name in ROUTE_KEY if name != "hops"},
            "hops": json.dumps(hops, ensure_ascii=False),
            "n_hops": len(mapped_edges),
            "length_real_km": route_length_km,
            "graph_length_km": graph_length_km,
            "length_closure_error_m": abs(route_length_km - graph_length_km) * 1000.0,
            "endpoint_distance_km": endpoint_distance_km,
            "detour_ratio": route_length_km / endpoint_distance_km if endpoint_distance_km > 0 else np.nan,
            "mean_turn_angle_deg": float(np.mean(turns)) if turns else 0.0,
            "total_turn_angle_deg": float(np.sum(turns)) if turns else 0.0,
            "distinct_lines": int(len(set(line_names))),
            "line_sequence": " -> ".join(dict.fromkeys(line_names)),
            "line_changes": int(transitions),
            "transfer_count": int(len(transfer_edges)),
            "transfer_distance_m": float(sum(item["length_m"] for item in transfer_edges)),
            "transfer_basis": "|".join(sorted({item["transfer_basis"] for item in transfer_edges if item["transfer_basis"]})),
            "projection_quality_class": quality_class,
            "projection_quality_mix": "|".join(f"{name}:{count}" for name, count in sorted(quality_counts.items())),
            "projection_fallback_count": int(quality_counts.get("mode_fallback", 0)),
            "projection_distance_mean": float(np.mean(numeric_projection_distances)) if numeric_projection_distances else np.nan,
            "reference_count_mean": float(np.mean(numeric_reference_counts)) if numeric_reference_counts else np.nan,
            "route_density_z_mean": float(np.nanmean(route_density)) if np.isfinite(route_density).any() else np.nan,
            "route_density_z_sd": float(np.nanstd(route_density)) if np.isfinite(route_density).any() else np.nan,
            "route_mean_degree": float(np.mean([item.get("degree", 0.0) for item in node_values])),
            "route_max_degree": float(np.max([item.get("degree", 0.0) for item in node_values])),
            "route_mean_betweenness": float(np.mean([item.get("betweenness", 0.0) for item in node_values])),
            "route_max_betweenness": float(np.max([item.get("betweenness", 0.0) for item in node_values])),
            "route_mean_core_number": float(np.mean([item.get("core_number", 0.0) for item in node_values])),
            "route_mean_clustering": float(np.mean([item.get("clustering", 0.0) for item in node_values])),
            "articulation_node_count": int(sum(item.get("is_articulation", 0.0) for item in node_values)),
            "uses_articulation_node": bool(any(item.get("is_articulation", 0.0) for item in node_values)),
            "bridge_edge_count": int(sum(pair in bridge_pairs for pair in pairs)),
            "uses_bridge_edge": bool(any(pair in bridge_pairs for pair in pairs)),
            "mean_edge_betweenness": float(np.mean([edge_betweenness.get(pair, 0.0) for pair in pairs])),
            **{f"{column}_route_mean": float(np.nanmean([pd.to_numeric(pd.Series([node.get(column)]), errors="coerce").iloc[0] for node in route_nodes])) for column in density_columns},
        })
        route_edges[route_id] = mapped_edges
    feature_table = pd.DataFrame(route_records)
    feature_table["actual_length_band"] = pd.cut(
        feature_table["length_real_km"],
        bins=[0.0, 1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, np.inf],
        labels=["≤1 km", "1–5 km", "5–10 km", "10–15 km", "15–20 km", "20–30 km", "30–40 km", ">40 km"],
        include_lowest=True,
    ).astype("object")
    edge_frequency = Counter()
    for values in route_edges.values():
        edge_frequency.update({item["edge_id"] for item in values})
    frequency_by_route: dict[str, list[int]] = {}
    for route_id, values in route_edges.items():
        frequency_by_route[route_id] = [int(edge_frequency[item["edge_id"]]) for item in values]
    feature_table["mean_edge_route_frequency"] = feature_table["route_id"].map(lambda value: float(np.mean(frequency_by_route[value])))
    feature_table["max_edge_route_frequency"] = feature_table["route_id"].map(lambda value: float(np.max(frequency_by_route[value])))
    return feature_table, route_edges


def _load_all_predictions(outputs_dir: Path) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[str, dict[str, int]], dict[tuple[str, str], Path]]:
    routes: dict[tuple[str, str], pd.DataFrame] = {}
    counts: dict[str, dict[str, int]] = {}
    paths: dict[tuple[str, str], Path] = {}
    for phase, files in PHASE_FILES.items():
        for model, filename in files.items():
            path = outputs_dir / filename
            frame, count = _read_prediction_file(path)
            routes[(phase, model)] = frame
            counts[f"{phase}_{model}"] = count
            paths[(phase, model)] = path
    ref_key = ("P0", "GAT")
    ref = routes[ref_key]
    comparable = list(ROUTE_KEY) + ["target", "length_real_km"]
    for key, frame in routes.items():
        if not ref[comparable].reset_index(drop=True).equals(frame[comparable].reset_index(drop=True)):
            raise ValueError(f"La población/targets difieren entre {ref_key} y {key}.")
    return routes, counts, paths


def _build_predictions(
    routes: dict[tuple[str, str], pd.DataFrame],
    route_features: pd.DataFrame,
    route_edges: dict[str, list[dict[str, Any]]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    key_to_id = {
        tuple(str(value) for value in row[list(ROUTE_KEY)]): _route_id(tuple(str(value) for value in row[list(ROUTE_KEY)]))
        for _, row in routes[("P0", "GAT")].iterrows()
    }
    route_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    sums_audit = {"max_route_sum_prediction_error_s": 0.0, "max_route_sum_target_error_s": 0.0, "max_route_length_closure_error_m": float(route_features["length_closure_error_m"].max())}
    for (phase, model), frame in routes.items():
        for row in frame.itertuples(index=False):
            key = _route_key(row)
            route_id = key_to_id[key]
            hops = _parse_list(getattr(row, "hops"), "hops")
            predictions = [float(value) for value in _parse_list(getattr(row, "edge_predictions_s"), "edge_predictions_s")]
            targets = [float(value) for value in _parse_list(getattr(row, "edge_targets_s"), "edge_targets_s")]
            if len(predictions) != len(hops) - 1 or len(targets) != len(hops) - 1:
                raise ValueError(f"{phase}/{model}/{route_id}: el arreglo por arista no coincide con hops.")
            prediction_sum_error = abs(sum(predictions) - float(row.pred))
            target_sum_error = abs(sum(targets) - float(row.target))
            sums_audit["max_route_sum_prediction_error_s"] = max(sums_audit["max_route_sum_prediction_error_s"], prediction_sum_error)
            sums_audit["max_route_sum_target_error_s"] = max(sums_audit["max_route_sum_target_error_s"], target_sum_error)
            if prediction_sum_error > 0.05 or target_sum_error > 0.05:
                raise ValueError(f"{phase}/{model}/{route_id}: el total no coincide con la suma de aristas.")
            route_rows.append({
                "route_id": route_id,
                "phase": phase,
                "model": model,
                "target_s": float(row.target),
                "prediction_s": float(row.pred),
                "residual_s": float(row.pred) - float(row.target),
                "absolute_error_s": abs(float(row.pred) - float(row.target)),
                "absolute_error_per_km_s": abs(float(row.pred) - float(row.target)) / max(float(row.length_real_km), 1e-9),
                "relative_absolute_error_pct": abs(float(row.pred) - float(row.target)) / max(abs(float(row.target)), 1e-9) * 100.0,
                "length_real_km": float(row.length_real_km),
                "tol_prox": float(row.tol_prox),
            })
            for index, (edge, pred_edge, target_edge) in enumerate(zip(route_edges[route_id], predictions, targets)):
                edge_rows.append({
                    "route_id": route_id,
                    "phase": phase,
                    "model": model,
                    "edge_index": index,
                    "edge_id": edge["edge_id"],
                    "u": edge["u"],
                    "v": edge["v"],
                    "line": edge["line"],
                    "edge_type": edge["edge_type"],
                    "length_m": edge["length_m"],
                    "projection_quality": edge["projection_quality"],
                    "projection_distance": edge["projection_distance"],
                    "reference_count": edge["reference_count"],
                    "prediction_s": pred_edge,
                    "target_s": target_edge,
                    "residual_s": pred_edge - target_edge,
                    "absolute_error_s": abs(pred_edge - target_edge),
                })
    return pd.DataFrame(route_rows), pd.DataFrame(edge_rows), sums_audit


def _assign_tercile(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.notna()
    result = pd.Series("Sin dato", index=series.index, dtype="object")
    if valid.sum() < 3:
        return result
    ranks = values.loc[valid].rank(method="first")
    labels = pd.qcut(ranks, q=3, labels=CENTRALITY_TERCILES, duplicates="drop")
    result.loc[valid] = labels.astype(str)
    return result


def _build_strata(route_features: pd.DataFrame) -> pd.DataFrame:
    strata = route_features.copy()
    strata["transfer_exposure"] = np.where(strata["transfer_count"].gt(0), "Con transferencia", "Sin transferencia")
    strata["bridge_exposure"] = np.where(strata["uses_bridge_edge"], "Usa puente", "Sin puente")
    strata["articulation_exposure"] = np.where(strata["uses_articulation_node"], "Pasa por articulación", "Sin articulación")
    strata["centrality_tercile"] = _assign_tercile(strata["route_mean_betweenness"])
    strata["detour_tercile"] = _assign_tercile(strata["detour_ratio"])
    strata["density_tercile"] = _assign_tercile(strata["route_density_z_mean"])
    return strata


def _summarize_graph_strata(predictions: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    factor_columns = (
        "transfer_exposure", "bridge_exposure", "articulation_exposure",
        "centrality_tercile", "detour_tercile", "density_tercile", "projection_quality_class",
    )
    merged = predictions.merge(
        features[["route_id", "actual_length_band"] + list(factor_columns)],
        on="route_id", how="left", validate="many_to_one", suffixes=("", "_feature"),
    )
    rows: list[dict[str, Any]] = []
    for factor in factor_columns:
        for (model, phase, stratum, length_bin), group in merged.groupby(["model", "phase", factor, "actual_length_band"], dropna=False, sort=True):
            if len(group) < 5:
                continue
            rows.append({
                "factor": factor,
                "stratum": str(stratum),
                "actual_length_band": str(length_bin),
                "phase": phase,
                "model": model,
                "n_routes": int(group["route_id"].nunique()),
                "mean_length_km": float(group["length_real_km"].mean()),
                "mae_s": float(group["absolute_error_s"].mean()),
                "mae_per_km_s": float(group["absolute_error_per_km_s"].mean()),
                "mean_bias_s": float(group["residual_s"].mean()),
                "median_absolute_error_s": float(group["absolute_error_s"].median()),
                "within_10pct_pct": float(group["relative_absolute_error_pct"].le(10).mean() * 100.0),
            })
    summary = pd.DataFrame(rows)
    paired_rows: list[dict[str, Any]] = []
    errors = merged.pivot_table(index=["route_id", "model", "actual_length_band"], columns="phase", values="absolute_error_per_km_s", aggfunc="first")
    joined = features.set_index("route_id")
    for factor in factor_columns:
        for phase in ("P1", "P2", "P3"):
            if phase not in errors:
                continue
            local = errors.reset_index().merge(joined[[factor]], left_on="route_id", right_index=True, how="left")
            local = local.loc[local[phase].notna() & local["P0"].notna()].copy()
            local["paired_delta_error_per_km_s"] = local[phase] - local["P0"]
            for (model, length_bin, stratum), group in local.groupby(["model", "actual_length_band", factor], dropna=False, sort=True):
                if len(group) < 5:
                    continue
                values = group["paired_delta_error_per_km_s"].to_numpy(dtype=float)
                paired_rows.append({
                    "factor": factor,
                    "stratum": str(stratum),
                    "actual_length_band": str(length_bin),
                    "phase": phase,
                    "model": model,
                    "n_routes": int(len(group)),
                    "delta_mae_per_km_s_vs_p0": float(values.mean()),
                    "median_delta_per_km_s_vs_p0": float(np.median(values)),
                    "routes_improved_pct": float(np.mean(values < 0) * 100.0),
                })
    return summary, pd.DataFrame(paired_rows)


def _aggregate_edge_hotspots(edge_rows: pd.DataFrame, route_features: pd.DataFrame) -> pd.DataFrame:
    frequencies = route_features.set_index("route_id")
    rows = edge_rows.copy()
    rows["line_route_frequency"] = rows["route_id"].map(frequencies["mean_edge_route_frequency"])
    grouped = rows.groupby(["phase", "model", "edge_id", "u", "v", "line", "edge_type", "length_m", "projection_quality"], as_index=False).agg(
        route_occurrences=("route_id", "nunique"),
        mean_prediction_s=("prediction_s", "mean"),
        mean_target_s=("target_s", "mean"),
        mean_residual_s=("residual_s", "mean"),
        median_residual_s=("residual_s", "median"),
        mean_absolute_error_s=("absolute_error_s", "mean"),
        residual_sd_s=("residual_s", "std"),
        mean_route_frequency=("line_route_frequency", "mean"),
    )
    return grouped.fillna({"residual_sd_s": 0.0})


def _aggregate_prediction_edges(edge_rows: pd.DataFrame) -> tuple[dict[tuple[str, str], dict[str, dict[str, float]]], dict[str, dict[str, Any]]]:
    by_model: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    consistency: dict[str, dict[str, Any]] = {}
    for (phase, model), frame in edge_rows.groupby(["phase", "model"], sort=False):
        aggregate = frame.groupby("edge_id", as_index=False).agg(
            u=("u", "first"), v=("v", "first"), line=("line", "first"), edge_type=("edge_type", "first"),
            prediction_s=("prediction_s", "mean"), prediction_sd_s=("prediction_s", "std"),
            target_s=("target_s", "mean"), length_m=("length_m", "first"),
        )
        by_model[(phase, model)] = {str(row.edge_id): row._asdict() for row in aggregate.itertuples(index=False)}
        std = pd.to_numeric(aggregate["prediction_sd_s"], errors="coerce").fillna(0.0)
        consistency[f"{phase}_{model}"] = {
            "unique_edges_with_predictions": int(len(aggregate)),
            "max_within_edge_prediction_sd_s": float(std.max()) if len(std) else 0.0,
            "median_within_edge_prediction_sd_s": float(std.median()) if len(std) else 0.0,
        }
    return by_model, consistency


def _canonical_path(nodes: list[str]) -> tuple[str, ...]:
    path = tuple(str(node) for node in nodes)
    reverse = tuple(reversed(path))
    return min(path, reverse)


def _path_cost(graph: nx.Graph, nodes: list[str], weight: str) -> float:
    return float(sum(graph[u][v][weight] for u, v in zip(nodes, nodes[1:])))


def _path_summary(graph: nx.Graph, nodes: list[str]) -> tuple[float, float, int, str]:
    length_m = 0.0
    transfer_count = 0
    lines: list[str] = []
    for u, v in zip(nodes, nodes[1:]):
        data = graph[u][v]
        length_m += float(data.get("length_m", 0.0))
        if data.get("edge_type") == "transfer":
            transfer_count += 1
        elif str(data.get("line", "")) and str(data.get("line")) != "TRANSFER":
            lines.append(str(data["line"]))
    return length_m / 1000.0, float(length_m), transfer_count, " -> ".join(dict.fromkeys(lines))


def _build_route_choices(
    routes: dict[tuple[str, str], pd.DataFrame],
    edge_rows: pd.DataFrame,
    edge_lookup: dict[tuple[str, str], list[dict[str, Any]]],
    graph: nx.Graph,
    node_attrs: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    aggregated, consistency = _aggregate_prediction_edges(edge_rows)
    graph_pairs = {_canonical_pair(row["u"], row["v"]) for values in edge_lookup.values() for row in values}
    predicted_pairs_by_group: dict[str, set[tuple[str, str]]] = {}
    for (phase, model), values in aggregated.items():
        predicted_pairs_by_group[f"{phase}_{model}"] = {_canonical_pair(item["u"], item["v"]) for item in values.values()}
    coverage = {key: len(pairs.intersection(graph_pairs)) / max(len(graph_pairs), 1) for key, pairs in predicted_pairs_by_group.items()}
    routes_by_od: dict[tuple[str, str], set[str]] = {}
    reference = routes[("P0", "GAT")]
    for row in reference.itertuples(index=False):
        a, b = sorted((str(row.start_stop_id), str(row.end_stop_id)))
        routes_by_od.setdefault((a, b), set()).add(_route_id(_route_key(row)))

    all_records: list[dict[str, Any]] = []
    graph_mode: dict[str, Any] = {}
    p0_signatures: dict[tuple[str, str, str], tuple[str, ...]] = {}
    for (phase, model), edge_values in aggregated.items():
        key_name = f"{phase}_{model}"
        pred_graph = nx.Graph()
        pred_graph.add_nodes_from(graph.nodes())
        for value in edge_values.values():
            u, v = str(value["u"]), str(value["v"])
            pred_graph.add_edge(
                u, v,
                prediction_s=max(float(value["prediction_s"]), 1e-9),
                prediction_sd_s=float(value.get("prediction_sd_s") or 0.0),
                target_s=max(float(value["target_s"]), 1e-9),
                length_m=float(value["length_m"]),
                edge_type=str(value["edge_type"]),
                line=str(value["line"]),
                edge_id=str(value["edge_id"]),
            )
        has_all_edges = coverage.get(key_name, 0.0) >= 1.0 - 1e-12
        max_sd = consistency[key_name]["max_within_edge_prediction_sd_s"]
        can_use_prediction_graph = has_all_edges and max_sd <= 1e-3
        graph_mode[key_name] = {
            "edge_coverage_fraction": coverage.get(key_name, 0.0),
            "complete_edge_coverage": bool(has_all_edges),
            "within_edge_predictions_consistent": bool(max_sd <= 1e-3),
            "used_full_graph_shortest_path": bool(can_use_prediction_graph),
        }
        if not can_use_prediction_graph:
            frame = routes[(phase, model)]
            for row in frame.itertuples(index=False):
                route_id = _route_id(_route_key(row))
                nodes = _parse_list(getattr(row, "hops"), "hops")
                key = tuple(sorted((str(row.start_stop_id), str(row.end_stop_id))))
                alternatives = routes_by_od.get(key, set())
                length_m = float(getattr(row, "length_real_km")) * 1000.0
                all_records.append({
                    "phase": phase, "model": model, "route_id": route_id,
                    "origin": key[0], "destination": key[1], "candidate_count": len(alternatives),
                    "predicted_path_source": "rutas candidatas all_routes",
                    "predicted_path_nodes": json.dumps(nodes, ensure_ascii=False),
                    "predicted_time_s": float(row.pred), "projected_target_s": float(row.target),
                    "target_regret_s": np.nan, "length_km": float(getattr(row, "length_real_km")),
                    "transfer_count": np.nan, "line_sequence": str(getattr(row, "line")),
                    "matches_projected_target_fastest": np.nan,
                })
            continue

        # Dijkstra is applied to the complete undirected Lima graph using only
        # edge predictions recovered from all_routes; targets provide a
        # separate scenario-optimal reference, never an observed Lima optimum.
        origins = sorted({origin for origin, _destination in routes_by_od})
        predicted_paths: dict[str, dict[str, list[str]]] = {}
        target_paths: dict[str, dict[str, list[str]]] = {}
        for origin in origins:
            if origin not in pred_graph:
                continue
            predicted_paths[origin] = nx.single_source_dijkstra_path(pred_graph, origin, weight="prediction_s")
            target_paths[origin] = nx.single_source_dijkstra_path(pred_graph, origin, weight="target_s")
        for origin, destination in sorted(routes_by_od):
            if origin not in predicted_paths or destination not in pred_graph:
                continue
            pred_nodes = predicted_paths[origin].get(destination)
            target_nodes = target_paths.get(origin, {}).get(destination)
            if pred_nodes is None or target_nodes is None:
                continue
            pred_time = _path_cost(pred_graph, pred_nodes, "prediction_s")
            target_on_pred = _path_cost(pred_graph, pred_nodes, "target_s")
            target_time = _path_cost(pred_graph, target_nodes, "target_s")
            length_km, _length_m, transfer_count, line_sequence = _path_summary(pred_graph, pred_nodes)
            pred_signature = _canonical_path(pred_nodes)
            route_id = hashlib.sha1("\x1f".join(pred_signature).encode("utf-8")).hexdigest()[:16]
            record = {
                "phase": phase,
                "model": model,
                "route_id": route_id,
                "origin": origin,
                "destination": destination,
                "candidate_count": len(routes_by_od[(origin, destination)]),
                "predicted_path_source": "camino mínimo sobre aristas predichas all_routes",
                "predicted_path_nodes": json.dumps(pred_nodes, ensure_ascii=False),
                "predicted_time_s": pred_time,
                "projected_target_s": target_on_pred,
                "target_optimal_path_nodes": json.dumps(target_nodes, ensure_ascii=False),
                "target_optimal_time_s": target_time,
                "target_regret_s": target_on_pred - target_time,
                "length_km": length_km,
                "transfer_count": transfer_count,
                "line_sequence": line_sequence,
                "matches_projected_target_fastest": pred_signature == _canonical_path(target_nodes),
                "route_switch_from_p0": np.nan,
            }
            if phase == "P0":
                p0_signatures[(model, origin, destination)] = pred_signature
            else:
                old = p0_signatures.get((model, origin, destination))
                record["route_switch_from_p0"] = bool(old is not None and old != pred_signature)
            all_records.append(record)

    choices = pd.DataFrame(all_records)
    summary_rows: list[dict[str, Any]] = []
    if not choices.empty:
        for (phase, model), group in choices.groupby(["phase", "model"], sort=False):
            route_source = group["predicted_path_source"].iloc[0]
            usable = group["matches_projected_target_fastest"].notna()
            summary_rows.append({
                "phase": phase,
                "model": model,
                "route_source": route_source,
                "od_pairs": int(group[["origin", "destination"]].drop_duplicates().shape[0]),
                "od_pairs_with_multiple_candidates": int(group.loc[group["candidate_count"].gt(1), ["origin", "destination"]].drop_duplicates().shape[0]),
                "agreement_with_projected_target_fastest_pct": float(group.loc[usable, "matches_projected_target_fastest"].astype(bool).mean() * 100.0) if usable.any() else np.nan,
                "mean_projected_target_regret_s": float(group.loc[usable, "target_regret_s"].mean()) if usable.any() else np.nan,
                "median_projected_target_regret_s": float(group.loc[usable, "target_regret_s"].median()) if usable.any() else np.nan,
                "route_switch_from_p0_pct": float(group["route_switch_from_p0"].dropna().astype(bool).mean() * 100.0) if group["route_switch_from_p0"].notna().any() else np.nan,
                "mean_transfer_count": float(pd.to_numeric(group["transfer_count"], errors="coerce").mean()),
            })
    diagnostics = {
        "graph_edge_count": int(len(graph_pairs)),
        "graph_edge_coverage_fraction_by_phase_model": coverage,
        "prediction_consistency_by_phase_model": consistency,
        "route_choice_method_by_phase_model": graph_mode,
        "od_pair_count": int(len(routes_by_od)),
        "od_pair_count_with_multiple_all_routes_candidates": int(sum(len(values) > 1 for values in routes_by_od.values())),
    }
    return choices, pd.DataFrame(summary_rows), diagnostics


def _plot_topology(nodes: pd.DataFrame, edges: pd.DataFrame, graph: nx.Graph, node_metrics: dict[str, dict[str, float]], output: Path) -> None:
    coords = {str(row["GTFS Stop ID"]): (float(row["GTFS Longitude"]), float(row["GTFS Latitude"])) for _, row in nodes.iterrows()}
    fig, ax = plt.subplots(figsize=(10, 8))
    inline_segments = []
    transfer_segments = []
    for row in edges.to_dict("records"):
        first, second = str(row["u"]), str(row["v"])
        if first not in coords or second not in coords:
            continue
        segment = [coords[first], coords[second]]
        if str(row.get("edge_type")) == "transfer":
            transfer_segments.append(segment)
        else:
            inline_segments.append(segment)
    ax.add_collection(LineCollection(inline_segments, colors="#8293a6", linewidths=0.8, alpha=0.75, label="Tramos de línea"))
    ax.add_collection(LineCollection(transfer_segments, colors="#f58518", linewidths=1.8, linestyles="dashed", alpha=0.9, label="Transferencias"))
    xs = np.asarray([coords[node][0] for node in coords])
    ys = np.asarray([coords[node][1] for node in coords])
    values = np.asarray([node_metrics.get(node, {}).get("betweenness", 0.0) for node in coords])
    articulation = np.asarray([node_metrics.get(node, {}).get("is_articulation", 0.0) for node in coords])
    sizes = 15.0 + 350.0 * np.sqrt(values / max(float(values.max()), 1e-12))
    dots = ax.scatter(xs, ys, s=sizes, c=values, cmap="viridis", alpha=0.88, edgecolors=np.where(articulation > 0, "#d62728", "white"), linewidths=np.where(articulation > 0, 1.0, 0.25), zorder=3)
    if len(values):
        top_indices = np.argsort(values)[-min(4, len(values)):]
        name_col = "Station Name" if "Station Name" in nodes else None
        name_lookup = nodes.set_index(nodes["GTFS Stop ID"].astype(str))[name_col].to_dict() if name_col else {}
        label_offsets = ((7, 10), (7, -12), (-58, 9), (-58, -12))
        for rank, index in enumerate(top_indices):
            stop_id = list(coords)[int(index)]
            label = str(name_lookup.get(stop_id, stop_id))
            ax.annotate(
                label, (xs[index], ys[index]), fontsize=7,
                xytext=label_offsets[rank % len(label_offsets)], textcoords="offset points",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.75, "linewidth": 0.25},
            )
    fig.colorbar(dots, ax=ax, label="Betweenness ponderado de estación")
    ax.set_title("Red de Lima: estructura, transferencias y centralidad")
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_edge_residuals(nodes: pd.DataFrame, edge_hotspots: pd.DataFrame, output: Path) -> None:
    coords = {str(row["GTFS Stop ID"]): (float(row["GTFS Longitude"]), float(row["GTFS Latitude"])) for _, row in nodes.iterrows()}
    phases = ("P0", "P2")
    model = "GAT"
    subset = edge_hotspots[(edge_hotspots["model"] == model) & edge_hotspots["phase"].isin(phases)]
    vmax = float(np.nanquantile(np.abs(subset["mean_residual_s"].to_numpy(dtype=float)), 0.98)) if len(subset) else 1.0
    vmax = max(vmax, 1.0)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.7), sharex=True, sharey=True)
    for ax, phase in zip(axes, phases):
        local = subset[subset["phase"] == phase]
        segments, values, widths = [], [], []
        for row in local.to_dict("records"):
            if row["u"] in coords and row["v"] in coords:
                segments.append([coords[row["u"]], coords[row["v"]]])
                values.append(float(row["mean_residual_s"]))
                widths.append(0.7 + min(float(row["route_occurrences"]), 15.0) * 0.07)
        collection = LineCollection(segments, cmap="coolwarm", norm=norm, linewidths=widths, alpha=0.9)
        collection.set_array(np.asarray(values))
        ax.add_collection(collection)
        ax.autoscale()
        ax.set_title(f"{phase} · {model}")
        ax.set_xlabel("Longitud")
        ax.grid(alpha=0.15)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Latitud")
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.12, top=0.86, wspace=0.06)
    colorbar_ax = fig.add_axes([0.90, 0.18, 0.018, 0.62])
    fig.colorbar(collection, cax=colorbar_ax, label="Residuo medio por tramo (s)")
    fig.suptitle("Distribución espacial del residuo: P0 y P2 · GAT")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_graph_strata(delta_table: pd.DataFrame, output: Path) -> None:
    if delta_table.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.text(0.5, 0.5, "No hay estratos con suficientes rutas para graficar.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return
    selected = delta_table[
        delta_table["phase"].isin(("P1", "P2", "P3"))
        & delta_table["actual_length_band"].isin(("1–5 km", "5–10 km"))
    ].copy()
    # Transfer links are sub-kilometre connectors and have a different scale
    # from corridor routes; their results remain in the CSV for separate reading.
    preferred = ["bridge_exposure", "articulation_exposure", "centrality_tercile", "detour_tercile", "projection_quality_class", "density_tercile"]
    selected = selected[selected["factor"].isin(preferred)]
    factor_labels = {
        "bridge_exposure": "Uso de puente",
        "articulation_exposure": "Estación de articulación",
        "centrality_tercile": "Centralidad",
        "detour_tercile": "Desvío de la ruta",
        "projection_quality_class": "Calidad de proyección",
        "density_tercile": "Densidad del entorno",
    }
    selected["class_label"] = (
        selected["factor"].map(factor_labels) + " · " + selected["stratum"]
        + " · " + selected["actual_length_band"]
    )
    selected = selected.sort_values(["factor", "actual_length_band", "stratum", "model"])
    labels = list(dict.fromkeys(selected["class_label"].tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, 0.29 * len(labels))), sharey=True)
    for ax, model in zip(axes, MODELS):
        local = selected[selected["model"] == model]
        positions = {label: i for i, label in enumerate(labels)}
        for phase, offset in (("P1", -0.18), ("P2", 0.0), ("P3", 0.18)):
            part = local[local["phase"] == phase]
            y, x = [], []
            for row in part.itertuples(index=False):
                label = row.class_label
                if label in positions:
                    y.append(positions[label] + offset)
                    x.append(float(row.delta_mae_per_km_s_vs_p0))
            ax.scatter(x, y, label=phase, color=PHASE_COLORS[phase], s=25, alpha=0.9)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(model)
        ax.set_xlabel("Cambio pareado del error absoluto por km frente a P0 (s/km)")
        ax.grid(axis="x", alpha=0.22)
        ax.legend(title="Prueba")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("Cambio del error por perfil estructural y longitud real; valores negativos indican mejora frente a P0")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_route_choices(summary: pd.DataFrame, diagnostics: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    if summary.empty or summary["agreement_with_projected_target_fastest_pct"].isna().all():
        modes = diagnostics.get("route_choice_method_by_phase_model", {})
        completeness = all(value.get("used_full_graph_shortest_path", False) for value in modes.values())
        message = (
            "No se generó una comparación de caminos completos sobre el grafo.\n"
            "La cobertura o la consistencia por arista no permite tratar\n"
            "los all_routes como pesos globales."
            if not completeness else
            "La tabla no contiene pares origen–destino comparables."
        )
        for ax in axes:
            ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
            ax.axis("off")
    else:
        x = np.arange(len(PHASES))
        width = 0.34
        for offset, model in ((-width / 2, "GAT"), (width / 2, "GATv2")):
            part = summary[summary["model"] == model].set_index("phase").reindex(PHASES)
            axes[0].bar(x + offset, part["agreement_with_projected_target_fastest_pct"], width=width, label=model, color=MODEL_COLORS[model])
            axes[1].bar(x + offset, part["route_switch_from_p0_pct"], width=width, label=model, color=MODEL_COLORS[model])
        axes[0].set_ylabel("Coincidencia con camino mínimo de la etiqueta proyectada (%)")
        axes[0].set_title("Acuerdo de ruta dentro de la red disponible")
        axes[1].set_ylabel("Pares OD cuya ruta cambia frente a P0 (%)")
        axes[1].set_title("Estabilidad de elección entre pruebas")
        for ax in axes:
            ax.set_xticks(x, PHASES)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.22)
            ax.legend()
        axes[0].set_xlabel("Prueba")
        axes[1].set_xlabel("Prueba")
        axes[1].set_ylim(0, 1.0)
    fig.suptitle("Selección de caminos a partir de costos por arista recuperados de all_routes")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _findings(features: pd.DataFrame, deltas: pd.DataFrame, choices: pd.DataFrame, choice_summary: pd.DataFrame, graph: nx.Graph) -> dict[str, Any]:
    findings: dict[str, Any] = {
        "interpretation_scope": "Predicciones congeladas frente a etiquetas temporales proyectadas; los resultados describen sensibilidad de escenario, no exactitud operacional de Lima.",
        "network": {
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "connected_components": int(nx.number_connected_components(graph)) if graph.number_of_nodes() else 0,
        "articulation_nodes": int(graph.graph.get("articulation_node_count", 0)),
            "routes_with_transfers": int(features["transfer_count"].gt(0).sum()),
            "routes_using_bridge_edges": int(features["uses_bridge_edge"].sum()),
            "routes_using_articulation_nodes": int(features["uses_articulation_node"].sum()),
        },
        "p2_paired_graph_strata": {},
        "route_choice": {
            "od_pairs_with_multiple_all_routes_candidates": int(pd.to_numeric(choice_summary.get("od_pairs_with_multiple_candidates", pd.Series(dtype=float)), errors="coerce").max()) if len(choice_summary) and pd.notna(pd.to_numeric(choice_summary.get("od_pairs_with_multiple_candidates", pd.Series(dtype=float)), errors="coerce").max()) else 0,
            "summary_available": bool(not choice_summary.empty),
            "uses_full_graph_paths": bool(choices.get("predicted_path_source", pd.Series(dtype=str)).astype(str).str.contains("camino mínimo").any()) if len(choices) else False,
        },
    }
    if not deltas.empty:
        p2 = deltas[deltas["phase"].eq("P2")]
        for model, group in p2.groupby("model"):
            findings["p2_paired_graph_strata"][model] = {
                "strata_with_lower_error_per_km_than_p0": int(group["delta_mae_per_km_s_vs_p0"].lt(0).sum()),
                "strata_reported": int(len(group)),
                "interpretation": "Contraste pareado descriptivo; los grupos no son independientes y no permite atribución causal.",
            }
    return findings


def _safe_json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def generate_graph_pattern_report(
    outputs_dir: Path = Path("src/outputs"),
    lima_graph_dir: Path = Path("src/data/processedLima"),
    report_dir: Path | None = None,
) -> ReportPaths:
    outputs_dir = Path(outputs_dir)
    lima_graph_dir = Path(lima_graph_dir)
    output_dir = Path(report_dir) if report_dir is not None else outputs_dir / "lima" / "graph_patterns"
    output_dir.mkdir(parents=True, exist_ok=True)
    routes, row_counts, source_paths = _load_all_predictions(outputs_dir)
    nodes_path, edges_path = lima_graph_dir / "nodes.csv", lima_graph_dir / "edges.csv"
    nodes, edges, node_attrs, edge_lookup, graph, node_metrics = _load_graph(nodes_path, edges_path)
    density_columns = [column for column in nodes.columns if column.casefold().startswith("density")]
    graph.graph["articulation_node_count"] = int(sum(value["is_articulation"] for value in node_metrics.values()))
    reference = routes[("P0", "GAT")]
    features, route_edges = _route_features(reference, node_attrs, edge_lookup, graph, node_metrics, density_columns)
    predictions, edge_rows, sum_audit = _build_predictions(routes, features, route_edges)
    features = _build_strata(features)
    graph_strata, phase_deltas = _summarize_graph_strata(predictions, features)
    edge_hotspots = _aggregate_edge_hotspots(edge_rows, features)
    route_choices, route_choice_summary, choice_audit = _build_route_choices(routes, edge_rows, edge_lookup, graph, node_attrs)

    paths = ReportPaths(
        output_dir=output_dir,
        route_features=output_dir / "route_graph_features.csv",
        route_predictions=output_dir / "route_predictions_by_phase.csv",
        edge_observations=output_dir / "route_edge_predictions.csv",
        edge_hotspots=output_dir / "edge_error_hotspots.csv",
        graph_strata=output_dir / "performance_by_graph_stratum.csv",
        phase_deltas=output_dir / "paired_phase_deltas_by_graph_stratum.csv",
        route_choices=output_dir / "predicted_route_choices.csv",
        route_choice_summary=output_dir / "route_choice_summary.csv",
        audit=output_dir / "graph_pattern_audit.json",
        topology_figure=output_dir / "graph_topology_centrality.png",
        edge_residual_figure=output_dir / "edge_residual_hotspots_p0_p2.png",
        graph_strata_figure=output_dir / "phase_effects_by_graph_stratum.png",
        route_choice_figure=output_dir / "route_choice_stability.png",
    )
    features.to_csv(paths.route_features, index=False, float_format="%.6f")
    predictions.to_csv(paths.route_predictions, index=False, float_format="%.6f")
    edge_rows.to_csv(paths.edge_observations, index=False, float_format="%.6f")
    edge_hotspots.to_csv(paths.edge_hotspots, index=False, float_format="%.6f")
    graph_strata.to_csv(paths.graph_strata, index=False, float_format="%.6f")
    phase_deltas.to_csv(paths.phase_deltas, index=False, float_format="%.6f")
    route_choices.to_csv(paths.route_choices, index=False, float_format="%.6f")
    route_choice_summary.to_csv(paths.route_choice_summary, index=False, float_format="%.6f")
    _plot_topology(nodes, edges, graph, node_metrics, paths.topology_figure)
    _plot_edge_residuals(nodes, edge_hotspots, paths.edge_residual_figure)
    _plot_graph_strata(phase_deltas, paths.graph_strata_figure)
    _plot_route_choices(route_choice_summary, choice_audit, paths.route_choice_figure)

    findings = _findings(features, phase_deltas, route_choices, route_choice_summary, graph)
    input_paths = {f"{phase}_{model}": str(path) for (phase, model), path in source_paths.items()}
    input_paths.update({"lima_nodes": str(nodes_path), "lima_edges": str(edges_path)})
    audit = {
        "mode": "read_only_graph_pattern_report_from_frozen_all_routes",
        "inputs": input_paths,
        "input_sha256": {name: _sha256(Path(path)) for name, path in input_paths.items()},
        "route_key": list(ROUTE_KEY),
        "route_alignment_checked": True,
        "prediction_and_target_sums_checked": True,
        "route_population": int(len(reference)),
        "route_rows_by_phase_model": row_counts,
        "route_edge_length_closure_max_m": sum_audit["max_route_length_closure_error_m"],
        "route_sum_checks": sum_audit,
        "network": {
            "node_count": int(graph.number_of_nodes()),
            "edge_count": int(graph.number_of_edges()),
            "connected_components": int(nx.number_connected_components(graph)) if graph.number_of_nodes() else 0,
            "articulation_nodes": int(graph.graph["articulation_node_count"]),
            "bridge_edges": int(len(graph.graph.get("bridge_pairs", set()))),
            "transfer_edges": int(edges["edge_type"].astype(str).eq("transfer").sum()),
            "transfer_bases": {str(key): int(value) for key, value in edges.loc[edges["edge_type"].astype(str).eq("transfer"), "transfer_basis"].fillna("unknown").value_counts().items()} if "transfer_basis" in edges else {},
        },
        "density_columns": density_columns,
        "geometry_caveat": "Las aristas actuales conectan coordenadas de estaciones; los giros y el desvío describen la secuencia entre estaciones, no la curvatura física del corredor entre ellas.",
        "curve_type_caveat": "No se usa curve_type como descriptor morfológico porque la metodología documenta que sus códigos actuales son asignaciones experimentales.",
        "route_choice": choice_audit,
        "interpretation_caveat": "Los objetivos de Lima son proyectados. Errores por ruta/tramo describen ajuste a ese escenario; rutas repetidas comparten aristas y no son observaciones independientes.",
        "findings": findings,
    }
    _safe_json_write(paths.audit, audit)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--lima-graph-dir", type=Path, default=Path("src/data/processedLima"))
    parser.add_argument("--report-dir", type=Path, default=None)
    args = parser.parse_args()
    report = generate_graph_pattern_report(args.outputs_dir, args.lima_graph_dir, args.report_dir)
    for name, path in report.__dict__.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
