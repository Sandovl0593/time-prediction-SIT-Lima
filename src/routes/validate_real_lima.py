"""Validate stopwatch observations in validLima against P0--P3 predictions.

The manual transcription is the source of observed times. Route totals are
compared directly. When the number of stopwatch laps differs from the graph's
station-to-station edge count, edge splits are estimated by distance
interpolation and are kept separate from direct observations.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "src" / "data" / "validLima"
NODES_CSV = REPO / "src" / "data" / "processedLima" / "nodes.csv"
EDGES_CSV = REPO / "src" / "data" / "processedLima" / "edges.csv"
OUTPUT = REPO / "src" / "outputs" / "lima" / "real_validation"
TRANSCRIPTION = DATA / "transcription.txt"

PHASES = ("P0", "P1", "P2", "P3")
MODELS = ("GAT", "GATv2")
ROUNDING_TOLERANCE_S = 0.03
COLORS = {"GAT": "#3478a8", "GATv2": "#df645e"}

STATION_ALIASES = {
    "villaelsalvador": "villa el salvador",
    "bayovar": "bayovar",
    "jorgechavez": "jorge chavez",
    "ayacucho": "ayacucho",
    "tacna": "tacna",
    "flores": "plaza de flores",
    "matellini": "matellini",
    "castilla": "ramon castilla",
    "naranjal": "naranjal",
    "chimpu": "chimpu ocllo",
    "central": "estacion central",
    "palma": "ricardo palma",
    "balta": "balta",
    "bulevar": "bulevar",
}
SHORT_STATION_NAMES = {
    "Villa El Salvador": "VES",
    "Jorge Chávez": "J. Chávez",
    "Plaza de Flores": "Flores",
    "Ramón Castilla": "Castilla",
    "Chimpu Ocllo": "Chimpu",
    "Estación Central": "Central",
    "Ricardo Palma": "R. Palma",
}


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def parse_clock(value: str) -> float:
    match = re.fullmatch(r"(\d+):(\d{2})\.(\d{2})", value.strip())
    if not match:
        raise ValueError(f"Invalid stopwatch time: {value!r}")
    minutes, seconds, hundredths = map(int, match.groups())
    return minutes * 60 + seconds + hundredths / 100


def format_clock(seconds: float) -> str:
    hundredths = round(seconds * 100)
    minutes, remainder = divmod(hundredths, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"


def parse_filename(filename: str) -> dict[str, Any]:
    parts = Path(filename).stem.split("_")
    if parts and parts[-1].isdigit():
        parts.pop()  # The trailing "1" is an image suffix, not a route field.
    row_range = None
    if parts and re.fullmatch(r"\d+-\d+", parts[-1]):
        lo, hi = map(int, parts.pop().split("-"))
        row_range = (lo, hi)
    variant = None
    if parts and parts[-1] in {"L1", "A", "B", "C"}:
        variant = parts.pop()
    if len(parts) != 2:
        raise ValueError(f"Could not read route endpoints from {filename!r}")
    line = "L1" if variant == "L1" else "BRT"
    service = variant if variant else "sin_codigo"
    return {
        "filename": filename,
        "start_label": parts[0],
        "end_label": parts[1],
        "line": line,
        "service_variant": service,
        "row_range_min": row_range[0] if row_range else "",
        "row_range_max": row_range[1] if row_range else "",
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_station_data() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    nodes_by_name: dict[tuple[str, str], dict[str, Any]] = {}
    line_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(NODES_CSV):
        line = row["Line"]
        if line not in {"BRT", "L1"}:
            continue
        node = {
            "stop_id": row["GTFS Stop ID"],
            "station": row["Station Name"],
            "line": line,
            "sequence": int(row["Stop Sequence"]),
        }
        nodes_by_name[(line, normalize(row["Station Name"]))] = node
        line_nodes[line].append(node)
    for nodes in line_nodes.values():
        nodes.sort(key=lambda row: row["sequence"])
    return nodes_by_name, line_nodes


def resolve_station(label: str, line: str, nodes_by_name: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    alias = STATION_ALIASES.get(normalize(label))
    if not alias:
        raise ValueError(f"No station alias for filename label {label!r}")
    key = (line, normalize(alias))
    if key not in nodes_by_name:
        raise ValueError(f"Station {label!r} does not resolve to a {line} graph node")
    return nodes_by_name[key]


def prediction_files() -> dict[tuple[str, str], Path]:
    files: dict[tuple[str, str], Path] = {}
    for phase in PHASES:
        for model, suffix in (("GAT", "gat"), ("GATv2", "gatv2")):
            name = f"all_routes_{suffix}.csv" if phase == "P0" else f"{phase.lower()}_all_routes_{suffix}.csv"
            files[(phase, model)] = REPO / "src" / "outputs" / name
    return files


def edge_key(line: str, a: str, b: str) -> tuple[str, str, str]:
    lo, hi = sorted((a, b))
    return line, lo, hi


def load_graph_edges() -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str], list[float]]]:
    graph_edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    prediction_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in read_csv(EDGES_CSV):
        if row["transfer"].casefold() == "true" or row["edge_type"] != "in_line":
            continue
        key = edge_key(row["line"], row["u"], row["v"])
        graph_edges[key] = {
            "length_m": float(row["length_m"]),
            "station_u": row["u"],
            "station_v": row["v"],
        }
    for (phase, model), path in prediction_files().items():
        if not path.exists():
            raise FileNotFoundError(path)
        for row in read_csv(path):
            hops = json.loads(row["hops"])
            values = json.loads(row["edge_predictions_s"])
            if len(values) != len(hops) - 1:
                continue
            for a, b, value in zip(hops, hops[1:], values):
                prediction_values[(f"{phase}:{model}", *edge_key(row["line"], a, b))].append(float(value))
    return graph_edges, prediction_values


def interpolate(x: float, points: list[tuple[float, float]]) -> float:
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    path = r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def draw_route_mape(rows: list[dict[str, Any]], destination: Path) -> None:
    width, height = 2000, 960
    route_ids = list(dict.fromkeys(row["route_id"] for row in rows))
    route_labels = {row["route_id"]: row["route_label_short"] for row in rows}
    left, right, top, bottom = 390, width - 90, 118, height - 115
    max_value = max(float(row["ape_pct"]) for row in rows)
    x_max = max(40, math.ceil(max_value / 40) * 40)
    step = max(10, x_max // 4)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for phase in PHASES:
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (width // 2, 22),
            f"Error porcentual absoluto (APE, %) · prueba {phase}",
            font=font(28, True), fill="#222", anchor="mt",
        )
        chart_width = right - left
        for tick in range(0, x_max + 1, step):
            x = left + tick / x_max * chart_width
            draw.line((x, top, x, bottom), fill="#e5e5e5", width=1)
            draw.text((x, bottom + 12), str(tick), font=font(15), fill="#555", anchor="mt")
        row_height = (bottom - top) / len(route_ids)
        phase_rows = {
            (row["route_id"], row["model"]): float(row["ape_pct"])
            for row in rows if row["phase"] == phase
        }
        for index, route_id in enumerate(route_ids):
            center = top + (index + 0.5) * row_height
            draw.text(
                (left - 18, center), route_labels[route_id],
                font=font(17), fill="#333", anchor="rm",
            )
            for offset, model in ((-9, "GAT"), (9, "GATv2")):
                value = phase_rows.get((route_id, model))
                if value is None:
                    continue
                bar_right = left + value / x_max * chart_width
                y = center + offset
                draw.rectangle((left, y - 6, bar_right, y + 6), fill=COLORS[model])
        draw.line((left, top, left, bottom), fill="#444", width=2)
        draw.line((left, bottom, right, bottom), fill="#444", width=2)
        draw.text(
            ((left + right) // 2, height - 48),
            "Recorridos cronometrados", font=font(18), fill="#333", anchor="mt",
        )
        legend_x, legend_y = width // 2 - 125, height - 18
        for model in MODELS:
            draw.rectangle(
                (legend_x, legend_y - 7, legend_x + 18, legend_y + 7),
                fill=COLORS[model],
            )
            draw.text(
                (legend_x + 27, legend_y), model,
                font=font(15), fill="#222", anchor="lm",
            )
            legend_x += 140
        image.save(destination.with_name(f"{destination.stem}_{phase.lower()}{destination.suffix}"))


def draw_prediction_scatter(rows: list[dict[str, Any]], destination: Path) -> None:
    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2, 18), "Tiempo real observado y tiempo predicho por configuración", font=font(25, True), fill="#222", anchor="mt")
    max_minutes = math.ceil(max(max(float(r["observed_s"]), float(r["predicted_s"])) for r in rows) / 600) * 10
    left_margin, right_margin, top, bottom = 62, 30, 52, 62
    gap_x, gap_y = 55, 45
    panel_w = (width - left_margin - right_margin - gap_x) / 2
    panel_h = (height - top - bottom - gap_y) / 2
    for index, phase in enumerate(PHASES):
        row_i, col_i = divmod(index, 2)
        x0 = left_margin + col_i * (panel_w + gap_x)
        y0 = top + row_i * (panel_h + gap_y)
        left, top_y = x0 + 56, y0 + 35
        right, bottom_y = x0 + panel_w - 20, y0 + panel_h - 42
        draw.text((x0 + panel_w / 2, y0 + 8), phase, font=font(18, True), fill="#222", anchor="mt")
        for tick in range(0, max_minutes + 1, 10):
            px = left + tick / max_minutes * (right - left)
            py = bottom_y - tick / max_minutes * (bottom_y - top_y)
            draw.line((px, top_y, px, bottom_y), fill="#e6e6e6")
            draw.line((left, py, right, py), fill="#e6e6e6")
            draw.text((px, bottom_y + 7), str(tick), font=font(9), fill="#555", anchor="mt")
            draw.text((left - 7, py), str(tick), font=font(9), fill="#555", anchor="rm")
        draw.line((left, bottom_y, right, top_y), fill="#666", width=2)
        for model in MODELS:
            for r in rows:
                if r["phase"] != phase or r["model"] != model:
                    continue
                px = left + float(r["observed_s"]) / 60 / max_minutes * (right - left)
                py = bottom_y - float(r["predicted_s"]) / 60 / max_minutes * (bottom_y - top_y)
                radius = 5
                draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=COLORS[model], outline="white", width=1)
        draw.text(((left + right) / 2, bottom_y + 27), "Real (min)", font=font(11), fill="#333", anchor="mt")
        draw.text((x0 + 10, (top_y + bottom_y) / 2), "Predicho (min)", font=font(11), fill="#333", anchor="mm")
        draw.text((right - 2, top_y + 5), "Diagonal: predicción = observado", font=font(9), fill="#444", anchor="rt")
    x, y = width // 2 - 92, height - 19
    for model in MODELS:
        draw.ellipse((x, y - 6, x + 12, y + 6), fill=COLORS[model])
        draw.text((x + 19, y), model, font=font(12), fill="#222", anchor="lm")
        x += 120
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def draw_direct_edge_metrics(rows: list[dict[str, Any]], destination: Path) -> None:
    width, height = 1450, 560
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2, 18), "MAE (s) de las mediciones asignadas directamente a aristas", font=font(24, True), fill="#222", anchor="mt")
    modes = ("BRT", "L1")
    gap, left_margin, right_margin = 55, 75, 35
    panel_w = (width - left_margin - right_margin - gap) / 2
    top, bottom = 68, height - 88
    maximum = max(float(row["mae_s"]) for row in rows)
    y_max = math.ceil(maximum / 10) * 10
    for index, mode in enumerate(modes):
        x0 = left_margin + index * (panel_w + gap)
        left, right = x0 + 48, x0 + panel_w - 12
        chart_top, chart_bottom = top + 24, bottom
        local = [row for row in rows if row["mode"] == mode]
        n_edges = int(local[0]["n_observations"])
        draw.text(((left + right) / 2, top), f"{mode} · {n_edges} observaciones directas", font=font(17, True), fill="#222", anchor="mt")
        for tick in range(0, y_max + 1, 10):
            py = chart_bottom - tick / y_max * (chart_bottom - chart_top)
            draw.line((left, py, right, py), fill="#e5e5e5")
            draw.text((left - 8, py), str(tick), font=font(10), fill="#555", anchor="rm")
        group_w = (right - left) / len(PHASES)
        bar_w = min(27, group_w * 0.28)
        for phase_index, phase in enumerate(PHASES):
            center = left + (phase_index + 0.5) * group_w
            draw.text((center, chart_bottom + 7), phase, font=font(12), fill="#333", anchor="mt")
            for offset, model in ((-bar_w * 0.6, "GAT"), (bar_w * 0.6, "GATv2")):
                row = next(row for row in local if row["phase"] == phase and row["model"] == model)
                value = float(row["mae_s"])
                py = chart_bottom - value / y_max * (chart_bottom - chart_top)
                draw.rectangle((center + offset - bar_w / 2, py, center + offset + bar_w / 2, chart_bottom), fill=COLORS[model])
        draw.line((left, chart_top, left, chart_bottom), fill="#444")
        draw.line((left, chart_bottom, right, chart_bottom), fill="#444")
    x, y = width // 2 - 92, height - 19
    for model in MODELS:
        draw.rectangle((x, y - 7, x + 16, y + 7), fill=COLORS[model])
        draw.text((x + 23, y), model, font=font(12), fill="#222", anchor="lm")
        x += 120
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def summarize(rows: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    result = []
    for group_key, group in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        errors = [float(row["signed_error_s"]) for row in group]
        absolute = [abs(value) for value in errors]
        ape = [float(row["ape_pct"]) for row in group]
        result.append({
            **dict(zip(group_fields, group_key)),
            "n_observations": len(group),
            "mae_s": statistics.mean(absolute),
            "rmse_s": math.sqrt(statistics.mean(value * value for value in errors)),
            "mape_pct": statistics.mean(ape),
            "median_ape_pct": statistics.median(ape),
            "mean_bias_pred_minus_real_s": statistics.mean(errors),
            "n_direct_mapped": sum(row.get("mapping_method") == "direct_1_lap_per_graph_edge" for row in group),
            "n_estimated_mapped": sum(row.get("mapping_method") != "direct_1_lap_per_graph_edge" for row in group),
        })
    return result


def run() -> dict[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    nodes_by_name, line_nodes = load_station_data()
    graph_edges, prediction_values = load_graph_edges()

    transcribed_rows: list[dict[str, Any]] = []
    route_records: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    images_in_transcript: set[str] = set()
    for raw_order, line_text in enumerate(TRANSCRIPTION.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line_text or line_text.startswith("#"):
            continue
        fields = line_text.split("|")
        if len(fields) != 4:
            raise ValueError(f"Malformed transcription line {raw_order}: {line_text!r}")
        filename, position_text, elapsed_text, lap_text = fields
        metadata = parse_filename(filename)
        start_node = resolve_station(metadata["start_label"], metadata["line"], nodes_by_name)
        end_node = resolve_station(metadata["end_label"], metadata["line"], nodes_by_name)
        route_id = f"{metadata['line']}:{start_node['stop_id']}>{end_node['stop_id']}:{metadata['service_variant']}"
        group_key = (metadata["line"], metadata["service_variant"], start_node["stop_id"], end_node["stop_id"])
        record = {
            **metadata,
            "route_id": route_id,
            "start_stop_id": start_node["stop_id"],
            "end_stop_id": end_node["stop_id"],
            "start_station": start_node["station"],
            "end_station": end_node["station"],
            "position": int(position_text),
            "elapsed_s": parse_clock(elapsed_text),
            "lap_s": parse_clock(lap_text),
            "elapsed_raw": elapsed_text,
            "lap_raw": lap_text,
            "raw_order": raw_order,
            "source_image": filename,
        }
        transcribed_rows.append(record)
        route_records[group_key].append(record)
        images_in_transcript.add(filename)

    image_files = {p.name for p in DATA.iterdir() if p.suffix.casefold() in {".jpg", ".jpeg", ".png"}}
    graph_routes: dict[str, dict[str, Any]] = {}
    image_audit: dict[str, dict[str, Any]] = defaultdict(lambda: {"rows": 0, "positions": []})
    for row in transcribed_rows:
        image_audit[row["source_image"]]["rows"] += 1
        image_audit[row["source_image"]]["positions"].append(row["position"])

    normalized_laps: list[dict[str, Any]] = []
    route_paths: dict[str, dict[str, Any]] = {}
    lap_checks: list[dict[str, Any]] = []
    duplicate_conflicts = []
    missing_positions = []
    for group_key, source_rows in route_records.items():
        line, variant, start_id, end_id = group_key
        source_rows.sort(key=lambda row: (row["position"], row["raw_order"]))
        route_id = source_rows[0]["route_id"]
        line_order = line_nodes[line]
        start_index = next(i for i, node in enumerate(line_order) if node["stop_id"] == start_id)
        end_index = next(i for i, node in enumerate(line_order) if node["stop_id"] == end_id)
        step = 1 if end_index > start_index else -1
        path_nodes = [line_order[index] for index in range(start_index, end_index + step, step)]
        if len(path_nodes) < 2:
            raise ValueError(f"Route has no traversed edges: {route_id}")
        path_edges = []
        for a, b in zip(path_nodes, path_nodes[1:]):
            key = edge_key(line, a["stop_id"], b["stop_id"])
            if key not in graph_edges:
                raise ValueError(f"Missing graph edge for {line} {a['station']} -> {b['station']}")
            edge = graph_edges[key]
            path_edges.append({
                "from_stop_id": a["stop_id"],
                "to_stop_id": b["stop_id"],
                "from_station": a["station"],
                "to_station": b["station"],
                "length_m": edge["length_m"],
                "edge_key": key,
            })
        route_distance_m = sum(edge["length_m"] for edge in path_edges)

        by_position: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in source_rows:
            by_position[row["position"]].append(row)
        max_position = max(by_position)
        cumulative_points: list[tuple[float, float]] = [(0.0, 0.0)]
        row_values: dict[int, dict[str, Any]] = {}
        for position in range(1, max_position + 1):
            candidates = by_position.get(position, [])
            estimated = False
            if candidates:
                elapsed_values = [r["elapsed_s"] for r in candidates]
                lap_values = [r["lap_s"] for r in candidates]
                elapsed = statistics.median(elapsed_values)
                lap = statistics.median(lap_values)
                if max(elapsed_values) - min(elapsed_values) > ROUNDING_TOLERANCE_S or max(lap_values) - min(lap_values) > ROUNDING_TOLERANCE_S:
                    estimated = True
                    duplicate_conflicts.append({
                        "route_id": route_id,
                        "position": position,
                        "elapsed_values_s": elapsed_values,
                        "lap_values_s": lap_values,
                        "resolution": "median of overlapping screenshots",
                    })
            else:
                estimated = True
                missing_positions.append({"route_id": route_id, "position": position, "resolution": "interpolated cumulative time by position"})
                lower = max((p for p in row_values if p < position), default=0)
                upper = min((p for p in by_position if p > position), default=max_position + 1)
                if upper <= max_position:
                    upper_elapsed = statistics.median(r["elapsed_s"] for r in by_position[upper])
                else:
                    upper_elapsed = row_values[lower]["elapsed_s"]
                lower_elapsed = row_values[lower]["elapsed_s"] if lower else 0.0
                elapsed = lower_elapsed + (upper_elapsed - lower_elapsed) * (position - lower) / (upper - lower)
                lap = elapsed - lower_elapsed
            previous_elapsed = row_values[position - 1]["elapsed_s"] if position > 1 else 0.0
            cumulative_lap = elapsed - previous_elapsed
            check_diff = lap - cumulative_lap
            if candidates and abs(check_diff) > ROUNDING_TOLERANCE_S:
                lap_checks.append({
                    "route_id": route_id,
                    "position": position,
                    "elapsed_s": elapsed,
                    "transcribed_lap_s": lap,
                    "cumulative_difference_s": cumulative_lap,
                    "discrepancy_s": check_diff,
                    "resolution": "use elapsed-time difference for edge allocation; preserve raw lap in CSV",
                })
            analysis_lap = lap if abs(check_diff) <= ROUNDING_TOLERANCE_S else cumulative_lap
            if analysis_lap <= 0:
                analysis_lap = max(cumulative_lap, 0.01)
                estimated = True
            row_values[position] = {
                "elapsed_s": elapsed,
                "lap_s": lap,
                "analysis_lap_s": analysis_lap,
                "estimated": estimated,
                "check_diff_s": check_diff,
                "source_rows": candidates,
            }
            cumulative_points.append((float(position), elapsed))

        lap_count = max_position
        edge_count = len(path_edges)
        direct = lap_count == edge_count and not missing_positions and not any(
            issue["route_id"] == route_id for issue in duplicate_conflicts
        ) and not any(
            issue["route_id"] == route_id for issue in lap_checks
        )
        method = "direct_1_lap_per_graph_edge" if direct else "estimated_distance_interpolation"
        route_total_s = row_values[max_position]["elapsed_s"]
        sum_analysis_laps_s = sum(row_values[i]["analysis_lap_s"] for i in range(1, max_position + 1))
        route_distance_km = route_distance_m / 1000

        if direct:
            edge_observed = [row_values[i]["analysis_lap_s"] for i in range(1, edge_count + 1)]
        else:
            # Stopwatch positions have no internal station labels on these trips.
            # Treat their cumulative marks as route-progress samples and estimate
            # station boundary times by interpolating over graph distance.
            elapsed_progress = [(0.0, 0.0)] + [
                (i / lap_count, row_values[i]["elapsed_s"]) for i in range(1, lap_count + 1)
            ]
            boundaries = [0.0]
            dist = 0.0
            for edge in path_edges:
                dist += edge["length_m"]
                boundaries.append(dist / route_distance_m)
            station_times = [interpolate(progress, elapsed_progress) for progress in boundaries]
            edge_observed = [max(station_times[i + 1] - station_times[i], 0.01) for i in range(edge_count)]

        path_predictions: dict[tuple[str, str], float] = {}
        prediction_sources = {}
        for phase in PHASES:
            for model in MODELS:
                key_name = f"{phase}:{model}"
                edge_times = []
                for edge in path_edges:
                    key = (key_name, *edge["edge_key"])
                    values = prediction_values.get(key, [])
                    if not values:
                        raise ValueError(f"No {key_name} prediction for {edge['from_stop_id']}--{edge['to_stop_id']}")
                    edge_times.append(statistics.mean(values))
                path_predictions[(phase, model)] = sum(edge_times)
                prediction_sources[key_name] = edge_times
        graph_routes[route_id] = {
            "route_id": route_id,
            "line": line,
            "service_variant": variant,
            "start_stop_id": start_id,
            "end_stop_id": end_id,
            "start_station": path_nodes[0]["station"],
            "end_station": path_nodes[-1]["station"],
            "route_label": f"{path_nodes[0]['station']}–{path_nodes[-1]['station']}",
            "route_label_short": f"{line} {path_nodes[0]['station']}–{path_nodes[-1]['station']}",
            "route_distance_km": route_distance_km,
            "edge_count": edge_count,
            "lap_count": lap_count,
            "mapping_method": method,
            "observed_s": route_total_s,
            "sum_analysis_laps_s": sum_analysis_laps_s,
            "lap_total_difference_s": sum_analysis_laps_s - route_total_s,
            "positions": row_values,
            "path_edges": path_edges,
            "edge_observed_s": edge_observed,
            "path_predictions": path_predictions,
            "prediction_edge_times": prediction_sources,
        }
        route_paths[route_id] = graph_routes[route_id]

        for position in range(1, max_position + 1):
            value = row_values[position]
            sources = value["source_rows"]
            normalized_laps.append({
                "route_id": route_id,
                "line": line,
                "mode": line,
                "service_variant": variant,
                "start_stop_id": start_id,
                "end_stop_id": end_id,
                "start_station": path_nodes[0]["station"],
                "end_station": path_nodes[-1]["station"],
                "position": position,
                "elapsed_s": value["elapsed_s"],
                "lap_s_transcribed": value["lap_s"],
                "lap_s_for_analysis": value["analysis_lap_s"],
                "elapsed_minus_previous_s": value["elapsed_s"] - (row_values[position - 1]["elapsed_s"] if position > 1 else 0.0),
                "rounding_check_difference_s": value["check_diff_s"],
                "estimated_or_resolved": value["estimated"] or abs(value["check_diff_s"]) > ROUNDING_TOLERANCE_S,
                "source_images": ";".join(sorted({r["source_image"] for r in sources})),
                "route_distance_km": route_distance_km,
                "graph_edge_count": edge_count,
                "stopwatch_lap_count": lap_count,
                "mapping_method": method,
            })

    route_comparisons = []
    edge_comparisons = []
    subroute_comparisons = []
    for route_id, route in route_paths.items():
        edge_cumulative = [0.0]
        for value in route["edge_observed_s"]:
            edge_cumulative.append(edge_cumulative[-1] + value)
        edge_distance = [0.0]
        for edge in route["path_edges"]:
            edge_distance.append(edge_distance[-1] + edge["length_m"] / 1000)

        for phase in PHASES:
            for model in MODELS:
                predicted_s = route["path_predictions"][(phase, model)]
                signed = predicted_s - route["observed_s"]
                route_comparisons.append({
                    "route_id": route_id,
                    "mode": route["line"],
                    "service_variant": route["service_variant"],
                    "route": route["route_label"],
                    "route_label_short": f"{SHORT_STATION_NAMES.get(route['start_station'], route['start_station'])}–{SHORT_STATION_NAMES.get(route['end_station'], route['end_station'])}",
                    "route_distance_km": route["route_distance_km"],
                    "graph_edges": route["edge_count"],
                    "stopwatch_laps": route["lap_count"],
                    "mapping_method": route["mapping_method"],
                    "observed_s": route["observed_s"],
                    "predicted_s": predicted_s,
                    "signed_error_s": signed,
                    "absolute_error_s": abs(signed),
                    "ape_pct": abs(signed) / route["observed_s"] * 100,
                    "phase": phase,
                    "model": model,
                })

        for i, edge in enumerate(route["path_edges"]):
            observed_s = route["edge_observed_s"][i]
            for phase in PHASES:
                for model in MODELS:
                    key_name = f"{phase}:{model}"
                    predicted_s = route["prediction_edge_times"][key_name][i]
                    signed = predicted_s - observed_s
                    edge_comparisons.append({
                        "route_id": route_id,
                        "mode": route["line"],
                        "service_variant": route["service_variant"],
                        "from_stop_id": edge["from_stop_id"],
                        "from_station": edge["from_station"],
                        "to_stop_id": edge["to_stop_id"],
                        "to_station": edge["to_station"],
                        "edge_distance_km": edge["length_m"] / 1000,
                        "observed_s": observed_s,
                        "predicted_s": predicted_s,
                        "signed_error_s": signed,
                        "absolute_error_s": abs(signed),
                        "ape_pct": abs(signed) / observed_s * 100,
                        "mapping_method": route["mapping_method"],
                        "phase": phase,
                        "model": model,
                    })

        # Build station-to-station subroutes. These overlap by construction;
        # their rows support localization, not independent-sample inference.
        n_edges = route["edge_count"]
        for start_i in range(n_edges):
            for end_i in range(start_i + 1, n_edges + 1):
                observed_s = edge_cumulative[end_i] - edge_cumulative[start_i]
                distance_km = edge_distance[end_i] - edge_distance[start_i]
                if observed_s <= 0:
                    continue
                from_stop = route["path_edges"][start_i]["from_stop_id"]
                from_station = route["path_edges"][start_i]["from_station"]
                to_stop = route["path_edges"][end_i - 1]["to_stop_id"]
                to_station = route["path_edges"][end_i - 1]["to_station"]
                for phase in PHASES:
                    for model in MODELS:
                        predicted_s = sum(route["prediction_edge_times"][f"{phase}:{model}"][start_i:end_i])
                        signed = predicted_s - observed_s
                        distance_bin = (
                            "0–2 km" if distance_km <= 2 else
                            "2–5 km" if distance_km <= 5 else
                            "5–10 km" if distance_km <= 10 else
                            ">10 km"
                        )
                        subroute_comparisons.append({
                            "route_id": route_id,
                            "mode": route["line"],
                            "service_variant": route["service_variant"],
                            "from_stop_id": from_stop,
                            "from_station": from_station,
                            "to_stop_id": to_stop,
                            "to_station": to_station,
                            "n_hops": end_i - start_i,
                            "distance_km": distance_km,
                            "distance_bin": distance_bin,
                            "observed_s": observed_s,
                            "predicted_s": predicted_s,
                            "signed_error_s": signed,
                            "absolute_error_s": abs(signed),
                            "ape_pct": abs(signed) / observed_s * 100,
                            "mapping_method": route["mapping_method"],
                            "phase": phase,
                            "model": model,
                        })

    route_metadata = [{key: value for key, value in route.items() if key not in {
        "positions", "path_edges", "edge_observed_s", "path_predictions", "prediction_edge_times"
    }} for route in route_paths.values()]
    route_metrics = summarize(
        route_comparisons,
        ("mode", "phase", "model"),
    )
    direct_edge_rows = [row for row in edge_comparisons if row["mapping_method"] == "direct_1_lap_per_graph_edge"]
    estimated_edge_rows = [row for row in edge_comparisons if row["mapping_method"] != "direct_1_lap_per_graph_edge"]
    edge_metrics = summarize(
        direct_edge_rows,
        ("mode", "phase", "model"),
    )
    subroute_direct = [row for row in subroute_comparisons if row["mapping_method"] == "direct_1_lap_per_graph_edge"]
    subroute_metrics = summarize(
        subroute_direct,
        ("mode", "phase", "model"),
    )
    subroute_metrics_by_distance = summarize(
        subroute_direct,
        ("mode", "distance_bin", "phase", "model"),
    )

    write_csv(OUTPUT / "transcribed_image_rows.csv", transcribed_rows)
    write_csv(OUTPUT / "stopwatch_laps.csv", normalized_laps)
    write_csv(OUTPUT / "observed_routes.csv", route_metadata)
    write_csv(OUTPUT / "route_comparisons.csv", route_comparisons)
    write_csv(OUTPUT / "edge_comparisons.csv", edge_comparisons)
    write_csv(OUTPUT / "subroute_comparisons.csv", subroute_comparisons)
    write_csv(OUTPUT / "route_metrics.csv", route_metrics)
    write_csv(OUTPUT / "direct_edge_metrics.csv", edge_metrics)
    write_csv(OUTPUT / "direct_subroute_metrics.csv", subroute_metrics)
    write_csv(OUTPUT / "direct_subroute_metrics_by_distance.csv", subroute_metrics_by_distance)
    draw_route_mape(route_comparisons, OUTPUT / "real_route_mape_by_test.png")
    draw_prediction_scatter(route_comparisons, OUTPUT / "real_observed_vs_predicted.png")
    draw_direct_edge_metrics(edge_metrics, OUTPUT / "real_direct_edge_mae_by_test.png")

    audit = {
        "transcription_source": str(TRANSCRIPTION),
        "image_count": len(image_files),
        "transcribed_image_count": len(images_in_transcript),
        "untranscribed_images": sorted(image_files - images_in_transcript),
        "transcription_entries_including_overlaps": len(transcribed_rows),
        "unique_observed_routes": len(route_paths),
        "routes": [
            {key: route[key] for key in ("route_id", "line", "service_variant", "start_station", "end_station", "route_distance_km", "edge_count", "lap_count", "mapping_method", "observed_s", "lap_total_difference_s")}
            for route in route_paths.values()
        ],
        "lap_consistency_tolerance_s": ROUNDING_TOLERANCE_S,
        "lap_consistency_issues_over_tolerance": lap_checks,
        "missing_positions_interpolated": missing_positions,
        "conflicting_overlaps_resolved": duplicate_conflicts,
        "edge_prediction_consistency": {
            "unique_phase_model_edge_keys": len(prediction_values),
            "maximum_within_edge_prediction_spread_s": max(
                (max(values) - min(values) for values in prediction_values.values()), default=0.0
            ),
        },
        "edge_validation_counts": {
            "direct_lap_to_edge_pairs": sum(1 for row in edge_comparisons if row["mapping_method"] == "direct_1_lap_per_graph_edge") // (len(PHASES) * len(MODELS)),
            "estimated_lap_to_edge_pairs": len(estimated_edge_rows) // (len(PHASES) * len(MODELS)),
            "direct_subroutes_per_phase_model": len(subroute_direct),
            "subroutes_are_overlapping": True,
        },
        "interpretation_limitations": [
            "Route endpoint durations are read directly from the stopwatch cumulative marks.",
            "Edge and subroute allocations are direct only when stopwatch laps equal graph edges and positions are complete.",
            "For lap/edge-count mismatches, edge times use exploratory distance interpolation; only full-route totals are direct observations.",
            "The screenshots do not include trip dates, times of day, traffic conditions, or repeated runs.",
            "The comparison validates saved P0-P3 predictions against these trips; it does not retrain or recalibrate the models.",
        ],
    }
    (OUTPUT / "real_validation_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Images transcribed: {len(images_in_transcript)}/{len(image_files)}")
    print(f"Raw stopwatch rows: {len(transcribed_rows)}; unique routes: {len(route_paths)}")
    print(f"Direct graph-edge mappings: {audit['edge_validation_counts']['direct_lap_to_edge_pairs']}; estimated mappings: {audit['edge_validation_counts']['estimated_lap_to_edge_pairs']}")
    print(f"Lap inconsistencies > {ROUNDING_TOLERANCE_S:.2f}s: {len(lap_checks)}; missing positions: {len(missing_positions)}; conflicting overlaps: {len(duplicate_conflicts)}")
    print(f"Outputs: {OUTPUT}")
    return audit


if __name__ == "__main__":
    run()
