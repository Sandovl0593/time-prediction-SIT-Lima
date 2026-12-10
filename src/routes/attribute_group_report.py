"""Post-hoc P1/P2/P3 attribute-group analysis from frozen all_routes files.

No models are loaded or trained. Route-level MAE and R2 are compared inside
the existing length bins, and the three route-acceptability components are
summarized by attribute group. Each chart is exported separately for clear
visual reading; all summaries use the same route cohort and projected targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROUTE_KEY = ("scenario_id", "route_type", "line", "start_stop_id", "end_stop_id", "hops")
PHASE_FILES = {
    "P0": {"GAT": "all_routes_gat.csv", "GATv2": "all_routes_gatv2.csv"},
    "P1": {"GAT": "p1_all_routes_gat.csv", "GATv2": "p1_all_routes_gatv2.csv"},
    "P2": {"GAT": "p2_all_routes_gat.csv", "GATv2": "p2_all_routes_gatv2.csv"},
    "P3": {"GAT": "p3_all_routes_gat.csv", "GATv2": "p3_all_routes_gatv2.csv"},
}
MODELS = ("GAT", "GATv2")
CURVE_CODES = ("R", "SL", "SN", "CL", "CR", "CF")
CURVE_LABELS = {
    "R": "Recta", "SL": "S liviana", "SN": "S notoria",
    "CL": "Giro liviano", "CR": "Giro evidente", "CF": "Giro fuerte",
}
CURVE_EXPOSURE_CODES = frozenset({"CL", "CR", "CF"})
DENSITY_COLUMNS = {
    "Density Workday": "Día laborable",
    "Density Workday Night": "Noche laborable",
    "Density Holiday Day": "Día feriado",
    "Density Holiday Night": "Noche feriado",
}
TERCILES = ("Baja", "Media", "Alta")
CURVE_GROUPS = ("0", "1", "2+")
COMPOSITE_DENSITY = "Índice compuesto"
MIN_GROUP_N = 10
APE_ACCEPTABLE_PCT = 10.0
APE_REVIEW_PCT = 20.0
MIN_ROUTE_SHARE_PCT = 80.0
FULL_TRIP_ROUTE_TYPE = "in_line"
MODEL_LINESTYLES = {"GAT": "-", "GATv2": "--"}
MODEL_MARKERS = {"GAT": "o", "GATv2": "s"}
TERCILE_COLORS = {"Baja": "#4c78a8", "Media": "#f2a541", "Alta": "#2a9d8f"}
CURVE_COLORS = {"0": "#4c78a8", "1": "#f2a541", "2+": "#2a9d8f"}


def _route_id(key: tuple[str, ...]) -> str:
    return hashlib.sha1("\x1f".join(key).encode("utf-8")).hexdigest()[:16]


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "si", "sí"}


def _parse_list(value: object, column: str) -> list[str]:
    parsed = json.loads(str(value))
    if not isinstance(parsed, list):
        raise ValueError(f"{column} debe contener una lista JSON.")
    return [str(item) for item in parsed]


def _read_routes(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    required = set(ROUTE_KEY) | {"target", "pred", "has_target", "covered", "length_real_km", "tol_prox", "curves"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: faltan columnas {sorted(missing)}")
    eligible = frame["has_target"].map(_as_bool) & frame["covered"].map(_as_bool)
    for column in ("target", "pred", "length_real_km", "tol_prox"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        eligible &= np.isfinite(frame[column])
    frame = frame.loc[eligible].copy()
    frame[list(ROUTE_KEY)] = frame[list(ROUTE_KEY)].astype(str)
    if frame.duplicated(list(ROUTE_KEY)).any():
        raise ValueError(f"{path}: hay claves de ruta duplicadas.")
    return frame.sort_values(list(ROUTE_KEY)).reset_index(drop=True)


def _load_predictions(outputs_dir: Path) -> dict[tuple[str, str], pd.DataFrame]:
    routes = {
        (phase, model): _read_routes(outputs_dir / filename)
        for phase, files in PHASE_FILES.items()
        for model, filename in files.items()
    }
    reference = routes[("P0", "GAT")]
    compare = list(ROUTE_KEY) + ["target", "length_real_km", "tol_prox"]
    for key, frame in routes.items():
        if not reference[compare].reset_index(drop=True).equals(frame[compare].reset_index(drop=True)):
            raise ValueError(f"La cohorte de rutas o targets difiere en {key}.")
    return routes


def _build_route_features(reference: pd.DataFrame, nodes_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_csv(nodes_path, low_memory=False)
    node_id = "GTFS Stop ID"
    required_nodes = {node_id, *DENSITY_COLUMNS.keys()}
    missing = required_nodes.difference(nodes.columns)
    if missing:
        raise ValueError(f"nodes.csv: faltan columnas {sorted(missing)}")
    nodes[node_id] = nodes[node_id].astype(str)
    density = nodes.set_index(node_id)[list(DENSITY_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if density.isna().any().any():
        raise ValueError("Las cuatro columnas de densidad deben tener valores numéricos completos.")
    spread = density.std(ddof=0).replace(0, 1.0)
    standardized = (density - density.mean()) / spread
    z_by_stop = standardized.to_dict(orient="index")

    records: list[dict[str, Any]] = []
    for row in reference.itertuples(index=False):
        key = tuple(str(getattr(row, name)) for name in ROUTE_KEY)
        hops = _parse_list(getattr(row, "hops"), "hops")
        curves = _parse_list(getattr(row, "curves"), "curves")
        if len(curves) != len(hops) - 1:
            raise ValueError("La lista curves debe tener un código por arista de la ruta.")
        counts = Counter(curves)
        sharp_count = sum(counts[code] for code in CURVE_EXPOSURE_CODES)
        route = {
            "route_id": _route_id(key),
            **{name: getattr(row, name) for name in ROUTE_KEY},
            "length_real_km": float(getattr(row, "length_real_km")),
            "length_bin_km": float(getattr(row, "tol_prox")),
            "n_edges": len(curves),
            "sharp_code_count": int(sharp_count),
            "curve_exposure": "0" if sharp_count == 0 else ("1" if sharp_count == 1 else "2+"),
        }
        for code in CURVE_CODES:
            route[f"curve_{code}_count"] = int(counts[code])
            route[f"curve_{code}_share"] = float(counts[code] / max(len(curves), 1))
        for column, short_name in DENSITY_COLUMNS.items():
            route_z = [float(z_by_stop[stop][column]) for stop in hops]
            route[f"{short_name}_z_mean"] = float(np.mean(route_z))
        records.append(route)

    features = pd.DataFrame(records)
    density_range_rows: list[dict[str, Any]] = []
    for column, short_name in DENSITY_COLUMNS.items():
        score = features[f"{short_name}_z_mean"]
        ranks = score.rank(method="first")
        features[f"{short_name}_tercile"] = pd.qcut(ranks, q=3, labels=TERCILES).astype(str)
        for group, frame in features.groupby(f"{short_name}_tercile", sort=False):
            values = frame[f"{short_name}_z_mean"]
            density_range_rows.append({
                "density_variable": column,
                "condition": short_name,
                "tercile": group,
                "n_routes": int(len(frame)),
                "route_mean_z_min": float(values.min()),
                "route_mean_z_max": float(values.max()),
            })

    density_score_columns = [f"{short_name}_z_mean" for short_name in DENSITY_COLUMNS.values()]
    features["density_composite_z_mean"] = features[density_score_columns].mean(axis=1)
    features["density_composite_tercile"] = pd.qcut(
        features["density_composite_z_mean"].rank(method="first"), q=3, labels=TERCILES
    ).astype(str)
    for group, frame in features.groupby("density_composite_tercile", sort=False):
        values = frame["density_composite_z_mean"]
        density_range_rows.append({
            "density_variable": "Promedio de las cuatro condiciones estandarizadas",
            "condition": COMPOSITE_DENSITY,
            "tercile": group,
            "n_routes": int(len(frame)),
            "route_mean_z_min": float(values.min()),
            "route_mean_z_max": float(values.max()),
        })

    return features, pd.DataFrame(density_range_rows)


def _build_prediction_frame(routes: dict[tuple[str, str], pd.DataFrame], features: pd.DataFrame) -> pd.DataFrame:
    key_cols = list(ROUTE_KEY)
    frame = features.copy()
    reference = routes[("P0", "GAT")]
    frame = frame.merge(
        reference[key_cols + ["target"]].rename(columns={"target": "projected_target_s"}),
        on=key_cols, how="left", validate="one_to_one",
    )
    for (phase, model), predictions in routes.items():
        frame = frame.merge(
            predictions[key_cols + ["pred"]].rename(columns={"pred": f"pred_{phase}_{model}"}),
            on=key_cols, how="left", validate="one_to_one",
        )
    return frame


def _expand_curve_membership(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeat each route once for every curve category present on that route."""
    memberships: list[pd.DataFrame] = []
    for code in CURVE_CODES:
        present = frame[f"curve_{code}_count"].gt(0)
        if present.any():
            part = frame.loc[present].copy()
            part["curve_type"] = code
            memberships.append(part)
    if not memberships:
        return frame.iloc[0:0].assign(curve_type=pd.Series(dtype=str))
    return pd.concat(memberships, ignore_index=True)


def _group_definitions(features: pd.DataFrame) -> list[dict[str, Any]]:
    definitions: list[dict[str, Any]] = []
    definitions.append({
        "analysis": "P1_curves", "factor": "curve_type", "density_variable": "",
        "density_condition": "", "group_columns": ["curve_type"],
        "phases": ("P0", "P1"), "comparisons": (("P1", "P0"),),
    })
    for column, condition in DENSITY_COLUMNS.items():
        density_group = f"{condition}_tercile"
        definitions.append({
            "analysis": "P2_density", "factor": "density_tercile", "density_variable": column,
            "density_condition": condition, "group_columns": [density_group],
            "phases": ("P0", "P2"), "comparisons": (("P2", "P0"),),
        })
    for column, condition in DENSITY_COLUMNS.items():
        density_group = f"{condition}_tercile"
        definitions.append({
            "analysis": "P3_density", "factor": "density_tercile",
            "density_variable": column, "density_condition": condition,
            "group_columns": [density_group],
            "phases": ("P0", "P1", "P2", "P3"),
            "comparisons": (("P2", "P0"), ("P3", "P0"), ("P3", "P1"), ("P3", "P2")),
        })
    definitions.append({
        "analysis": "P3_curve_x_density", "factor": "curve_type × density_composite_tercile",
        "density_variable": "Promedio de las cuatro condiciones estandarizadas",
        "density_condition": COMPOSITE_DENSITY,
        "group_columns": ["curve_type", "density_composite_tercile"],
        "phases": ("P0", "P2", "P3"), "comparisons": (("P3", "P2"), ("P3", "P0")),
    })
    return definitions


def _metric_values(group: pd.DataFrame, model: str, phase: str) -> dict[str, float]:
    target = group["projected_target_s"].to_numpy(dtype=float)
    prediction = group[f"pred_{phase}_{model}"].to_numpy(dtype=float)
    residual = prediction - target
    denominator = float(np.square(target - target.mean()).sum())
    return {
        "mae_s": float(np.abs(residual).mean()),
        "rmse_s": float(np.sqrt(np.square(residual).mean())),
        "r2": float(1.0 - np.square(residual).sum() / denominator) if denominator > 0 else float("nan"),
        "mean_bias_s": float(residual.mean()),
    }


def _analyze_groups(frame: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    for definition in _group_definitions(features):
        analysis_frame = (
            _expand_curve_membership(frame)
            if "curve_type" in definition["group_columns"]
            else frame
        )
        keys = ["length_bin_km"] + definition["group_columns"]
        grouped = analysis_frame.groupby(keys, dropna=False, sort=True, observed=True)
        for key, group in grouped:
            key_tuple = key if isinstance(key, tuple) else (key,)
            values = dict(zip(keys, key_tuple))
            n_routes = int(group["route_id"].nunique())
            support_rows.append({
                "analysis": definition["analysis"], "factor": definition["factor"],
                "density_variable": definition["density_variable"],
                "density_condition": definition["density_condition"],
                **values, "n_routes": n_routes,
            })
            if n_routes < MIN_GROUP_N:
                continue
            group_metrics: dict[tuple[str, str], dict[str, float]] = {}
            for model in MODELS:
                for phase in definition["phases"]:
                    metric = _metric_values(group, model, phase)
                    group_metrics[(model, phase)] = metric
                    metric_rows.append({
                        "analysis": definition["analysis"], "factor": definition["factor"],
                        "density_variable": definition["density_variable"],
                        "density_condition": definition["density_condition"],
                        **values, "model": model, "phase": phase,
                        "n_routes": n_routes, **metric,
                    })
            for model in MODELS:
                for current_phase, reference_phase in definition["comparisons"]:
                    current = group_metrics.get((model, current_phase))
                    reference = group_metrics.get((model, reference_phase))
                    if current is None or reference is None:
                        continue
                    delta_rows.append({
                        "analysis": definition["analysis"], "factor": definition["factor"],
                        "density_variable": definition["density_variable"],
                        "density_condition": definition["density_condition"],
                        **values, "model": model,
                        "current_phase": current_phase, "reference_phase": reference_phase,
                        "n_routes": n_routes,
                        "current_mae_s": current["mae_s"], "reference_mae_s": reference["mae_s"],
                        "delta_mae_s": current["mae_s"] - reference["mae_s"],
                        "current_r2": current["r2"], "reference_r2": reference["r2"],
                        "delta_r2": current["r2"] - reference["r2"],
                        "current_rmse_s": current["rmse_s"], "reference_rmse_s": reference["rmse_s"],
                    })
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows), pd.DataFrame(support_rows)


def _attribute_ape_summary(frame: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Summarize route-level APE by attribute groups for complete journeys only."""
    records: list[dict[str, Any]] = []
    names = [*DENSITY_COLUMNS.values(), COMPOSITE_DENSITY]
    condition_labels = {
        "Día laborable": "Lab. día",
        "Noche laborable": "Lab. noche",
        "Día feriado": "Feriado día",
        "Noche feriado": "Feriado noche",
    }
    for definition in _group_definitions(features):
        analysis_frame = (
            _expand_curve_membership(frame)
            if "curve_type" in definition["group_columns"]
            else frame.copy()
        )
        analysis_frame = analysis_frame.loc[
            analysis_frame["route_type"].eq(FULL_TRIP_ROUTE_TYPE)
        ]
        group_columns = definition["group_columns"]
        for key, group in analysis_frame.groupby(
            group_columns, dropna=False, sort=False, observed=True
        ):
            key_tuple = key if isinstance(key, tuple) else (key,)
            values = dict(zip(group_columns, key_tuple))
            n_routes = int(group["route_id"].nunique())
            if n_routes < MIN_GROUP_N:
                continue

            if "curve_type" in values:
                curve = str(values["curve_type"])
                group_label = CURVE_LABELS[curve]
                order = CURVE_CODES.index(curve)
            elif "density_composite_tercile" in values:
                curve = str(values["curve_type"])
                tercile = str(values["density_composite_tercile"])
                group_label = f"{CURVE_LABELS[curve]} · {tercile.lower()}"
                order = CURVE_CODES.index(curve) * len(TERCILES) + TERCILES.index(tercile)
            else:
                condition = str(definition["density_condition"])
                tercile = str(values[group_columns[0]])
                group_label = f"{condition_labels[condition]} · {tercile.lower()}"
                order = names.index(condition) * len(TERCILES) + TERCILES.index(tercile)

            for phase in definition["phases"]:
                for model in MODELS:
                    target = group["projected_target_s"].to_numpy(dtype=float)
                    if np.any(target <= 0):
                        raise ValueError("El APE requiere tiempos de referencia positivos.")
                    prediction = group[f"pred_{phase}_{model}"].to_numpy(dtype=float)
                    ape = np.abs(prediction - target) / target * 100.0
                    mape = float(ape.mean())
                    p90_ape = float(np.quantile(ape, 0.90))
                    within_10 = float(np.mean(ape <= APE_ACCEPTABLE_PCT) * 100.0)
                    records.append({
                        "analysis": definition["analysis"],
                        "factor": definition["factor"],
                        "density_variable": definition["density_variable"],
                        "density_condition": definition["density_condition"],
                        **values,
                        "group_label": group_label,
                        "group_order": order,
                        "n_routes": n_routes,
                        "phase": phase,
                        "model": model,
                        "mape_pct": mape,
                        "p90_ape_pct": p90_ape,
                        "within_10pct_share_pct": within_10,
                        "mape_within_limit": mape <= APE_ACCEPTABLE_PCT,
                        "p90_within_limit": p90_ape <= APE_REVIEW_PCT,
                        "route_share_within_limit": within_10 >= MIN_ROUTE_SHARE_PCT,
                    })
    return pd.DataFrame(records)


def _plot_p1_curve_deltas(deltas: pd.DataFrame, outputs: dict[str, Path]) -> None:
    data = deltas.loc[
        deltas["analysis"].eq("P1_curves") & deltas["current_phase"].eq("P1")
    ]
    metrics = {
        "delta_mae_s": ("P1 − P0: ΔMAE (s)", "Cambio de MAE frente a P0 (s; negativo mejora)"),
        "delta_r2": ("P1 − P0: Δ$R^2$", "Cambio de $R^2$ frente a P0"),
    }
    for model in MODELS:
        for metric, (title, ylabel) in metrics.items():
            fig, ax = plt.subplots(figsize=(9.2, 4.5))
            local = data.loc[data["model"].eq(model)]
            for code in CURVE_CODES:
                part = local.loc[local["curve_type"].eq(code)].sort_values("length_bin_km")
                if part.empty:
                    continue
                ax.plot(
                    part["length_bin_km"], part[metric], marker="o", markersize=5,
                    color=plt.get_cmap("tab10")(CURVE_CODES.index(code)), linewidth=1.8,
                    label=f"{CURVE_LABELS[code]} ({code})",
                )
            ax.axhline(0, color="#333333", linewidth=1, linestyle="--", label="Sin cambio")
            ax.set_title(f"P1 · {model}: {title} por categoría presente en la ruta")
            ax.set_xlabel("Bin de longitud nominal (km)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(sorted(data["length_bin_km"].unique()))
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8, ncol=2, loc="best")
            fig.tight_layout()
            fig.savefig(outputs[f"{metric}_{model.lower()}"], dpi=240, bbox_inches="tight")
            plt.close(fig)


def _plot_p2_density_deltas(deltas: pd.DataFrame, metric: str, outputs: dict[str, Path]) -> None:
    data = deltas.loc[
        deltas["analysis"].eq("P2_density") & deltas["current_phase"].eq("P2")
    ]
    metric_title = "ΔMAE (s; negativo mejora)" if metric == "delta_mae_s" else "Δ$R^2$"
    for column, condition in DENSITY_COLUMNS.items():
        local = data.loc[data["density_condition"].eq(condition)]
        fig, ax = plt.subplots(figsize=(9.2, 4.5))
        group_column = f"{condition}_tercile"
        for model in MODELS:
            for tercile in TERCILES:
                part = local.loc[
                    local["model"].eq(model) & local[group_column].eq(tercile)
                ].sort_values("length_bin_km")
                if part.empty:
                    continue
                ax.plot(
                    part["length_bin_km"], part[metric],
                    color=TERCILE_COLORS[tercile], linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model], linewidth=1.8,
                    label=f"{tercile.lower()} · {model}",
                )
        ax.axhline(0, color="#333333", linewidth=1, linestyle="--", label="Sin cambio")
        ax.set_title(f"P2 frente a P0 · {condition}: {metric_title}")
        ax.set_xlabel("Bin de longitud nominal (km)")
        ax.set_ylabel("Cambio frente a P0")
        ax.set_xticks(sorted(data["length_bin_km"].unique()))
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8, ncol=2, loc="best")
        fig.tight_layout()
        fig.savefig(outputs[column], dpi=240, bbox_inches="tight")
        plt.close(fig)


def _plot_p3_curve_density_deltas(deltas: pd.DataFrame, outputs: dict[str, Path]) -> None:
    for reference_phase in ("P0", "P2"):
        local = deltas.loc[
            deltas["analysis"].eq("P3_curve_x_density")
            & deltas["current_phase"].eq("P3")
            & deltas["reference_phase"].eq(reference_phase)
        ]
        for metric, metric_title, ylabel in (
            ("delta_mae_s", "ΔMAE (s)", "Cambio de MAE (s; negativo mejora)"),
            ("delta_r2", "Δ$R^2$", "Cambio de $R^2$ (positivo mejora)"),
        ):
            for code in CURVE_CODES:
                subset = local.loc[local["curve_type"].eq(code)]
                if subset.empty:
                    continue
                fig, ax = plt.subplots(figsize=(9.2, 4.8))
                for tercile in TERCILES:
                    for model in MODELS:
                        group = subset.loc[
                            subset["density_composite_tercile"].eq(tercile)
                            & subset["model"].eq(model)
                        ].sort_values("length_bin_km")
                        if group.empty:
                            continue
                        ax.plot(
                            group["length_bin_km"], group[metric],
                            color=TERCILE_COLORS[tercile],
                            linestyle=MODEL_LINESTYLES[model],
                            marker=MODEL_MARKERS[model], linewidth=1.8,
                            label=f"{tercile.lower()} · {model}",
                        )
                ax.axhline(0, color="#333333", linewidth=1, linestyle="--", label="Sin cambio")
                ax.set_xticks(sorted(subset["length_bin_km"].unique()))
                ax.set_xlabel("Bin nominal de longitud (km)")
                ax.set_ylabel(ylabel)
                ax.set_title(
                    f"P3 frente a {reference_phase} · {CURVE_LABELS[code]} ({code}): {metric_title}"
                )
                ax.grid(alpha=0.22)
                ax.legend(fontsize=8, ncol=2, loc="best")
                fig.tight_layout()
                fig.savefig(
                    outputs[f"{reference_phase.lower()}_{metric}_{code.lower()}"],
                    dpi=240, bbox_inches="tight",
                )
                plt.close(fig)


def _plot_attribute_ape(ape_summary: pd.DataFrame, analysis: str, metric: str, output: Path) -> None:
    metric_info = {
        "mape_pct": (10.0, "MAPE (%)", "Límite contextual: 10 %"),
        "p90_ape_pct": (20.0, "Percentil 90 del APE (%)", "Límite contextual: 20 %"),
        "within_10pct_share_pct": (
            80.0, "Rutas con APE ≤ 10 % (%)", "Mínimo contextual: 80 %",
        ),
    }
    limit, ylabel, limit_label = metric_info[metric]
    local = ape_summary.loc[ape_summary["analysis"].eq(analysis)].copy()
    if local.empty:
        raise ValueError(f"No hay grupos APE para {analysis}.")
    group_rows = (
        local[["group_order", "group_label", "n_routes"]]
        .drop_duplicates()
        .sort_values("group_order")
    )
    labels = [f"{row.group_label}\n(n={int(row.n_routes)})" for row in group_rows.itertuples(index=False)]
    positions = np.arange(len(group_rows), dtype=float)
    phase_order = [phase for phase in ("P0", "P1", "P2", "P3") if phase in set(local["phase"])]
    series = [(phase, model) for phase in phase_order for model in MODELS]
    offsets = np.linspace(-0.23, 0.23, len(series)) if len(series) > 1 else np.array([0.0])
    phase_colors = {"P0": "#6c757d", "P1": "#4c78a8", "P2": "#59a14f", "P3": "#f28e2b"}
    model_markers = {"GAT": "o", "GATv2": "s"}
    fig, ax = plt.subplots(figsize=(12.4, 5.4))
    for offset, (phase, model) in zip(offsets, series):
        values = (
            local.loc[local["phase"].eq(phase) & local["model"].eq(model)]
            .set_index("group_order")[metric]
            .reindex(group_rows["group_order"])
        )
        ax.scatter(
            positions + offset, values.to_numpy(dtype=float), s=42,
            color=phase_colors[phase], marker=model_markers[model],
            edgecolor="white", linewidth=0.45, label=f"{phase} · {model}", zorder=3,
        )
    ax.axhline(limit, color="#333333", linewidth=1.2, linestyle="--", label=limit_label)
    ax.set_xticks(positions, labels, rotation=35 if len(labels) > 6 else 0,
                  ha="right" if len(labels) > 6 else "center")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100 if metric == "within_10pct_share_pct"
                else max(limit * 1.3, float(local[metric].max()) * 1.12))
    ax.set_title({
        "P1_curves": "APE por categoría de curva",
        "P2_density": "APE por perfil y tercil de densidad",
        "P3_curve_x_density": "APE por categoría de curva y tercil de densidad compuesta",
        "P3_density": "APE por perfil y tercil de densidad en P0--P3",
    }[analysis])
    if analysis == "P2_density":
        for x in (2.5, 5.5, 8.5):
            ax.axvline(x, color="#bdbdbd", linewidth=0.8)
    if analysis == "P3_curve_x_density":
        for x in (2.5, 5.5, 8.5, 11.5, 14.5):
            ax.axvline(x, color="#bdbdbd", linewidth=0.8)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0))
    note = "Solo viajes completos; n < 10 no se muestra."
    if analysis in {"P1_curves", "P3_curve_x_density"}:
        note += " Las categorías de curva se solapan."
    elif analysis == "P3_density":
        note += " Cada perfil se tercila por separado; resultados descriptivos."
    ax.text(
        0.99, 0.02, note, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8, color="#555555",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_attribute_group_report(
    outputs_dir: Path = Path("src/outputs"),
    nodes_path: Path = Path("src/data/processedLima/nodes.csv"),
    edges_path: Path = Path("src/data/processedLima/edges.csv"),
    report_dir: Path | None = None,
) -> dict[str, Path]:
    outputs_dir = Path(outputs_dir)
    output_dir = Path(report_dir) if report_dir is not None else outputs_dir / "lima" / "attribute_groups"
    output_dir.mkdir(parents=True, exist_ok=True)
    routes = _load_predictions(outputs_dir)
    features, density_ranges = _build_route_features(routes[("P0", "GAT")], Path(nodes_path))
    frame = _build_prediction_frame(routes, features)
    performance, deltas, support = _analyze_groups(frame, features)
    ape_by_attribute = _attribute_ape_summary(frame, features)

    edges = pd.read_csv(edges_path, low_memory=False)
    edge_curves = edges["curve_type"].astype(str).value_counts().reindex(CURVE_CODES, fill_value=0)
    edge_composition = pd.DataFrame({
        "curve_type": edge_curves.index,
        "edge_occurrences": edge_curves.to_numpy(dtype=int),
        "edge_share_pct": edge_curves.to_numpy(dtype=float) / max(float(edge_curves.sum()), 1.0) * 100.0,
    })
    route_curve_group_counts = features.groupby("curve_exposure").agg(
        n_routes=("route_id", "nunique"), mean_edges=("n_edges", "mean"),
        median_sharp_code_count=("sharp_code_count", "median"),
    ).reset_index()

    paths = {
        "output_dir": output_dir,
        "route_features": output_dir / "route_attribute_features.csv",
        "performance": output_dir / "attribute_group_performance_by_bin.csv",
        "deltas": output_dir / "attribute_group_paired_deltas_by_bin.csv",
        "support": output_dir / "attribute_group_counts_by_bin.csv",
        "curve_code_distribution": output_dir / "curve_code_distribution.csv",
        "curve_group_distribution": output_dir / "curve_exposure_group_distribution.csv",
        "density_tercile_ranges": output_dir / "density_tercile_ranges.csv",
        "ape_by_attribute": output_dir / "attribute_group_ape_acceptability.csv",
        "audit": output_dir / "attribute_group_audit.json",
    }
    for model in MODELS:
        for metric in ("delta_mae_s", "delta_r2"):
            paths[f"p1_{metric}_{model.lower()}"] = output_dir / f"p1_{metric}_{model.lower()}.png"
    for column in DENSITY_COLUMNS:
        slug = column.removeprefix("Density ").lower().replace(" ", "_")
        for metric in ("delta_mae_s", "delta_r2"):
            paths[f"p2_{metric}_{slug}"] = output_dir / f"p2_{metric}_{slug}.png"
    for reference_phase in ("P0", "P2"):
        for code in CURVE_CODES:
            for metric in ("delta_mae_s", "delta_r2"):
                paths[f"p3_{reference_phase.lower()}_{metric}_{code.lower()}"] = (
                    output_dir / f"p3_{reference_phase.lower()}_{metric}_{code.lower()}.png"
                )
    for test, analysis in (
        ("p1", "P1_curves"), ("p2", "P2_density"), ("p3", "P3_curve_x_density"),
    ):
        for metric in ("mape_pct", "p90_ape_pct", "within_10pct_share_pct"):
            metric_slug = {
                "mape_pct": "mape", "p90_ape_pct": "p90_ape",
                "within_10pct_share_pct": "routes_within_10",
            }[metric]
            paths[f"{test}_ape_{metric_slug}"] = output_dir / f"{test}_ape_{metric_slug}.png"
    features.to_csv(paths["route_features"], index=False, float_format="%.8f")
    performance.to_csv(paths["performance"], index=False, float_format="%.6f")
    deltas.to_csv(paths["deltas"], index=False, float_format="%.6f")
    support.to_csv(paths["support"], index=False, float_format="%.6f")
    edge_composition.to_csv(paths["curve_code_distribution"], index=False, float_format="%.6f")
    route_curve_group_counts.to_csv(paths["curve_group_distribution"], index=False, float_format="%.6f")
    density_ranges.to_csv(paths["density_tercile_ranges"], index=False, float_format="%.6f")
    ape_by_attribute.to_csv(paths["ape_by_attribute"], index=False, float_format="%.6f")
    _plot_p1_curve_deltas(
        deltas,
        {f"{metric}_{model.lower()}": paths[f"p1_{metric}_{model.lower()}"]
         for metric in ("delta_mae_s", "delta_r2") for model in MODELS},
    )
    for metric in ("delta_mae_s", "delta_r2"):
        _plot_p2_density_deltas(
            deltas, metric,
            {column: paths[f"p2_{metric}_{column.removeprefix('Density ').lower().replace(' ', '_')}"]
             for column in DENSITY_COLUMNS},
        )
    _plot_p3_curve_density_deltas(
        deltas,
        {f"{reference.lower()}_{metric}_{code.lower()}": paths[
            f"p3_{reference.lower()}_{metric}_{code.lower()}"
        ] for reference in ("P0", "P2") for metric in ("delta_mae_s", "delta_r2") for code in CURVE_CODES},
    )
    for test, analysis in (
        ("p1", "P1_curves"), ("p2", "P2_density"), ("p3", "P3_curve_x_density"),
    ):
        for metric, slug in (
            ("mape_pct", "mape"), ("p90_ape_pct", "p90_ape"),
            ("within_10pct_share_pct", "routes_within_10"),
        ):
            _plot_attribute_ape(
                ape_by_attribute, analysis, metric, paths[f"{test}_ape_{slug}"]
            )
    for metric, slug in (
        ("mape_pct", "mape"), ("within_10pct_share_pct", "routes_within_10"),
    ):
        paths[f"p3_density_ape_{slug}"] = output_dir / f"p3_density_ape_{slug}.png"
        _plot_attribute_ape(ape_by_attribute, "P3_density", metric, paths[f"p3_density_ape_{slug}"])

    inputs = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*(outputs_dir / filename for files in PHASE_FILES.values() for filename in files.values()), Path(nodes_path), Path(edges_path)]
    }
    audit = {
        "mode": "read_only_posthoc_attribute_stratification_from_frozen_all_routes",
        "route_population": int(len(features)),
        "route_cohort_aligned_across_phase_model": True,
        "length_bins": sorted(float(value) for value in features["length_bin_km"].unique()),
        "curve_codes": list(CURVE_CODES),
        "curve_group_definition": "Cada ruta se incorpora a cada categoría curve_type presente; las categorías pueden solaparse.",
        "curve_code_generation_note": "Los códigos son asignaciones experimentales con semilla; no son mediciones geométricas validadas.",
        "density_variables": list(DENSITY_COLUMNS),
        "density_group_definition": "Para P2, cada condición se estandariza entre nodos, se promedia por ruta y se tercila por separado. Para P3, se promedian los cuatro promedios estandarizados de ruta y se forman terciles de igual frecuencia.",
        "p1_comparison": "P1 frente a P0 dentro del mismo bin y categoría curve_type presente en la ruta.",
        "p2_comparison": "P2 frente a P0 dentro del mismo bin y tercil de cada variable de densidad, analizada por separado.",
        "p3_comparison": "P3 frente a P2 y P0 dentro del mismo bin y combinación de curve_type por tercil del índice compuesto de las cuatro densidades.",
        "p3_density_comparison": "Para las figuras APE se estratifican las rutas completas por cada uno de los cuatro terciles de densidad, calculados por separado; se muestran P0--P3 para comparación descriptiva.",
        "ape_comparison": {
            "route_type": FULL_TRIP_ROUTE_TYPE,
            "mape_limit_pct": APE_ACCEPTABLE_PCT,
            "p90_ape_limit_pct": APE_REVIEW_PCT,
            "minimum_routes_within_10pct": MIN_ROUTE_SHARE_PCT,
            "minimum_group_size": MIN_GROUP_N,
            "group_summaries_are_descriptive": True,
        },
        "minimum_group_size": MIN_GROUP_N,
        "interpretation": "Estratificación descriptiva de predicciones congeladas; no reentrena modelos ni identifica efectos causales. Las rutas comparten aristas y las etiquetas de tiempo de Lima son proyectadas.",
        "input_sha256": inputs,
    }
    paths["audit"].write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--nodes", type=Path, default=Path("src/data/processedLima/nodes.csv"))
    parser.add_argument("--edges", type=Path, default=Path("src/data/processedLima/edges.csv"))
    parser.add_argument("--report-dir", type=Path, default=None)
    args = parser.parse_args()
    for name, path in generate_attribute_group_report(args.outputs_dir, args.nodes, args.edges, args.report_dir).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
