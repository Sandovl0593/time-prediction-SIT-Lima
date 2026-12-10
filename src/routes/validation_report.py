"""Validación reproducible de P0--P3 sin entrenar ni modificar predicciones.

El módulo lee exclusivamente los ``all_routes`` ya exportados.  Produce dos
clases de evidencia complementaria:

* una ablation estratificada por kilómetro para verificar que el orden P0--P3
  no depende solo de mezclar rutas de longitudes muy distintas;
* una comprobación externa de escala: objetivos observados en ventanas de
  viajes de NYC frente a predicciones de Lima, nunca contra las etiquetas
  proyectadas de Lima.

No se calcula R² entre NYC y Lima porque las rutas no están emparejadas.  La
comparación externa es una prueba de transferencia de escala, no una medición
de exactitud operacional de Lima.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # Tables remain usable in lean, report-only runtimes.
    plt = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    Image = ImageDraw = ImageFont = None


PHASE_FILES = {
    "p0": "all_routes_gat.csv",
    "p1": "p1_all_routes_gat.csv",
    "p2": "p2_all_routes_gat.csv",
    "p3": "p3_all_routes_gat.csv",
}
MODELS = ("gat", "gatv2")
MODELS_DISPLAY = {"gat": "GAT", "gatv2": "GATv2"}
ROUTE_KEY = ("scenario_id", "route_type", "line", "start_stop_id", "end_stop_id", "hops")
EXACT_KM = tuple(range(1, 11))
EXACT_KM_TOLERANCE = 0.25
MAX_NYC_KM = 10.25
MIN_STRATUM_ROUTES = 10
SHARP_CURVES = frozenset({"CL", "CR", "CF"})

# Contextual screening limits for preliminary route-planning use. These are
# study-defined bands, not a GAT/GATv2 or Lima operating standard.
ROUTE_ACCEPTABLE_APE_PCT = 10.0
ROUTE_REVIEW_APE_PCT = 20.0
SCENARIO_MIN_ROUTES_WITHIN_ACCEPTABLE_BAND = 0.80
SCENARIO_MAX_MAPE_PCT = 10.0
SCENARIO_MAX_P90_APE_PCT = 20.0
FULL_TRIP_ROUTE_TYPE = "in_line"


@dataclass(frozen=True)
class ValidationPaths:
    """All generated artifacts; input files are intentionally absent."""

    output_dir: Path
    internal_performance: Path
    phase_bin_performance: Path
    route_acceptability: Path
    route_acceptability_summary: Path
    external_by_km: Path
    parameter_stress: Path
    parameter_stress_summary: Path
    external_figure: Path | None
    phase_bin_figure: Path | None
    stress_figure: Path | None
    p0_figure: Path | None
    p1_figure: Path | None
    p2_figure: Path | None
    p3_figure: Path | None
    criterion_figure: Path | None
    audit: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype("string").str.strip().str.casefold().isin({"true", "1", "yes", "si", "sí"})


def _read_routes(path: Path) -> pd.DataFrame:
    required = set(ROUTE_KEY) | {
        "target", "pred", "has_target", "covered", "length_real_km", "curves",
    }
    frame = pd.read_csv(path, low_memory=False)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: faltan columnas requeridas: {sorted(missing)}")
    frame = frame.loc[
        _as_bool(frame["has_target"])
        & _as_bool(frame["covered"])
        & np.isfinite(pd.to_numeric(frame["target"], errors="coerce"))
        & np.isfinite(pd.to_numeric(frame["pred"], errors="coerce"))
    ].copy()
    if frame.empty:
        raise ValueError(f"{path}: no hay rutas cubiertas con target y predicción finitos.")
    if frame.duplicated(list(ROUTE_KEY)).any():
        raise ValueError(f"{path}: existen rutas duplicadas bajo la clave canónica.")
    for column in ("target", "pred", "length_real_km"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame.sort_values(list(ROUTE_KEY)).reset_index(drop=True)


def _validate_aligned_routes(routes: dict[tuple[str, str], pd.DataFrame]) -> None:
    """Require an identical population and labels before comparing phases."""
    reference_key = ("p0", "gat")
    reference = routes[reference_key]
    comparable = list(ROUTE_KEY) + ["target", "length_real_km"]
    for key, frame in routes.items():
        if not reference[comparable].equals(frame[comparable]):
            raise ValueError(
                "Las fases no contienen la misma población o los mismos targets: "
                f"{reference_key} frente a {key}."
            )


def _parse_json_list(value: object, field: str) -> list[str]:
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} no contiene JSON válido: {value!r}") from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"{field} debe ser una lista no vacía: {value!r}")
    return [str(item) for item in parsed]


def _exact_km(length_km: float) -> float:
    nearest = int(round(float(length_km)))
    if nearest not in EXACT_KM or abs(float(length_km) - nearest) > EXACT_KM_TOLERANCE:
        return float("nan")
    return float(nearest)


def _route_attributes(reference: pd.DataFrame, lima_nodes_path: Path) -> pd.DataFrame:
    """Attach route-level exposure variables without touching the source CSV."""
    nodes = pd.read_csv(lima_nodes_path, low_memory=False)
    density_columns = [column for column in nodes if column.casefold().startswith("density")]
    if "GTFS Stop ID" not in nodes or not density_columns:
        raise ValueError("nodes.csv de Lima requiere ID de estación y columnas Density.")
    density = nodes.set_index("GTFS Stop ID")[density_columns].apply(pd.to_numeric, errors="coerce")
    if density.isna().any().any():
        raise ValueError("Las columnas de densidad contienen valores no numéricos o ausentes.")
    # Cada perfil se estandariza antes de promediar: evita que su escala cambie
    # artificialmente la estratificación de la ruta.
    standardized = (density - density.mean()) / density.std(ddof=0)
    node_score = standardized.mean(axis=1).to_dict()

    annotated = reference[list(ROUTE_KEY) + ["length_real_km", "curves"]].copy()
    sharp_counts: list[int] = []
    density_means: list[float] = []
    density_spreads: list[float] = []
    for row in annotated.itertuples(index=False):
        curves = _parse_json_list(getattr(row, "curves"), "curves")
        hops = _parse_json_list(getattr(row, "hops"), "hops")
        if len(curves) != len(hops) - 1:
            raise ValueError("Cada ruta debe tener un curve_type por salto.")
        try:
            values = np.asarray([node_score[stop] for stop in hops], dtype=float)
        except KeyError as exc:
            raise ValueError(f"No existe densidad para la estación {exc.args[0]!r}.") from exc
        sharp_counts.append(sum(curve in SHARP_CURVES for curve in curves))
        density_means.append(float(values.mean()))
        density_spreads.append(float(values.std(ddof=0)))

    annotated["sharp_turns"] = sharp_counts
    annotated["density_route_z"] = density_means
    annotated["density_route_sd_z"] = density_spreads
    annotated["exact_km"] = annotated["length_real_km"].map(_exact_km)
    annotated["curve_exposure"] = np.select(
        [annotated["sharp_turns"].eq(0), annotated["sharp_turns"].eq(1)],
        ["curve_type: 0", "curve_type: 1"],
        default="curve_type: 2+",
    )
    try:
        annotated["density_tercile"] = pd.qcut(
            annotated["density_route_z"], q=3, labels=("baja", "media", "alta")
        ).astype(str)
    except ValueError as exc:
        raise ValueError("No se pudieron formar terciles de densidad de ruta.") from exc
    return annotated.drop(columns="curves")


def _merge_phase_predictions(
    routes: dict[tuple[str, str], pd.DataFrame], attributes: pd.DataFrame
) -> pd.DataFrame:
    """Return the exact-km validation cohort with every frozen prediction."""
    base = attributes.merge(
        routes[("p0", "gat")][list(ROUTE_KEY) + ["target", "pred"]].rename(columns={"pred": "p0_gat"}),
        on=list(ROUTE_KEY),
        validate="one_to_one",
    )
    for phase in PHASE_FILES:
        for model in MODELS:
            if phase == "p0" and model == "gat":
                continue
            column = f"{phase}_{model}"
            values = routes[(phase, model)][list(ROUTE_KEY) + ["pred"]].rename(columns={"pred": column})
            base = base.merge(values, on=list(ROUTE_KEY), validate="one_to_one")
    return base.loc[base["exact_km"].notna()].copy()


def _parameter_stress_table(cohort: pd.DataFrame) -> pd.DataFrame:
    """Measure phase changes in the same route cases, stratified by km first.

    This is deliberately not a hypothesis test: routes share edges and are not
    independent observations.  The table verifies the robustness of the
    ablation ordering under explicit morphology/density exposure cases.
    """
    rows: list[dict[str, object]] = []
    factors = {
        "curvatura_codificada": "curve_exposure",
        "densidad_contextual": "density_tercile",
    }
    for factor, column in factors.items():
        for (km, stratum), group in cohort.groupby(["exact_km", column], observed=False, sort=True):
            if len(group) < MIN_STRATUM_ROUTES:
                continue
            for phase in ("p1", "p2", "p3"):
                for model in MODELS:
                    baseline_error = np.abs(group[f"p0_{model}"] - group["target"])
                    current_error = np.abs(group[f"{phase}_{model}"] - group["target"])
                    rows.append(
                        {
                            "factor": factor,
                            "stratum": str(stratum),
                            "km": int(km),
                            "n_routes": int(len(group)),
                            "phase": phase.upper(),
                            "model": MODELS_DISPLAY[model],
                            "mae_s": float(current_error.mean()),
                            "baseline_p0_same_model_mae_s": float(baseline_error.mean()),
                            "delta_vs_p0_same_model_mae_s": float(current_error.mean() - baseline_error.mean()),
                        }
                    )
    return pd.DataFrame(rows)


def _normalize_stop_id(value: object) -> str:
    raw = str(value).strip()
    # El mismo normalizador usado por el pipeline: `701S` puede corresponder
    # al nodo `701`, sin convertir IDs alfanuméricos como `M01`.
    match = re.fullmatch(r"(\d+)[A-Za-z]+", raw)
    return match.group(1) if match else raw


def _select_nyc_windows(
    stop_times: pd.DataFrame, length_lookup: dict[tuple[str, str], float]
) -> pd.DataFrame:
    """Select one target-only window per trip and km from in-memory inputs."""
    required_stop_times = {"trip_uid", "stop_id", "arrival_time", "departure_time"}
    missing = required_stop_times.difference(stop_times.columns)
    if missing:
        raise ValueError(f"stop_times NYC sin columnas: {sorted(missing)}")
    stop_times = stop_times.copy()
    for column in ("arrival_time", "departure_time"):
        stop_times[column] = pd.to_numeric(stop_times[column], errors="coerce")
    stop_times["_sort_time"] = stop_times["arrival_time"].fillna(stop_times["departure_time"])
    stop_times["_stop"] = stop_times["stop_id"].map(_normalize_stop_id)
    usable = stop_times.dropna(subset=["_sort_time"]).sort_values(["trip_uid", "_sort_time"])

    rows: list[dict[str, float | int | str]] = []
    for trip_uid, trip in usable.groupby("trip_uid", sort=False):
        trip = trip.drop_duplicates("_stop", keep="first")
        stops = trip["_stop"].astype(str).tolist()
        arrival = trip["arrival_time"].to_numpy(dtype=float)
        departure = trip["departure_time"].to_numpy(dtype=float)
        candidates: list[tuple[float, float]] = []
        for start in range(len(stops) - 1):
            distance_m = 0.0
            target_s = 0.0
            for end in range(start, len(stops) - 1):
                length = length_lookup.get((stops[end], stops[end + 1]))
                begin = departure[end] if np.isfinite(departure[end]) else arrival[end]
                finish = arrival[end + 1] if np.isfinite(arrival[end + 1]) else departure[end + 1]
                elapsed = finish - begin
                if length is None or not np.isfinite(elapsed) or elapsed <= 0 or elapsed > 1800:
                    break
                distance_m += length
                target_s += elapsed
                if distance_m / 1000 > MAX_NYC_KM:
                    break
                candidates.append((distance_m / 1000, target_s))
        for km in EXACT_KM:
            eligible = [candidate for candidate in candidates if abs(candidate[0] - km) <= EXACT_KM_TOLERANCE]
            if eligible:
                length_km, target_s = min(eligible, key=lambda item: abs(item[0] - km))
                rows.append(
                    {
                        "trip_uid": str(trip_uid),
                        "km": km,
                        "length_km": float(length_km),
                        "target_nyc_s": float(target_s),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No se generaron ventanas NYC bajo el umbral de 10 km.")
    if result.duplicated(["trip_uid", "km"]).any():
        raise AssertionError("La selección NYC debe conservar a lo sumo una ventana por viaje y km.")
    return result


def _nyc_observed_windows(edges_path: Path, stop_times_path: Path) -> pd.DataFrame:
    """Build at most one target-only observed window per trip and km.

    A window is accepted only when every consecutive hop has a matching
    observed NYC edge and positive elapsed time.  The one-per-trip rule avoids
    multiplying overlapping windows from the same vehicle run.
    """
    edges = pd.read_csv(edges_path, low_memory=False)
    required_edges = {"u", "v", "length_m", "observed"}
    missing = required_edges.difference(edges.columns)
    if missing:
        raise ValueError(f"edges NYC sin columnas: {sorted(missing)}")
    observed = edges.loc[_as_bool(edges["observed"])].copy()
    observed["length_m"] = pd.to_numeric(observed["length_m"], errors="coerce")
    observed = observed.loc[observed["length_m"].gt(0) & np.isfinite(observed["length_m"])]
    if observed.empty:
        raise ValueError("No hay aristas observadas válidas en NYC.")
    length_lookup: dict[tuple[str, str], float] = {}
    for edge in observed[["u", "v", "length_m"]].itertuples(index=False):
        # La primera longitud es suficiente: las aristas paralelas de servicio
        # comparten el mismo segmento físico en el grafo de referencia.
        length_lookup.setdefault((str(edge.u), str(edge.v)), float(edge.length_m))
        length_lookup.setdefault((str(edge.v), str(edge.u)), float(edge.length_m))
    return _select_nyc_windows(pd.read_csv(stop_times_path, low_memory=False), length_lookup)


def _external_scale_table(cohort: pd.DataFrame, nyc_windows: pd.DataFrame) -> pd.DataFrame:
    """Compare unpaired NYC targets with Lima predictions at the same km."""
    nyc_summary = (
        nyc_windows.groupby("km", as_index=False)
        .agg(
            n_nyc_trips=("trip_uid", "nunique"),
            mean_nyc_length_km=("length_km", "mean"),
            nyc_target_median_s=("target_nyc_s", "median"),
            nyc_target_mean_s=("target_nyc_s", "mean"),
        )
    )
    rows: list[dict[str, object]] = []
    for km, lima in cohort.groupby("exact_km", sort=True):
        nyc = nyc_summary.loc[nyc_summary["km"].eq(int(km))]
        if nyc.empty:
            continue
        ref = nyc.iloc[0].to_dict()
        for phase in PHASE_FILES:
            for model in MODELS:
                prediction = lima[f"{phase}_{model}"]
                median_prediction = float(prediction.median())
                nyc_median = float(ref["nyc_target_median_s"])
                rows.append(
                    {
                        "km": int(km),
                        "phase": phase.upper(),
                        "model": MODELS_DISPLAY[model],
                        "n_lima_routes": int(len(lima)),
                        "mean_lima_length_km": float(lima["length_real_km"].mean()),
                        "n_nyc_trips": int(ref["n_nyc_trips"]),
                        "mean_nyc_length_km": float(ref["mean_nyc_length_km"]),
                        "nyc_target_median_s": nyc_median,
                        "nyc_target_mean_s": float(ref["nyc_target_mean_s"]),
                        "lima_prediction_median_s": median_prediction,
                        "lima_prediction_mean_s": float(prediction.mean()),
                        "scale_gap_vs_nyc_median_s": median_prediction - nyc_median,
                        "scale_gap_vs_nyc_median_pct": (median_prediction / nyc_median - 1.0) * 100,
                    }
                )
    return pd.DataFrame(rows)


def _internal_exact_km_performance(cohort: pd.DataFrame) -> pd.DataFrame:
    """Scenario-fit diagnostics for the same narrow 1--10 km route cohort.

    These values use the projected Lima target and therefore support only the
    ablation comparison.  They are intentionally separated from the external
    NYC-target comparison, which never uses a Lima target.
    """
    rows: list[dict[str, object]] = []
    for km, group in cohort.groupby("exact_km", sort=True):
        target = group["target"].to_numpy(dtype=float)
        denominator = float(np.square(target - target.mean()).sum())
        for phase in PHASE_FILES:
            for model in MODELS:
                prediction = group[f"{phase}_{model}"].to_numpy(dtype=float)
                residual = prediction - target
                rows.append(
                    {
                        "km": int(km),
                        "phase": phase.upper(),
                        "model": MODELS_DISPLAY[model],
                        "n_lima_routes": int(len(group)),
                        "mae_vs_projected_lima_target_s": float(np.abs(residual).mean()),
                        "r2_vs_projected_lima_target": float(1 - np.square(residual).sum() / denominator)
                        if denominator else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def _phase_bin_performance(routes: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Retain the original length-bin error evidence for every frozen phase.

    The bins are the pre-existing ``tol_prox`` route bins.  Unlike the 1--10
    km cohort, they keep the full length range and are therefore useful for
    locating where route-level error grows.  They use projected Lima targets,
    so they support the internal ablation only, never the NYC--Lima contrast.
    """
    rows: list[dict[str, object]] = []
    for phase in PHASE_FILES:
        for model in MODELS:
            frame = routes[(phase, model)]
            for bin_km, group in frame.groupby("tol_prox", sort=True):
                target = group["target"].to_numpy(dtype=float)
                prediction = group["pred"].to_numpy(dtype=float)
                residual = prediction - target
                denominator = float(np.square(target - target.mean()).sum())
                rows.append(
                    {
                        "phase": phase.upper(),
                        "model": MODELS_DISPLAY[model],
                        "bin_km": float(bin_km),
                        "n_routes": int(len(group)),
                        "mean_bias_s": float(residual.mean()),
                        "mae_s": float(np.abs(residual).mean()),
                        "rmse_s": float(np.sqrt(np.mean(np.square(residual)))),
                        "r2": float(1 - np.square(residual).sum() / denominator)
                        if denominator
                        else float("nan"),
                    }
                )
    report = pd.DataFrame(rows)
    expected = report.loc[report["phase"].eq("P0"), ["bin_km", "n_routes"]]
    for phase in ("P1", "P2", "P3"):
        observed = report.loc[report["phase"].eq(phase), ["bin_km", "n_routes"]]
        if not expected.reset_index(drop=True).equals(observed.reset_index(drop=True)):
            raise ValueError(f"Los bins de longitud no conservan la misma cobertura entre P0 y {phase}.")
    return report


def _route_acceptability_tables(
    routes: dict[tuple[str, str], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify each frozen route prediction and summarize the paired results.

    The 10%/20% bands are contextual screening limits for preliminary scenario
    planning. Transfer connectors are retained in the route-level file, but
    are not judged as complete passenger journeys because their targets use a
    fixed connector-time formula.
    """
    details: list[pd.DataFrame] = []
    # route_type and line are already part of ROUTE_KEY; keep the selected
    # labels unique so later route-level classification stays one-dimensional.
    route_columns = list(dict.fromkeys(list(ROUTE_KEY) + [
        "length_real_km", "tol_prox", "target", "pred",
    ]))
    for phase in PHASE_FILES:
        for model in MODELS:
            frame = routes[(phase, model)][route_columns].copy()
            target = frame["target"].to_numpy(dtype=float)
            prediction = frame["pred"].to_numpy(dtype=float)
            if np.any(target <= 0):
                raise ValueError(
                    "La evaluación porcentual requiere targets proyectados positivos."
                )
            signed_error = prediction - target
            absolute_error = np.abs(signed_error)
            ape = absolute_error / target * 100.0
            full_trip = frame["route_type"].eq(FULL_TRIP_ROUTE_TYPE).to_numpy()

            frame = frame.rename(
                columns={"target": "target_s", "pred": "prediction_s"}
            )
            frame["phase"] = phase.upper()
            frame["model"] = MODELS_DISPLAY[model]
            frame["signed_error_s"] = signed_error
            frame["abs_error_s"] = absolute_error
            frame["absolute_percentage_error"] = ape
            frame["tolerance_10pct_s"] = frame["target_s"] * (
                ROUTE_ACCEPTABLE_APE_PCT / 100.0
            )
            frame["tolerance_20pct_s"] = frame["target_s"] * (
                ROUTE_REVIEW_APE_PCT / 100.0
            )
            frame["is_full_trip"] = full_trip
            frame["acceptance_band"] = np.select(
                [
                    ~full_trip,
                    ape <= ROUTE_ACCEPTABLE_APE_PCT,
                    ape <= ROUTE_REVIEW_APE_PCT,
                ],
                [
                    "transfer_not_a_complete_trip",
                    "within_10pct",
                    "review_10_to_20pct",
                ],
                default="above_20pct",
            )
            frame["within_10pct"] = pd.Series(
                ape <= ROUTE_ACCEPTABLE_APE_PCT,
                index=frame.index,
                dtype="boolean",
            ).where(frame["is_full_trip"])
            frame["within_20pct"] = pd.Series(
                ape <= ROUTE_REVIEW_APE_PCT,
                index=frame.index,
                dtype="boolean",
            ).where(frame["is_full_trip"])
            details.append(frame)

    route_detail = pd.concat(details, ignore_index=True)
    summaries: list[dict[str, object]] = []
    for phase in PHASE_FILES:
        for model in MODELS_DISPLAY.values():
            current = route_detail.loc[
                route_detail["phase"].eq(phase.upper())
                & route_detail["model"].eq(model)
            ]
            full_trips = current.loc[current["is_full_trip"]]
            groups: list[tuple[str, str, pd.DataFrame]] = [
                ("network", "BRT+rail", full_trips),
                ("mode", "BRT", full_trips.loc[full_trips["line"].eq("BRT")]),
                (
                    "mode",
                    "rail",
                    full_trips.loc[full_trips["line"].str.startswith("L")],
                ),
            ]
            groups.extend(
                ("line", str(line), group)
                for line, group in full_trips.groupby("line", sort=True)
            )
            groups.extend(
                ("length_bin", f"{float(km):g}km", group)
                for km, group in full_trips.groupby("tol_prox", sort=True)
            )
            transfers = current.loc[~current["is_full_trip"]]
            if not transfers.empty:
                groups.append(("transfer", "connector", transfers))

            for scope_type, scope, group in groups:
                target = group["target_s"].to_numpy(dtype=float)
                prediction = group["prediction_s"].to_numpy(dtype=float)
                signed_error = prediction - target
                absolute_error = np.abs(signed_error)
                ape = absolute_error / target * 100.0
                denominator = float(np.square(target - target.mean()).sum())
                is_full_trip_scope = bool(group["is_full_trip"].all())
                within_10 = ape <= ROUTE_ACCEPTABLE_APE_PCT
                within_20 = ape <= ROUTE_REVIEW_APE_PCT
                mape = float(ape.mean())
                p90_ape = float(np.quantile(ape, 0.90))
                within_10_share = float(within_10.mean())
                meets_criterion = bool(
                    is_full_trip_scope
                    and mape <= SCENARIO_MAX_MAPE_PCT
                    and p90_ape <= SCENARIO_MAX_P90_APE_PCT
                    and within_10_share
                    >= SCENARIO_MIN_ROUTES_WITHIN_ACCEPTABLE_BAND
                )
                summaries.append(
                    {
                        "scope_type": scope_type,
                        "scope": scope,
                        "phase": phase.upper(),
                        "model": model,
                        "n_routes": int(len(group)),
                        "criterion_applicable": is_full_trip_scope,
                        "mae_s": float(absolute_error.mean()),
                        "rmse_s": float(np.sqrt(np.mean(np.square(signed_error)))),
                        "mae_pct_of_mean_target": float(
                            absolute_error.mean() / target.mean() * 100.0
                        ),
                        "mape_pct": mape,
                        "median_ape_pct": float(np.median(ape)),
                        "p90_ape_pct": p90_ape,
                        "within_10pct_count": int(within_10.sum())
                        if is_full_trip_scope
                        else np.nan,
                        "within_10pct_share": within_10_share
                        if is_full_trip_scope
                        else np.nan,
                        "within_20pct_count": int(within_20.sum())
                        if is_full_trip_scope
                        else np.nan,
                        "within_20pct_share": float(within_20.mean())
                        if is_full_trip_scope
                        else np.nan,
                        "mean_bias_s": float(signed_error.mean()),
                        "mean_bias_pct_of_target": float(
                            signed_error.mean() / target.mean() * 100.0
                        ),
                        "r2": float(
                            1.0 - np.square(signed_error).sum() / denominator
                        )
                        if denominator
                        else np.nan,
                        "meets_contextual_criterion": meets_criterion
                        if is_full_trip_scope
                        else pd.NA,
                    }
                )

    summary = pd.DataFrame(summaries)
    scope_keys = ["scope_type", "scope", "model"]
    p0 = summary.loc[
        summary["phase"].eq("P0"),
        scope_keys + ["mae_s", "r2"],
    ].rename(columns={"mae_s": "p0_mae_s", "r2": "p0_r2"})
    p2 = summary.loc[
        summary["phase"].eq("P2"),
        scope_keys
        + [
            "mae_s",
            "r2",
            "mape_pct",
            "p90_ape_pct",
            "within_10pct_share",
        ],
    ].rename(
        columns={
            "mae_s": "p2_mae_s",
            "r2": "p2_r2",
            "mape_pct": "p2_mape_pct",
            "p90_ape_pct": "p2_p90_ape_pct",
            "within_10pct_share": "p2_within_10pct_share",
        }
    )
    summary = summary.merge(p0, on=scope_keys, validate="many_to_one")
    summary = summary.merge(p2, on=scope_keys, validate="many_to_one")
    summary["delta_mae_vs_p0_s"] = summary["mae_s"] - summary["p0_mae_s"]
    summary["delta_mae_vs_p0_pct"] = (
        summary["delta_mae_vs_p0_s"] / summary["p0_mae_s"] * 100.0
    )
    summary["delta_r2_vs_p0"] = summary["r2"] - summary["p0_r2"]
    summary["delta_mae_vs_p2_s"] = np.where(
        summary["phase"].eq("P3"), summary["mae_s"] - summary["p2_mae_s"], np.nan
    )
    summary["delta_r2_vs_p2"] = np.where(
        summary["phase"].eq("P3"), summary["r2"] - summary["p2_r2"], np.nan
    )
    summary["delta_mape_vs_p2_pct"] = np.where(
        summary["phase"].eq("P3"),
        summary["mape_pct"] - summary["p2_mape_pct"],
        np.nan,
    )
    summary["delta_p90_ape_vs_p2_pct"] = np.where(
        summary["phase"].eq("P3"),
        summary["p90_ape_pct"] - summary["p2_p90_ape_pct"],
        np.nan,
    )
    summary["delta_within_10pct_share_vs_p2"] = np.where(
        summary["phase"].eq("P3"),
        summary["within_10pct_share"] - summary["p2_within_10pct_share"],
        np.nan,
    )
    summary = summary.drop(
        columns=[
            "p0_mae_s",
            "p0_r2",
            "p2_mae_s",
            "p2_r2",
            "p2_mape_pct",
            "p2_p90_ape_pct",
            "p2_within_10pct_share",
        ]
    )
    summary.attrs["route_acceptability_thresholds_pct"] = {
        "acceptable": ROUTE_ACCEPTABLE_APE_PCT,
        "review": ROUTE_REVIEW_APE_PCT,
    }
    return route_detail, summary


def _plot_external_scale(table: pd.DataFrame, output: Path) -> None:
    phases = ("P0", "P1", "P2", "P3")
    colors = {"P0": "#7f7f7f", "P1": "#4c78a8", "P2": "#59a14f", "P3": "#f28e2b"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    for axis, model in zip(axes, ("GAT", "GATv2")):
        subset = table.loc[table["model"].eq(model)]
        nyc = subset.drop_duplicates("km").sort_values("km")
        axis.plot(
            nyc["km"], nyc["nyc_target_median_s"], color="black", linewidth=2.7,
            marker="o", label="NYC: tiempo observado (mediana)",
        )
        for phase in phases:
            part = subset.loc[subset["phase"].eq(phase)].sort_values("km")
            axis.plot(
                part["km"], part["lima_prediction_median_s"], color=colors[phase],
                marker="o", linewidth=1.7, label=f"Lima: predicción {phase}",
            )
        axis.set_title(model)
        axis.set_xlabel("Distancia equivalente (km)")
        axis.set_xticks(EXACT_KM)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Tiempo (s)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Comprobación externa de escala: tiempos NYC vs predicciones Lima")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_phase_bin_performance(table: pd.DataFrame, output: Path) -> None:
    """Save each P0--P3 metric/profile as a separate chart image."""
    phases = ("P0", "P1", "P2", "P3")
    colors = {"GAT": "#1f77b4", "GATv2": "#d62728"}
    bins_all = sorted(table["bin_km"].unique())
    for phase in phases:
        phase_table = table.loc[table["phase"].eq(phase)]
        bins = sorted(phase_table["bin_km"].unique())
        positions = np.asarray(bins, dtype=float)
        fig, axis = plt.subplots(figsize=(8.8, 4.8))
        for offset, model in ((-0.45, "GAT"), (0.45, "GATv2")):
            part = phase_table.loc[phase_table["model"].eq(model)].set_index("bin_km").reindex(bins)
            axis.bar(
                positions + offset, part["rmse_s"], 0.9, color=colors[model], label=model
            )
        axis.set_ylabel("RMSE (s)")
        axis.set_title(f"{phase}: RMSE por longitud")
        axis.set_xlabel("Bin de longitud de ruta (km)")
        axis.set_xticks(bins_all)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(title="Modelo")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_rmse_{phase.lower()}{output.suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(8.8, 4.8))
        for model in ("GAT", "GATv2"):
            part = phase_table.loc[phase_table["model"].eq(model)].set_index("bin_km").reindex(bins)
            axis.plot(bins, part["r2"], marker="o", linewidth=2.1, color=colors[model], label=model)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_ylabel("$R^2$")
        axis.set_title(f"{phase}: capacidad explicativa por longitud")
        axis.set_xlabel("Bin de longitud de ruta (km)")
        axis.set_xticks(bins_all)
        axis.grid(alpha=0.25)
        axis.legend(title="Modelo")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_r2_{phase.lower()}{output.suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)


def _phase_part(table: pd.DataFrame, phase: str, model: str) -> pd.DataFrame:
    """Return one ordered phase/model series for the thesis-oriented plots."""
    return (
        table.loc[(table["phase"] == phase) & (table["model"] == model)]
        .sort_values("bin_km")
        .reset_index(drop=True)
    )


def _plot_p0_baseline(table: pd.DataFrame, output: Path) -> None:
    """Show the baseline pattern before adding any phase-specific attribute."""
    colors = {"GAT": "#4c78a8", "GATv2": "#e45756"}
    for model in ("GAT", "GATv2"):
        fig, axis = plt.subplots(figsize=(8.8, 4.6))
        part = _phase_part(table, "P0", model)
        axis.plot(
            part["bin_km"], part["mae_s"], marker="o", markersize=6,
            linewidth=2.6, color=colors[model], label="P0",
        )
        axis.fill_between(part["bin_km"], 0, part["mae_s"], color=colors[model], alpha=0.10)
        axis.set_title(model)
        axis.set_xlabel("Longitud de la ruta (km)")
        axis.set_xticks(part["bin_km"])
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left")
        axis.set_ylabel("Error medio absoluto (s)")
        axis.set_title(f"Prueba P0: patrón de referencia · {model}")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_{model.lower()}{output.suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)


def _plot_p1_curve_type_comparison(table: pd.DataFrame, output: Path) -> None:
    """Contrast P1 with P0 while keeping the same length bins visible."""
    for model in ("GAT", "GATv2"):
        fig, axis = plt.subplots(figsize=(8.8, 4.6))
        baseline = _phase_part(table, "P0", model)
        current = _phase_part(table, "P1", model)
        axis.plot(
            baseline["bin_km"], baseline["mae_s"], marker="o", linestyle="--",
            linewidth=2.0, color="#8d99ae", label="P0",
        )
        axis.plot(
            current["bin_km"], current["mae_s"], marker="o", linewidth=2.7,
            color="#2a9d8f", label="P1 con curve_type",
        )
        axis.fill_between(
            baseline["bin_km"], baseline["mae_s"], current["mae_s"],
            where=current["mae_s"].to_numpy() <= baseline["mae_s"].to_numpy(),
            color="#2a9d8f", alpha=0.16,
        )
        axis.set_title(model)
        axis.set_xlabel("Longitud de la ruta (km)")
        axis.set_xticks(baseline["bin_km"])
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left")
        axis.set_ylabel("Error medio absoluto (s)")
        axis.set_title(f"Prueba P1: P0 frente a P1 por longitud · {model}")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_{model.lower()}{output.suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)


def _aggregate_stress(stress: pd.DataFrame) -> pd.DataFrame:
    weighted: list[dict[str, object]] = []
    for keys, group in stress.groupby(["factor", "stratum", "phase", "model"], sort=False):
        weights = group["n_routes"].to_numpy(dtype=float)
        weighted.append(
            {
                "factor": keys[0], "stratum": keys[1], "phase": keys[2], "model": keys[3],
                "n_routes": int(weights.sum()),
                "n_km_strata": int(group["km"].nunique()),
                "delta_mae_s": float(np.average(group["delta_vs_p0_same_model_mae_s"], weights=weights)),
            }
        )
    return pd.DataFrame(weighted)


def _plot_parameter_stress(stress: pd.DataFrame, output: Path) -> None:
    aggregate = _aggregate_stress(stress)
    factors = ("curvatura_codificada", "densidad_contextual")
    phases = ("P1", "P2", "P3")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    for axis, factor in zip(axes, factors):
        part = aggregate.loc[(aggregate["factor"] == factor) & (aggregate["model"] == "GAT")]
        strata = list(part["stratum"].drop_duplicates())
        x = np.arange(len(strata))
        width = 0.24
        for offset, phase, color in zip((-width, 0, width), phases, ("#4c78a8", "#59a14f", "#f28e2b")):
            value = part.loc[part["phase"].eq(phase)].set_index("stratum").reindex(strata)
            axis.bar(x + offset, value["delta_mae_s"], width, label=phase, color=color)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, strata, rotation=12, ha="right")
        axis.set_title("curve_type" if factor.startswith("curvatura") else "Densidades")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Cambio de la discrepancia (s; negativo mejora)")
    axes[1].legend(title="Prueba")
    fig.suptitle("Comparación por distancia dentro de grupos comparables (GAT)")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_p2_density_evidence(
    bins: pd.DataFrame, stress: pd.DataFrame, output: Path
) -> None:
    """Compare P2 with P0, P1, and P3 in three aligned MAE-delta panels."""
    colors = {"GAT": "#4c78a8", "GATv2": "#e45756"}
    _plot_phase_mae_comparisons(
        bins, "P2", ("P0", "P1", "P3"), output,
        colors=colors,
    )


def _plot_p3_combined_evidence(
    bins: pd.DataFrame, stress: pd.DataFrame, output: Path
) -> None:
    """Compare P3 with P0, P1, and P2 in three aligned MAE-delta panels."""
    colors = {"GAT": "#4c78a8", "GATv2": "#e45756"}
    _plot_phase_mae_comparisons(
        bins, "P3", ("P0", "P1", "P2"), output,
        colors=colors,
    )


def _plot_phase_mae_comparisons(
    bins: pd.DataFrame,
    phase: str,
    references: tuple[str, ...],
    output: Path,
    *,
    colors: dict[str, str],
) -> None:
    """Plot phase-minus-reference MAE by length bin for both architectures."""
    figure, axes = plt.subplots(
        len(references), 1, figsize=(10.4, 9.6), sharex=True,
        constrained_layout=True,
    )
    if len(references) == 1:
        axes = (axes,)
    bins_by_phase = {
        (candidate, model): _phase_part(bins, candidate, model).set_index("bin_km")
        for candidate in (phase, *references)
        for model in colors
    }
    length_bins = sorted(float(value) for value in bins["bin_km"].unique())
    x = np.arange(len(length_bins), dtype=float)
    width = 0.36
    for axis, reference in zip(axes, references):
        for offset, model in ((-width / 2, "GAT"), (width / 2, "GATv2")):
            tested = bins_by_phase[(phase, model)]["mae_s"].reindex(length_bins)
            baseline = bins_by_phase[(reference, model)]["mae_s"].reindex(length_bins)
            delta = (tested - baseline).to_numpy(dtype=float)
            axis.bar(x + offset, delta, width=width, label=model, color=colors[model])
        axis.axhline(0, color="#333333", linewidth=0.9)
        axis.set_title(f"{phase} frente a {reference}", loc="left", fontsize=11, pad=5)
        axis.set_ylabel("ΔMAE (s)")
        axis.set_xticks(x, [f"{value:g}" for value in length_bins])
        axis.grid(axis="y", alpha=0.23)
    axes[-1].set_xlabel("Bin de longitud de la ruta (km)")
    axes[0].legend(title="Arquitectura", ncol=2, loc="upper right", frameon=False)
    figure.suptitle(
        f"Cambios de MAE para {phase} frente a las otras pruebas\n"
        "Valores negativos favorecen la prueba evaluada",
        fontsize=14,
    )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def _plot_acceptability_criterion(summary: pd.DataFrame, output: Path) -> None:
    """Save one threshold chart for each component of the contextual screen."""
    data = summary.loc[
        summary["scope_type"].eq("network")
        & summary["criterion_applicable"].astype(bool)
    ].copy()
    phases = ("P0", "P1", "P2", "P3")
    metrics = (
        ("mape_pct", SCENARIO_MAX_MAPE_PCT, "MAPE (%)", "Límite: 10 %", 1.0),
        ("p90_ape_pct", SCENARIO_MAX_P90_APE_PCT, "P90 del APE (%)", "Límite: 20 %", 1.0),
        (
            "within_10pct_share",
            SCENARIO_MIN_ROUTES_WITHIN_ACCEPTABLE_BAND,
            "Rutas con APE ≤ 10 % (%)",
            "Mínimo: 80 %",
            100.0,
        ),
    )
    colors = {"GAT": "#4c78a8", "GATv2": "#e45756"}
    for metric, limit, title, line_label, multiplier in metrics:
        fig, axis = plt.subplots(figsize=(8.8, 4.6))
        width = 0.34
        positions = np.arange(len(phases), dtype=float)
        for offset, model in ((-width / 2, "GAT"), (width / 2, "GATv2")):
            values = (
                data.loc[data["model"].eq(model)]
                .set_index("phase")[metric]
                .reindex(phases)
                .mul(multiplier)
            )
            axis.bar(positions + offset, values, width, color=colors[model], label=model)
        axis.axhline(limit * multiplier, color="#333333", linestyle="--", linewidth=1.2, label=line_label)
        axis.set_title(title)
        axis.set_xticks(positions, phases)
        axis.grid(axis="y", alpha=0.24)
        axis.legend(fontsize=8)
        axis.set_ylabel("Porcentaje (%)")
        fig.tight_layout()
        fig.savefig(output.with_name(f"{output.stem}_{metric}{output.suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)


def _plot_acceptability_criterion_pil(summary: pd.DataFrame, output: Path) -> None:
    """Pillow fallback that exports one chart for each contextual criterion."""
    if Image is None or ImageDraw is None or ImageFont is None:
        return
    data = summary.loc[
        summary["scope_type"].eq("network")
        & summary["criterion_applicable"].astype(bool)
    ]
    phases = ("P0", "P1", "P2", "P3")
    panels = (
        ("mape_pct", 1.0, 10.0, 20.0, "MAPE (%)", "Límite: 10 %"),
        ("p90_ape_pct", 1.0, 20.0, 30.0, "P90 del APE (%)", "Límite: 20 %"),
        ("within_10pct_share", 100.0, 80.0, 100.0, "Rutas con APE ≤ 10 % (%)", "Mínimo: 80 %"),
    )
    width, height = 900, 690
    scale = 2
    try:
        regular = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 15 * scale)
        bold = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 18 * scale)
        title_font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 26 * scale)
    except OSError:
        regular = ImageFont.load_default()
        bold = regular
        title_font = regular

    def text(x: float, y: float, value: str, font=regular, anchor: str = "mm", fill: str = "#222222") -> None:
        draw.text((int(x * scale), int(y * scale)), value, font=font, anchor=anchor, fill=fill)

    def dashed_line(x0: float, y: float, x1: float) -> None:
        x = x0
        while x < x1:
            end = min(x + 10, x1)
            draw.line((int(x * scale), int(y * scale), int(end * scale), int(y * scale)), fill="#333333", width=2 * scale)
            x += 16

    colors = {"GAT": "#4c78a8", "GATv2": "#e45756"}
    for metric, multiplier, limit, maximum, title, limit_label in panels:
        image = Image.new("RGB", (width * scale, height * scale), "white")
        draw = ImageDraw.Draw(image)
        left, right = 28, width - 28
        top, bottom = 94, 560
        axis_left, axis_right = left + 60, right - 14
        text(width / 2, 28, title, title_font, anchor="mt")
        for tick in range(5):
            value = maximum * tick / 4
            y = bottom - (bottom - top) * value / maximum
            draw.line((int(axis_left * scale), int(y * scale), int(axis_right * scale), int(y * scale)), fill="#dddddd", width=1 * scale)
            text(axis_left - 10, y, f"{value:.0f}", regular, anchor="rm", fill="#555555")
        limit_y = bottom - (bottom - top) * limit / maximum
        dashed_line(axis_left, limit_y, axis_right)
        text(axis_right - 4, limit_y - 13, limit_label, regular, anchor="rs", fill="#333333")
        group_width = (axis_right - axis_left) / len(phases)
        bar_width = 20
        for phase_index, phase in enumerate(phases):
            center = axis_left + group_width * (phase_index + 0.5)
            text(center, bottom + 24, phase, regular)
            for offset, model in ((-12, "GAT"), (12, "GATv2")):
                matches = data.loc[data["phase"].eq(phase) & data["model"].eq(model), metric]
                if matches.empty:
                    continue
                value = float(matches.iloc[0]) * multiplier
                bar_top = bottom - (bottom - top) * value / maximum
                x0, x1 = center + offset - bar_width / 2, center + offset + bar_width / 2
                draw.rectangle((int(x0 * scale), int(bar_top * scale), int(x1 * scale), int(bottom * scale)), fill=colors[model])
                text(center + offset, bar_top - 13, f"{value:.1f}", regular, fill=colors[model])
        draw.line((int(axis_left * scale), int(top * scale), int(axis_left * scale), int(bottom * scale)), fill="#444444", width=1 * scale)
        draw.line((int(axis_left * scale), int(bottom * scale), int(axis_right * scale), int(bottom * scale)), fill="#444444", width=1 * scale)

        legend_y = 615
        x = 250
        for model in ("GAT", "GATv2"):
            draw.rectangle((int(x * scale), int((legend_y - 8) * scale), int((x + 20) * scale), int((legend_y + 8) * scale)), fill=colors[model])
            text(x + 30, legend_y, model, regular, anchor="lm")
            x += 140
        dashed_line(x, legend_y, x + 42)
        text(x + 54, legend_y, "Umbral del criterio", regular, anchor="lm")
        output.parent.mkdir(parents=True, exist_ok=True)
        image.resize((width, height), Image.Resampling.LANCZOS).save(
            output.with_name(f"{output.stem}_{metric}{output.suffix}")
        )


def generate_validation_report(
    outputs_dir: Path = Path("src/outputs"),
    lima_nodes_path: Path = Path("src/data/processedLima/nodes.csv"),
    nyc_edges_path: Path = Path("src/data/processed/graph/edges.csv"),
    nyc_stop_times_path: Path = Path("src/data/rawNYC/stop_times.csv"),
) -> ValidationPaths:
    """Generate validation evidence from frozen files; never writes inputs."""
    outputs_dir = Path(outputs_dir)
    source_paths = {
        (phase, model): outputs_dir / (
            filename.replace("gat.csv", "gatv2.csv") if model == "gatv2" else filename
        )
        for phase, filename in PHASE_FILES.items()
        for model in MODELS
    }
    routes = {key: _read_routes(path) for key, path in source_paths.items()}
    _validate_aligned_routes(routes)

    attributes = _route_attributes(routes[("p0", "gat")], lima_nodes_path)
    cohort = _merge_phase_predictions(routes, attributes)
    stress = _parameter_stress_table(cohort)
    stress_summary = _aggregate_stress(stress)
    nyc_windows = _nyc_observed_windows(nyc_edges_path, nyc_stop_times_path)
    external = _external_scale_table(cohort, nyc_windows)
    internal = _internal_exact_km_performance(cohort)
    phase_bins = _phase_bin_performance(routes)
    route_acceptability, acceptability_summary = _route_acceptability_tables(routes)
    if external["km"].nunique() != len(EXACT_KM):
        raise ValueError("La cobertura NYC-Lima no incluye todos los kilómetros 1--10.")

    output_dir = outputs_dir / "lima" / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = ValidationPaths(
        output_dir=output_dir,
        internal_performance=output_dir / "lima_exact_km_scenario_performance.csv",
        phase_bin_performance=output_dir / "p0_p3_performance_by_length_bin.csv",
        route_acceptability=output_dir / "route_level_acceptability.csv",
        route_acceptability_summary=output_dir / "route_acceptability_summary.csv",
        external_by_km=output_dir / "nyc_targets_vs_lima_predictions_by_km.csv",
        parameter_stress=output_dir / "p1_p3_parameter_stress.csv",
        parameter_stress_summary=output_dir / "p1_p3_parameter_stress_summary.csv",
        external_figure=output_dir / "nyc_targets_vs_lima_predictions_by_km.png" if plt is not None else None,
        phase_bin_figure=output_dir / "p0_p3_performance_by_length_bin.png" if plt is not None else None,
        stress_figure=output_dir / "p1_p3_parameter_stress.png" if plt is not None else None,
        p0_figure=output_dir / "p0_baseline_by_length.png" if plt is not None else None,
        p1_figure=output_dir / "p1_curve_type_by_length.png" if plt is not None else None,
        p2_figure=output_dir / "p2_density_evidence.png" if plt is not None else None,
        p3_figure=output_dir / "p3_combined_evidence.png" if plt is not None else None,
        criterion_figure=output_dir / "route_acceptability_criterion.png" if (plt is not None or Image is not None) else None,
        audit=output_dir / "validation_audit.json",
    )
    internal.to_csv(paths.internal_performance, index=False, float_format="%.6f")
    phase_bins.to_csv(paths.phase_bin_performance, index=False, float_format="%.6f")
    route_acceptability.to_csv(paths.route_acceptability, index=False, float_format="%.6f")
    acceptability_summary.to_csv(
        paths.route_acceptability_summary, index=False, float_format="%.6f"
    )
    external.to_csv(paths.external_by_km, index=False, float_format="%.6f")
    stress.to_csv(paths.parameter_stress, index=False, float_format="%.6f")
    stress_summary.to_csv(paths.parameter_stress_summary, index=False, float_format="%.6f")
    figure_paths = (
        (external, paths.external_figure, _plot_external_scale),
        (phase_bins, paths.phase_bin_figure, _plot_phase_bin_performance),
        (stress, paths.stress_figure, _plot_parameter_stress),
        (phase_bins, paths.p0_figure, _plot_p0_baseline),
        (phase_bins, paths.p1_figure, _plot_p1_curve_type_comparison),
        (phase_bins, paths.p2_figure, _plot_p2_density_evidence),
        (phase_bins, paths.p3_figure, _plot_p3_combined_evidence),
    )
    if plt is not None:
        for table, figure_path, plotter in figure_paths:
            if plotter in {_plot_p2_density_evidence, _plot_p3_combined_evidence}:
                plotter(phase_bins, stress, figure_path)
            else:
                plotter(table, figure_path)
        _plot_acceptability_criterion(acceptability_summary, paths.criterion_figure)
    elif Image is not None:
        _plot_acceptability_criterion_pil(acceptability_summary, paths.criterion_figure)

    audit = {
        "mode": "read_only_validation_from_frozen_all_routes",
        "input_sha256": {str(path): _sha256(path) for path in source_paths.values()},
        "route_population": int(len(routes[("p0", "gat")])),
        "exact_km_tolerance_km": EXACT_KM_TOLERANCE,
        "lima_routes_in_1_to_10_km_cohort": int(len(cohort)),
        "lima_routes_exact_5_km": int(cohort["exact_km"].eq(5).sum()),
        "lima_routes_exact_10_km": int(cohort["exact_km"].eq(10).sum()),
        "nyc_window_selection": "one observed target-only window per trip and km",
        "nyc_max_window_km": MAX_NYC_KM,
        "nyc_trips_at_5_km": int(nyc_windows.loc[nyc_windows["km"].eq(5), "trip_uid"].nunique()),
        "nyc_trips_at_10_km": int(nyc_windows.loc[nyc_windows["km"].eq(10), "trip_uid"].nunique()),
        "alignment_checked": True,
        "route_acceptability": {
            "comparison_target": "projected Lima travel-time target transferred from NYC data",
            "full_trip_scope": FULL_TRIP_ROUTE_TYPE,
            "transfer_connectors": (
                "retained route-by-route but not classified as complete passenger trips; "
                "their target uses a fixed connector-time formula"
            ),
            "route_bands_ape_pct": {
                "within_acceptable_band_up_to": ROUTE_ACCEPTABLE_APE_PCT,
                "review_band_up_to": ROUTE_REVIEW_APE_PCT,
                "above_review_band": f">{ROUTE_REVIEW_APE_PCT}",
            },
            "scenario_gate": {
                "mape_pct_at_most": SCENARIO_MAX_MAPE_PCT,
                "p90_ape_pct_at_most": SCENARIO_MAX_P90_APE_PCT,
                "routes_within_10pct_minimum_share": (
                    SCENARIO_MIN_ROUTES_WITHIN_ACCEPTABLE_BAND
                ),
                "status": (
                    "study-defined preliminary-planning screen, not an operating "
                    "standard or a universal GAT/GATv2 threshold"
                ),
            },
            "r2_interpretation": (
                "reported for groups only; not a per-route acceptance limit"
            ),
            "feature_extension_reading": (
                "P3 is compared with P2 using paired changes in MAE, MAPE, P90 APE, "
                "within-10-percent route share, and R2; retain the added feature "
                "as a planning improvement only when the aggregate screen is met, "
                "paired MAE decreases, and route coverage and P90 error do not "
                "worsen. This is a descriptive study rule, not a significance test."
            ),
            "outputs": {
                "route_level": str(paths.route_acceptability),
                "group_summary": str(paths.route_acceptability_summary),
            },
        },
        "figures": {
            "generated": plt is not None,
            "reason_skipped": None if plt is not None else "matplotlib is unavailable",
            "criterion_figure_generated": paths.criterion_figure is not None,
        },
        "length_bin_analysis": (
            "RMSE, MAE, sesgo y R2 por bins preexistentes de tol_prox para P0--P3; "
            "usa targets proyectados de Lima y es evidencia interna de ablation."
        ),
        "parameter_stress_baseline": "Cada salida P1--P3 se contrasta contra P0 de la misma arquitectura.",
        "curve_label_refresh": {
            "source": "current curve_type labels in processed Lima edges.csv",
            "route_curve_sequences_match_current_edges": True,
            "predictions_retrained": False,
            "interpretation": (
                "P1--P3 route curve annotations were rebuilt from current edge labels; "
                "existing targets and predictions were retained. Curve-stratified "
                "results therefore describe current groups of saved predictions and "
                "do not estimate the effect of retraining with the revised labels."
            ),
        },
        "warning": (
            "Las rutas reutilizan aristas; los estratos son comparaciones descriptivas y no observaciones independientes. "
            "curve_type es una clasificación manual del grafo de Lima y no una medida calibrada de curvatura. "
            "Los umbrales de aceptabilidad son criterios contextuales del estudio y comparan contra "
            "el objetivo proyectado, no contra tiempos observados en Lima."
        ),
    }
    paths.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--lima-nodes", type=Path, default=Path("src/data/processedLima/nodes.csv"))
    parser.add_argument("--nyc-edges", type=Path, default=Path("src/data/processed/graph/edges.csv"))
    parser.add_argument("--nyc-stop-times", type=Path, default=Path("src/data/rawNYC/stop_times.csv"))
    args = parser.parse_args()
    for name, value in generate_validation_report(
        args.outputs_dir, args.lima_nodes, args.nyc_edges, args.nyc_stop_times
    ).__dict__.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
