"""Calcula el reporte reproducible de la prueba P0 desde predicciones CSV.

P0 evalúa la configuración base con las rutas que tienen simultáneamente
objetivo y predicción cubiertos. El reporte describe target--pred por modelo y
por bin de kilometraje, sin usar indicadores de curvatura o densidad.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd

SRC_PATH = Path(__file__).resolve().parent.parent

DEFAULT_GAT_PATH = SRC_PATH / "outputs/p3_all_routes_gat.csv"
DEFAULT_GATV2_PATH = SRC_PATH / "outputs/p3_all_routes_gatv2.csv"
REQUIRED_COLUMNS = {"target", "tol_prox", "has_target", "covered"}
TEST_PHASES = ("p0", "p1", "p2", "p3")
TestPhase = Literal["p0", "p1", "p2", "p3"]


def normalize_test_phase(test_p: str) -> TestPhase:
    """Validate and normalize the analysis phase without changing input sources."""
    normalized = str(test_p).strip().lower()
    if normalized not in TEST_PHASES:
        valid_phases = ", ".join(TEST_PHASES)
        raise ValueError(f"test_p debe ser uno de: {valid_phases}; recibido: {test_p!r}")
    return cast(TestPhase, normalized)


def default_output_path(test_p: str = "p0") -> Path:
    """Return the standard metrics path for a supported analysis phase."""
    phase = normalize_test_phase(test_p)
    return SRC_PATH / phase / f"{phase}_metrics.csv"


def _as_boolean(series: pd.Series) -> pd.Series:
    """Interpret boolean CSV columns without treating the string 'False' as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    normalized = series.astype("string").str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "si", "sí"})


def _metrics(frame: pd.DataFrame, prediction_column: str = "pred") -> dict[str, float | int]:
    target = frame["target"].to_numpy(dtype=float)
    prediction = frame[prediction_column].to_numpy(dtype=float)
    residual = prediction - target
    squared_error = float(np.square(residual).sum())
    target_variation = float(np.square(target - target.mean()).sum())
    return {
        "n_routes": len(frame),
        "mean_target_s": float(target.mean()),
        "mean_prediction_s": float(prediction.mean()),
        "mean_bias_s": float(residual.mean()),
        "rmse_s": float(np.sqrt(np.mean(np.square(residual)))),
        "mae_s": float(np.mean(np.abs(residual))),
        "mape_pct": float(np.mean(np.abs(residual) / np.maximum(np.abs(target), 1e-12)) * 100),
        "r2": float(1 - squared_error / target_variation) if target_variation else float("nan"),
    }


def load_valid_predictions(
    predictions_path: Path,
    prediction_column: str = "pred",
    test_p: str = "p0",
) -> pd.DataFrame:
    """Load covered phase rows with finite target and prediction values."""
    phase = normalize_test_phase(test_p)
    predictions_path = Path(predictions_path)
    data = pd.read_csv(predictions_path, low_memory=False)
    missing = (REQUIRED_COLUMNS | {prediction_column}).difference(data.columns)
    if missing:
        raise ValueError(f"{predictions_path}: faltan columnas {sorted(missing)}")

    target = pd.to_numeric(data["target"], errors="coerce")
    prediction = pd.to_numeric(data[prediction_column], errors="coerce")
    valid = data.loc[
        _as_boolean(data["has_target"])
        & _as_boolean(data["covered"])
        & np.isfinite(target)
        & np.isfinite(prediction)
    ].copy()
    valid["target"] = target.loc[valid.index]
    valid[prediction_column] = prediction.loc[valid.index]
    if valid.empty:
        raise ValueError(
            f"{predictions_path}: no hay filas {phase.upper()} cubiertas con target y "
            f"{prediction_column} finitos"
        )
    return valid


def evaluate_predictions(
    predictions_path: Path,
    model: str,
    prediction_column: str = "pred",
    test_p: str = "p0",
) -> pd.DataFrame:
    """Return global and per-bin metrics for one analysis phase."""
    phase = normalize_test_phase(test_p)
    valid = load_valid_predictions(predictions_path, prediction_column, phase)

    rows = [{"model": model, "bin_km": "global", **_metrics(valid, prediction_column)}]
    for bin_km, group in valid.groupby("tol_prox", sort=True):
        rows.append(
            {
                "model": model,
                "bin_km": float(bin_km),
                **_metrics(group, prediction_column),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gat", type=Path, default=DEFAULT_GAT_PATH, help="CSV de rutas GAT para P0")
    parser.add_argument("--gatv2", type=Path, default=DEFAULT_GATV2_PATH, help="CSV de rutas GATv2 para P0")
    parser.add_argument("--test-p", choices=TEST_PHASES, default="p0")
    parser.add_argument("--output", type=Path, default=None, help="CSV de resumen que se generará")
    parser.add_argument(
        "--prediction-column",
        default="pred",
        help="Columna que se evaluará como predicción (por ejemplo, pred o sum_edge_predictions_s)",
    )
    args = parser.parse_args()
    output_path = args.output or default_output_path(args.test_p)

    report = pd.concat(
        [
            evaluate_predictions(args.gat, "GAT", args.prediction_column, args.test_p),
            evaluate_predictions(args.gatv2, "GATv2", args.prediction_column, args.test_p),
        ],
        ignore_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, float_format="%.6f")
    print(f"Reporte {args.test_p.upper()} escrito en {output_path} ({len(report)} filas)")


if __name__ == "__main__":
    main()
