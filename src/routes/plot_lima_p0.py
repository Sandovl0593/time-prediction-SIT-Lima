"""Genera métricas, rutas multi-línea y pruebas de submuestreo de P0."""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluate_p0 import DEFAULT_GAT_PATH, DEFAULT_GATV2_PATH
from p0_analysis import (
    DEFAULT_SEGMENTS_PER_SIDE,
    DEFAULT_TRANSFER_MAX_KM,
    TEST_PHASES,
    generate_report,
)


def generate_figures(
    outputs_dir: Path = Path("src/outputs"),
    gat_path: Path = DEFAULT_GAT_PATH,
    gatv2_path: Path = DEFAULT_GATV2_PATH,
    transfer_max_km: float = DEFAULT_TRANSFER_MAX_KM,
    segments_per_side: int = DEFAULT_SEGMENTS_PER_SIDE,
    test_p: str = "p1",
) -> dict[str, Path]:
    """Compatibility wrapper for the complete phase reporting pipeline."""
    return generate_report(
        outputs_dir=outputs_dir,
        gat_path=gat_path,
        gatv2_path=gatv2_path,
        transfer_max_km=transfer_max_km,
        segments_per_side=segments_per_side,
        test_p=test_p,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("src/outputs"))
    parser.add_argument("--gat", type=Path, default=DEFAULT_GAT_PATH)
    parser.add_argument("--gatv2", type=Path, default=DEFAULT_GATV2_PATH)
    parser.add_argument("--transfer-max-km", type=float, default=DEFAULT_TRANSFER_MAX_KM)
    parser.add_argument("--segments-per-side", type=int, default=DEFAULT_SEGMENTS_PER_SIDE)
    parser.add_argument("--test-p", choices=TEST_PHASES, default="p1")
    args = parser.parse_args()
    for name, path in generate_figures(
        args.outputs_dir,
        args.gat,
        args.gatv2,
        args.transfer_max_km,
        args.segments_per_side,
        args.test_p,
    ).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
