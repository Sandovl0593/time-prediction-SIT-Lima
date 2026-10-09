import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p0_analysis import _resolve_plot_scale


def _frame(max_time: float, length_max: float = 50.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [0.0, max_time],
            "pred": [0.0, max_time],
            "length_real_km": [0.0, length_max],
        }
    )


class PlotScaleTest(unittest.TestCase):
    def test_reference_plot_scale_is_fixed_from_p0_baseline(self) -> None:
        p0_reference = {"GAT": _frame(120.0), "GATv2": _frame(110.0)}
        phase_data = {"GAT": _frame(200.0), "GATv2": _frame(210.0)}

        scale = _resolve_plot_scale(phase_data, reference_data=p0_reference)

        self.assertEqual(scale["time_min"], 0.0)
        self.assertEqual(scale["time_max"], 120.0)
        self.assertEqual(scale["length_vmin"], 0.0)
        self.assertEqual(scale["length_vmax"], 50.0)


if __name__ == "__main__":
    unittest.main()
