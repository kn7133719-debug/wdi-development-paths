import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline


class FormulaAndInvariantTests(unittest.TestCase):
    def test_window_selects_longest_contiguous_coverage_qualified_span(self):
        rows = []
        counts = {1990: 3, 1991: 3, 1992: 3, 1993: 1, 1994: 3, 1995: 3, 1996: 3}
        for year, n in counts.items():
            for i in range(n):
                rows.append({"iso3": f"C{i:02d}", "year": year, "gdp_ppp": 1000+i, "life_expectancy": 60+i})
        start, end, coverage = pipeline.select_window(pd.DataFrame(rows), min_coverage=.5, min_economies=2, minimum_years=3)
        self.assertEqual((start, end), (1994, 1996))
        self.assertEqual(coverage.loc[coverage.year.eq(1993), "paired_economies"].iloc[0], 1)

    def test_ols_recovers_known_slope(self):
        x = np.column_stack([np.ones(5), np.arange(5, dtype=float)])
        y = 2 + 3*np.arange(5, dtype=float)
        result = pipeline._regression(x, y)
        self.assertAlmostEqual(result["coef"][0], 2.0, places=9)
        self.assertAlmostEqual(result["coef"][1], 3.0, places=9)

    def test_cluster_robust_result_has_finite_standard_error(self):
        x = np.column_stack([np.ones(8), np.arange(8, dtype=float)])
        y = 1 + .4*np.arange(8, dtype=float) + np.array([-.2, .1, .15, -.1, .05, -.05, .2, -.15])
        groups = np.array(["A", "A", "B", "B", "C", "C", "D", "D"])
        result = pipeline._regression(x, y, groups)
        self.assertTrue(np.isfinite(result["se"]).all())
        self.assertEqual(result["n"], 8)

    def test_non_country_aggregate_regions_are_not_kept(self):
        raw = pd.DataFrame({"iso3": ["USA", "AFE", "XXY", "AB"], "region_id": ["NAC", "NA", "NAC", "NAC"]})
        keep = raw[(raw.region_id != "NA") & raw.iso3.astype(str).str.fullmatch(r"[A-Z]{3}")]
        self.assertEqual(keep.iso3.tolist(), ["USA", "XXY"])


if __name__ == "__main__":
    unittest.main()
