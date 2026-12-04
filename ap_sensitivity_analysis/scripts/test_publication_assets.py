# ============================================================
# paper/publication/test_publication_assets.py
# ------------------------------------------------------------
# Purpose:
# - Protect canonical-source hashes and publication transformations.
#
# Scientific protocol:
# - Read saved evidence only; run no experiment or model.
# - Assert representative mixed, negative, and undefined outcomes.
# ============================================================

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEVELOPMENT_ROOT = SCRIPT_DIR.parents[1]
if (SCRIPT_DIR.parent / "canonical").is_dir():
    SOURCE_ROOT = SCRIPT_DIR.parent / "canonical"
elif (DEVELOPMENT_ROOT / "outputs").is_dir():
    SOURCE_ROOT = DEVELOPMENT_ROOT
else:
    raise RuntimeError("Could not locate development outputs or released canonical sources")
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_publication_assets import (  # noqa: E402
    SCENARIO_ORDER,
    build_ap_twin_feature_ablation,
    build_ap_twin_model_performance_table,
    build_decision_fidelity_table,
    build_relocation_example_data,
    build_relocation_other_ap_data,
    build_relocation_table,
    build_scope_table,
    build_training_protocol_table,
    load_source_manifest,
    verify_sources,
)


class PublicationEvidenceTests(unittest.TestCase):
    """Focused checks for source integrity and evidence-preserving extraction."""

    @classmethod
    def setUpClass(cls) -> None:
        manifest = load_source_manifest(SCRIPT_DIR / "figure_table_source_index.csv")
        cls.sources = verify_sources(SOURCE_ROOT, manifest)
        cls.model_performance = build_ap_twin_model_performance_table(cls.sources)
        cls.feature_ablation = build_ap_twin_feature_ablation(cls.sources)
        cls.protocol = build_training_protocol_table(cls.sources)
        cls.scope = build_scope_table(cls.sources)
        cls.decision = build_decision_fidelity_table(cls.sources)
        cls.relocation = build_relocation_table(cls.sources)
        cls.relocation_examples = build_relocation_example_data(cls.sources)
        cls.relocation_other_aps = build_relocation_other_ap_data(
            cls.sources, cls.relocation_examples
        )

    def test_scope_retains_all_scenarios_and_office_abstention(self) -> None:
        self.assertEqual(self.scope["scenario"].tolist(), SCENARIO_ORDER)
        office = self.scope[self.scope["scenario"] == "office"].iloc[0]
        self.assertEqual(office["relocation_decision"], "no_validation_selected_relocation")
        self.assertEqual(int(office["n_APs"]), 3)

    def test_training_protocol_preserves_fixed_model_counts(self) -> None:
        scale = dict(zip(self.protocol["stage"], self.protocol["scale"], strict=True))
        self.assertEqual(scale["Held-out AP prediction"], "340 fits")
        self.assertEqual(scale["Prediction at a new AP coordinate"], "340 fits")
        self.assertEqual(scale["Link availability ladder"], "1,360 fits")
        self.assertEqual(scale["Joint state + magnitudes"], "510 fits")
        self.assertEqual(
            scale["Link propagation"], "125 combinations per scenario; 9,604 draws each"
        )

    def test_previous_ap_twin_model_table_uses_geometry_results_only(self) -> None:
        self.assertEqual(len(self.model_performance), 10)
        self.assertEqual(set(self.model_performance["target"]), {"RSS", "RTT"})
        self.assertEqual(
            set(self.model_performance["model_display"]),
            {
                "Hybrid CNN-LAMS",
                "GraphSAGE",
                "Gaussian MLP",
                "Random Forest",
                "XGB-WallContext",
            },
        )
        self.assertEqual(set(self.model_performance["n_seeds"].astype(int)), {5})
        self.assertEqual(
            set(self.model_performance["n_total_min"].astype(int)), {1640, 1641}
        )
        xgb_rss = self.model_performance[
            (self.model_performance["target"] == "RSS")
            & (self.model_performance["model_display"] == "XGB-WallContext")
        ].iloc[0]
        xgb_rtt = self.model_performance[
            (self.model_performance["target"] == "RTT")
            & (self.model_performance["model_display"] == "XGB-WallContext")
        ].iloc[0]
        self.assertAlmostEqual(float(xgb_rss["RMSE_macro"]), 3.593687382150411)
        self.assertAlmostEqual(float(xgb_rss["MAE_macro"]), 2.8435041373418626)
        self.assertAlmostEqual(float(xgb_rss["P95_macro"]), 6.761337048938917)
        self.assertAlmostEqual(float(xgb_rtt["RMSE_macro"]), 0.9278590117707898)
        self.assertAlmostEqual(float(xgb_rtt["MAE_macro"]), 0.6520382296371694)
        self.assertAlmostEqual(float(xgb_rtt["P95_macro"]), 1.6732386862531758)

    def test_xgboost_feature_ablation_is_the_fixed_geometry_ladder(self) -> None:
        self.assertEqual(len(self.feature_ablation), 6)
        self.assertEqual(set(self.feature_ablation["target"]), {"RSS", "RTT"})
        self.assertEqual(
            set(self.feature_ablation["model"]),
            {"XGB_GEOM_ONLY", "XGB_WALL_OBS", "XGB_WALL_CONTEXT"},
        )
        self.assertEqual(
            self.feature_ablation[self.feature_ablation["target"] == "RSS"]
            .sort_values("representation_order")["feature_count"]
            .astype(int)
            .tolist(),
            [9, 13, 21],
        )
        self.assertEqual(set(self.feature_ablation["n_seeds"].astype(int)), {5})
        rss = self.feature_ablation[
            self.feature_ablation["target"] == "RSS"
        ].sort_values("representation_order")
        rtt = self.feature_ablation[
            self.feature_ablation["target"] == "RTT"
        ].sort_values("representation_order")
        np.testing.assert_allclose(
            rss["RMSE_macro_mean"].to_numpy(),
            [3.6952411081836942, 3.612184572668494, 3.593687382150411],
        )
        np.testing.assert_allclose(
            rtt["RMSE_macro_mean"].to_numpy(),
            [0.9284165816411434, 0.9310826967985737, 0.92785901177079],
        )

    def test_decision_table_preserves_disagreement_and_undefined_cases(self) -> None:
        lecture = self.decision[
            (self.decision["scenario"] == "lecture_theatre")
            & (self.decision["branch"] == "HYBRID")
        ].iloc[0]
        corridor = self.decision[
            (self.decision["scenario"] == "corridor")
            & (self.decision["branch"] == "HYBRID")
        ].iloc[0]
        office = self.decision[
            (self.decision["scenario"] == "office")
            & (self.decision["branch"] == "HYBRID")
        ].iloc[0]
        self.assertFalse(bool(lecture["individual_top_agreement"]))
        self.assertFalse(bool(corridor["pair_top_agreement"]))
        self.assertEqual(office["individual_spearman_status"], "undefined_constant_sensitivity")
        self.assertTrue(np.isnan(office["individual_spearman_rho"]))

    def test_relocation_table_retains_mixed_official_evidence(self) -> None:
        building = self.relocation[self.relocation["scenario"] == "building"].iloc[0]
        office2 = self.relocation[self.relocation["scenario"] == "office2"].iloc[0]
        apartment = self.relocation[self.relocation["scenario"] == "apartment"].iloc[0]
        office = self.relocation[self.relocation["scenario"] == "office"].iloc[0]
        self.assertAlmostEqual(
            building["official_relocation_minus_twin_origin_RMSE_m_mean"],
            0.013749732921033875,
            places=14,
        )
        self.assertAlmostEqual(
            office2["official_relocation_minus_twin_origin_RMSE_m_mean"],
            0.5593194352760827,
            places=14,
        )
        self.assertAlmostEqual(
            apartment["official_relocation_minus_twin_origin_RMSE_m_mean"],
            -0.2590467381417433,
            places=14,
        )
        self.assertEqual(office["decision_status"], "no_validation_selected_relocation")

    def test_relocation_examples_preserve_complete_frozen_candidate_sets(self) -> None:
        expected = {
            "apartment": (81, 5, (6.432, 2.88), (1.92, 3.36)),
            "corridor": (85, 4, (22.8, 5.4), (24.6, 0.0)),
            "lecture_theatre": (88, 1, (1.8, 5.4), (7.8, 2.4)),
        }
        self.assertEqual(set(self.relocation_examples["scenario"]), set(expected))
        for scenario, (count, ap_id, original, selected) in expected.items():
            rows = self.relocation_examples[
                self.relocation_examples["scenario"] == scenario
            ]
            self.assertEqual(len(rows), count)
            self.assertEqual(int(rows["selected_AP_id"].iloc[0]), ap_id)
            np.testing.assert_allclose(
                rows[["original_x_m", "original_y_m"]].iloc[0].to_numpy(float),
                original,
            )
            np.testing.assert_allclose(
                rows[["selected_x_m", "selected_y_m"]].iloc[0].to_numpy(float),
                selected,
            )
            self.assertEqual(int(rows["is_selected_candidate"].sum()), 1)
            self.assertTrue((rows["heldout_test_delta_vs_measured_m"] < 0).all())
            self.assertTrue((rows["heldout_test_delta_vs_twin_origin_m"] < 0).all())

    def test_relocation_examples_include_all_non_focal_aps(self) -> None:
        expected = {
            "apartment": {2: (3.312, 1.44), 3: (3.36, 5.28), 4: (8.544, 5.904)},
            "corridor": {2: (1.2, 4.5), 3: (10.2, 4.08), 5: (28.8, 3.0)},
            "lecture_theatre": {
                2: (6.0, 5.4),
                3: (11.28, 5.4),
                4: (1.8, 12.6),
                5: (11.4, 12.6),
            },
        }
        self.assertEqual(set(self.relocation_other_aps["scenario"]), set(expected))
        for scenario, coordinates in expected.items():
            rows = self.relocation_other_aps[
                self.relocation_other_aps["scenario"] == scenario
            ].set_index("AP_id_raw")
            self.assertEqual(set(rows.index.astype(int)), set(coordinates))
            for ap_id, expected_xy in coordinates.items():
                np.testing.assert_allclose(
                    rows.loc[ap_id, ["AP_x_m", "AP_y_m"]].to_numpy(float),
                    expected_xy,
                )

    def test_no_composite_decision_score_is_created(self) -> None:
        columns = set(self.scope.columns) | set(self.decision.columns) | set(self.relocation.columns)
        self.assertFalse(any("composite" in column.lower() for column in columns))
        self.assertFalse(any("overall_score" in column.lower() for column in columns))


if __name__ == "__main__":
    unittest.main()
