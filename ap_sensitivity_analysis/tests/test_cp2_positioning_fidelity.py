# ============================================================
# tests/test_cp2_positioning_fidelity.py
# ------------------------------------------------------------
# Purpose:
# - Verify authorized test-link matching and frozen CP1 immutability.
# ============================================================

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_REPO = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from positioning.cp2_data import (  # noqa: E402
    COORDINATE_LINK_KEYS,
    GEOMETRY_TEST_RELATIVE_PATH,
    PREDICTION_RELATIVE_PATH,
    prepare_cp2_test_data,
    validate_prediction_link_matching,
)


EXPECTED_CP1_CONFIG_SHA256 = "19b0fe2e9377cd822ae8c002becd0d8b9263e1a100c86090ed448d74327c21be"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Checkpoint2FidelityTests(unittest.TestCase):
    def test_frozen_cp1_configuration_is_unchanged(self):
        path = WORKSPACE / "outputs" / "cp1" / "frozen_positioning_config.json"
        self.assertEqual(sha256(path), EXPECTED_CP1_CONFIG_SHA256)
        frozen = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(frozen["rss"]["method"], "knn")
        self.assertEqual(frozen["rss"]["k"], 21)
        self.assertEqual(frozen["rtt"]["method"], "nonlinear_least_squares")
        self.assertEqual(frozen["rtt"]["loss"], "linear")
        self.assertAlmostEqual(frozen["hybrid"]["alpha_RSS"], 0.033663064739976226)

    def test_official_test_prediction_links_match_exactly(self):
        predictions = pd.read_csv(REFERENCE_REPO / PREDICTION_RELATIVE_PATH)
        geometry = pd.read_csv(REFERENCE_REPO / GEOMETRY_TEST_RELATIVE_PATH)
        matched = validate_prediction_link_matching(predictions, geometry)
        self.assertEqual(len(matched), 1641)
        self.assertFalse(matched.duplicated(COORDINATE_LINK_KEYS).any())
        np.testing.assert_allclose(matched["RSS_true"], matched["RSS_dBm"], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(matched["RTT_true"], matched["RTT_m"], rtol=0.0, atol=1e-12)

        prepared = prepare_cp2_test_data(REFERENCE_REPO)
        self.assertEqual(prepared.test_rps["rp_key"].nunique(), 285)
        self.assertEqual(set(prepared.twin_rss["rp_key"]), set(prepared.test_rps["rp_key"]))
        self.assertEqual(set(prepared.twin_rtt["rp_key"]), set(prepared.test_rps["rp_key"]))


if __name__ == "__main__":
    unittest.main()

