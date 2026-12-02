"""Compare two frozen nonlinear forecast forms on the same French and German December matches."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from germany_methods import METRICS, evaluate_fixture_windows, germany_games
from transfer_zones import manifest_games


def replay(reference, root, reader, coef):
    original = json.loads(reference.read_text())
    args = SimpleNamespace(**{key: root / value for key, value in original["inputs"].items()})
    calendar = json.loads(args.english_calendar.read_text())
    assert calendar["fit_date_range_utc"][-1] < "2017-12-01"
    fixtures = reader(args.manifest)
    models = {"mlp": coef["england_111"], "calendar_mlp": coef["england_calendar_52"]}
    results = evaluate_fixture_windows(args, fixtures, models)
    assert results["counts"] == original["counts"]
    for name in ("lane_gate", "calendar_lane_gate"):
        for metric in METRICS:
            np.testing.assert_allclose(
                results["scores"][name][metric], original["scores"][name][metric], atol=1.0e-12, rtol=0.0
            )
    arms = ("calendar_lane_gate", "calendar_mlp", "lane_gate", "mlp")
    pairs = ("calendar_lane_gate_over_calendar_mlp", "lane_gate_over_mlp")
    return {
        "reference": str(reference),
        "manifest": str(args.manifest),
        "scoring_matches": results["scoring_games"],
        "counts": results["counts"],
        "scores": {k: results["scores"][k] for k in arms},
        "paired_contrasts": {k: results["contrasts"][k] for k in pairs},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("france-reference", "germany-reference", "root", "nonlinear", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    spec = json.loads(a.nonlinear.read_text())["frozen_fits"]
    d = {
        "design": "Post-hoc comparison of England-fitted 19-parameter lane gate and 179-parameter residual MLP on the previously scored same 40 French and 36 German December 2017 matches. Primary fit is the 52-match English calendar cutoff, additional fit uses all 111 English calibration matches. Both models use identical input information, local rolling histories, actor/OTHER probabilities and within-lane depth. Positive paired values favor the gate.",
        "uncertainty": "10,000 paired match bootstrap draws within each league; pointwise 95% percentile intervals.",
        "english_mlp_coefficients": str(a.nonlinear),
        "France": replay(a.france_reference, a.root, manifest_games, spec),
        "Germany": replay(a.germany_reference, a.root, germany_games, spec),
    }
    a.out.write_text(json.dumps(d, indent=2) + "\n")
