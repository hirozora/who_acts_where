"""Apply the German whole-team scoring code to the same December 2017 French matches."""

import argparse
import json
from pathlib import Path

import numpy as np

from germany_methods import evaluate_fixture_windows
from transfer_zones import manifest_games


def run(args):
    assert args.manifest.name == "France_nontest.json"
    fixtures = manifest_games(args.manifest)
    result = evaluate_fixture_windows(args, fixtures)
    previously = json.loads(args.french_conditional.read_text())
    old_scores = previously["axis_15_and_30"]
    attacking = previously["top5_named"]["attacking_third"]
    old_calendar = json.loads(args.french_calendar.read_text())
    assert result["scoring_games"] == previously["scoring_matches"] == 40
    assert result["counts"]["all_actions"] == old_scores["all_actions"] == 14652
    assert result["counts"]["named_actions"] == old_scores["named_actions"] == 14596
    assert (
        result["counts"]["attacking_third_actions"]
        == attacking["future_actions_including_outside_roster"]
        == 3422
    )
    assert old_calendar["combined"]["named_actions"] == result["counts"]["named_actions"]
    for name, metrics in result["scores"].items():
        if name.startswith("calendar_"):
            prior_nll = old_calendar["combined"]["nll"][name.removeprefix("calendar_")]
        else:
            prior_nll = old_scores["nll"][name]
            np.testing.assert_allclose(
                metrics["named_top5_attacking_third"],
                attacking["coverage_fraction"][name],
                rtol=0,
                atol=1e-12,
            )
        np.testing.assert_allclose(metrics["zone_nll_given_named_person"], prior_nll, rtol=0, atol=1e-12)
    # The actor and OTHER probabilities are identical across spatial models.
    for contrast in result["contrasts"].values():
        expected = (
            contrast["zone_nll_given_named_person"]["gain"]
            * old_scores["named_actions"]
            / old_scores["all_actions"]
        )
        np.testing.assert_allclose(
            contrast["joint_nll_including_other"]["gain"], expected, atol=1e-12, rtol=0
        )
    record = {
        "design": "Same previously examined 40 France_nontest December 2017 matches; subsequent report of the full team-window score using the same evaluator as Germany. France August–November match history and strictly earlier UTC days supply local player and OTHER priors. All eligible team actions count, outside-roster identities are pooled as OTHER with nine zones. No French model fitting.",
        "verification": "Prior named-player NLL for seven methods, named shortlist for the five original models, and the future-action and attacking-third denominators are reproduced within 1e-12. Since actor and OTHER are common, joint gains equal named-zone gains times named coverage.",
        **{
            k: result[k]
            for k in (
                "inputs",
                "metrics",
                "warmup_games",
                "scoring_games",
                "first_scored_date",
                "last_scored_date",
                "counts",
                "bootstrap_seed",
                "scores",
                "contrasts",
                "calendar_sensitivity",
            )
        },
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "data",
        "manifest",
        "english-axis",
        "english-lanes",
        "english-gate",
        "english-controls",
        "english-calendar",
        "french-conditional",
        "french-calendar",
        "out",
    ):
        parser.add_argument("--" + field, type=Path, required=True)
    run(parser.parse_args())
