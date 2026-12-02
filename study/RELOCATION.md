# Relocation record

On 2026-12-02, after the confirmation, this study was copied from
`/home/li/football/onball_participation/ads_research_review/claude_assessment/full_study` to
`/home/li/football/who_acts_where/study`. The original folder was left unchanged.

## What changed

Three inputs were located relative to the original folder's depth. They are now explicit:

| File | Before | After |
|---|---|---|
| `data_pipeline.py` | `RELEASE = ROOT.parents[3]/'scene_regularity_release'` | `RELEASE = Path('/home/li/football/scene_regularity_release')` |
| `data_pipeline.py` | StatsBomb England/France raw cache read from `ROOT.parents[1]/'overnight_confirmation/data/sb_raw'` | all four leagues read from `raw/<revision>/` |
| `fetch_leagues.py` | imported `sb_download` from `ROOT.parents[1]/'overnight_confirmation'` | imports the local `sb_download.py` |

`sb_download.py` was copied unchanged from the earlier overnight run. The StatsBomb England and France raw cache was copied unchanged into `raw/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/{eng,fra}`. README.md now states where each league's raw cache comes from. No model, threshold, manifest, panel, forecast or score changed.

## Verification

Run from this folder on 2026-12-02:

| Check | Command | Result |
|---|---|---|
| Regression tests | `python -m pytest -q` | 16 passed |
| Rebuild from raw, Wyscout England | `python data_pipeline.py wy eng` then `python panels.py wy eng` | all 10 files in `data/wy_eng/` byte-identical to the original study |
| Rebuild from raw, StatsBomb England (uses the relocated raw cache) | `python data_pipeline.py sb eng` then `python panels.py sb eng` | all 11 files in `data/sb_eng/` byte-identical |
| Confirmation score audits | `python audit_scores.py confirm wys --out <tmp>` and the same for `sb` | identical to `results/confirm/audits/recomputed_{wys,sb}.json` |
| Forecast entry point | `../tools/forecast.py` on a Wyscout Italy confirmation window | M1 and M5 tables identical to `results/confirm/wys/core_probs_ita.npz` (maximum absolute difference 0) |

The frozen code is commit `b0a3e8b` and the sealed protocol is commit `5808407`. The relocation edits are in the working tree on top of `5808407`.
