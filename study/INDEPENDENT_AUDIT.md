# Independent checks

## First-half compatibility

The reference uses the Wyscout England raw JSON, the released 266-fixture input manifest and the original input transformations. It reconstructs the first-half event and on-pitch rows, both 15-minute forecast windows, prior-date counts, exposure, per-team role priors, earlier lane histories and OTHER statistics. The original predictor is evaluated using the 19 fresh coefficients and actor pseudo-exposure in `models/core_wys.json`. No past forecasts, checkpoints or score files enter this comparison.

```sh
python validate_study.py legacy --release /home/li/football/scene_regularity_release --data data/wy_eng --model models/core_wys.json --out results/I02_legacy_parity.json
```

After the initial 88 fixtures, all 76,887 joint cell probabilities in the 712 team-windows agree byte for byte between the independently reconstructed compatibility panel and the original-program replay. The target contains 64,910 actions, including 173 assigned to OTHER. There are 154,708 eligible raw first-half action records in the 266 fixtures. Another 1,471 mapped action records lack an attributable player and are excluded from both compatibility inputs.

The main study uses the completed recorded substitution minute, a two-second delivery lag, full prior completed matches and a different hierarchical prior. Against the original definition, four windows have different eligible rosters at a recorded substitution boundary. The other 708 windows have identical named-player recent counts and future cell counts. Their historical counts and pregame priors differ across the two specifications. Total future action counts agree in all 712. The code independently validates every main-study recent and target matrix against its stated query convention. These figures distinguish compatibility of the reconstruction from the measured differences in the main study.

## Timeline and numerical checks

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_study.py inputs --stage dev --provider wys --data data/wy_eng --out results/I04_wys.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_study.py inputs --stage dev --provider sb --data data/sb_eng --out results/I04_sb.json
```

For every evaluation window the independent prior-date event counter agrees with the named players' stored historical counts. For all fixtures on the first, middle and last evaluation dates, the program removes future events, future substitutes, future departures and the unavailable current half's final duration. It rebuilds each feature and compares the new M5 probabilities to the published panel's predictions. Both teams and all four cuts are included. The independent edge fixture tests events exactly at cutoff-2 s, cutoff and cutoff+900 s, substitutions on the delivery boundary and first-half added time. Numerical unit checks cover IPF marginal constraints, 2×2 odds ratios, the reserved OTHER row, padding, bootstrap reproducibility and fixed-seed refits of M6.

## Runtime

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_study.py realtime --provider wys --data data/wy_eng --out results/A2_wys.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_study.py realtime --provider sb --data data/sb_eng --out results/A2_sb.json
```

Single-thread development timings on an Intel Xeon Silver 4210R in milliseconds are shown below. The predictor benchmark uses one team-window per call, 32 warmups and 1,000 measured updates. The event-prefix benchmark rebuilds the current team-window sufficient statistics, candidate roster and feature tensors from in-memory legal event arrays and prior historical aggregates before scoring M5. Each selected current window is timed three times. Neither timing includes upstream delivery, disk I/O or network latency. The study's two seconds are an assumed information delay.

| Provider | Cached statistics to M5, median / p95 | Event prefix to M5, median / p95 | Prefix timing samples |
| --- | ---: | ---: | ---: |
| Wyscout England | 0.587 / 0.689 | 3.202 / 4.789 | 192 |
| StatsBomb England | 0.594 / 0.705 | 2.233 / 2.479 | 384 |

## Independent score reconstruction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit_scores.py dev wys --out results/audit_scores_dev_wys.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit_scores.py dev sb --out results/audit_scores_dev_sb.json
```

Replace `dev` by `confirm` in both the argument and the output names after the frozen run's statistics are available. `audit_scores.py` takes the four stored probability tables directly. It reconstructs both IPF controls with an independently implemented diagonal-scaling algorithm, directly scores the conditional zone probabilities, and averages ties for top-five coverage. It checks every model-window and the reported primary effect estimates and their 5,000-draw whole-match bootstrap intervals in each league and in the equal-league average. The executable verifies H1a/H1b, both IPF directions and StatsBomb's fine-position D5 outcomes. The development run checked 6,864 Wyscout and 2,400 StatsBomb model-window rows.

## D5(c) optional external position source

The prespecified D5(c) use of Transfermarkt required an affirmative license. No separate project license granting ML use was identified. The publisher's terms, section 11.1, restrict automated retrieval and the use of its digital content to train or develop machine-learning systems. This optional arm has no forecast or score. D5(a) and D5(b) use the Wyscout and StatsBomb inputs described in the protocol. [Transfermarkt Terms of Use](https://www.transfermarkt.com/intern/anb)
