# Data contract

Run from this folder with the system `python`. For each pair such as `wy eng`, run `python data_pipeline.py wy eng` then `python panels.py wy eng`. The data folder is `data/wy_eng/`. Provider codes are wy and sb. League codes are eng, fra, ger (Wyscout only), ita and esp. The corrected Wyscout fixtures use UTC dates and StatsBomb uses the published local fixture date. Fit and validation may be subdivided centrally from the chronological cal block.

| Parquet file | Columns |
|---|---|
| fixtures | match_id, date (ISO string), home_id, away_id, split (warmup, cal, dev, confirm) |
| actions | match_id, team_id, player_id, period, sec, seq, mark (string), x, y (percent), z (0–8), primary (bool) |
| roster | match_id, team_id, player_id, role (GK,DF,MD,FW,UNK), position (integer), start_period,start_sec,end_period,end_sec |
| subs | match_id,team_id,entrant,outgoing,period,sec,minute,seq |
| positions | match_id,team_id,player_id,period,sec,position (official StatsBomb integer),reason (start/shift) |
| reds, goals | match_id,team_id,player_id,period,sec |
| halves | match_id,period,end_sec |

All seconds in these tables are period-local. Period 1 and 2 identify halves, and (3,0) is an end-of-match sentinel for roster rows. Substitution changes on Wyscout become effective after the recorded minute has completed, at match second (m+1)×60. Starter position is 0 when unknown. StatsBomb substitutions do not announce a fine position for the entrant. Positions from Tactical Shift become observable only after their timestamp. For a regulation window the 15-minute future is in the same half. Counts use the attacking team's direction, z = 3×depth + lane.

`panel.npz` uses the following ndarray columns. Each window is a team at minute 15, 30, 60 or 75. The 11 named slots sort by numerical player_id. Inactive padding uses ID 0 with active=False. Slot 11 is OTHER with player ID -1, active=True. Wyscout requires a provider-attributed actor, as in the reference event definition. Player ID 0 is excluded before forming targets. Each forecast retains all subsequent qualifying actions of its team within the horizon.

| Columns | Shape and meaning |
|---|---|
| match_id,team_id,date,split,minute | N, numeric IDs and minutes, ISO date and split are Unicode |
| players, roles, position, active | N×12; roles use UNK=0 GK=1 DF=2 MD=3 FW=4; position is announced pregame fine ID, zero unknown |
| history_counts, role_counts | N×12×9 raw strictly earlier-date counts by (team, player) and (team, coarse role); OTHER contains the earlier same-team cutoff-specific outsider counts |
| minutes, role_minutes, prior_games | N×12, historical exposure in minutes including elapsed stoppage within periods, club-role exposure, previous player-match appearances |
| pregame, role_prior, fine_prior | N×12×9 conditional zone probabilities. Smoothing: league role with 1 pseudo-action/cell, club role with 30, player with 30. Fine prior reweights the personal prior by the ratio of previously observed specific-start-position and role distributions, smoothed with 30. Unknown fine positions preserve pregame |
| base_share,role_share | N×12, strictly earlier day expected named shares at cutoff using per-minute player or club-role intensity, rescaled to remaining mass after assigning cutoff-specific historical OTHER probability |
| exposure, recent_exposure | N×12 minutes the player was eligible during available match prefix or last 15 minutes |
| lane_sd,central_sd | N×12, population SD over earlier player-matches of right-minus-left lane share and central lane share (zero below two matches) |
| seen,recent,y,seen_legacy | N×12×9. Seen is qualifying actions throughout delivered match prefix, recent is delivered last 15 min, y is raw target counts. Main seen includes all events delivered strictly before the lagged cutoff, including first-half stoppage once in period 2. Only seen_legacy removes an additional final two seconds per completed regulation 15-minute chunk in the current half |
| lane_sds | N×12×3 historical SD of each lane proportion |
| seq_mark,seq_zone,seq_team,seq_player,seq_age | N×32 (left padded -1) last chronological delivered actions for both teams, team 1 own/0 opponent, player slot (OTHER for opponent), age in seconds, mark encoded 0=short_pass,1=long_pass,2=cross,3=through_ball,4=head_pass,5=carry,6=take_on,7=shot,8=clearance,9=touch |

Primary Wyscout includes ten native marks. Primary StatsBomb excludes Carry and Ball Receipt, and a Carry sensitivity uses the event table with primary=False rows included. Other event types map to the native marks as defined in data_pipeline.py.
