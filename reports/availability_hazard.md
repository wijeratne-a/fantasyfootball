# Availability hazard

Generated 2026-08-26T04:14:27.174666+00:00 · scoring `dae0e05e986e5fe0` · availability_hazard_2026.08.25_research.

Games-model outcome is `missed_any` (did not appear in player_weeks). Durability knots use `missed_injury` (Out/IR). Injury-week rate 0.030; any-miss rate 0.409.
Injury Out/IR vs other absence is separated. Summing only P(injury Out) into e_games would ignore healthy inactives — that is not how bins work, so the games comparison uses P(did not play). Current-year dated reports remain incomplete (exhausted as a granular archive).

Hypothesized knots: RB 1,200 career carries; WR 4,500 career routes (tested on snap-proxy career snaps, labeled). Data-supported knots are in `output/availability_hazard_knots.csv`.

Games MAE is the primary metric. Season-PPR columns hold PPG fixed (`prev_ppg`) so games-model error is not blended with a PPG change.

Re-run after the injury-listing fillna: hazard MAE is unchanged (this module already coded `prev_injury_out_weeks.fillna(0)` as a covariate, which is the correct listing semantic). Bins MAE improved slightly, so the hazard lead shrank but ALL/QB/RB/WR CIs still exclude zero.

A CI-excluding-zero games win does **not** change overlay `production=false`. Overlay policy is a separate question (`uv run ppr-engine overlay-backtest`).

position    n  current_bins_mae_games  hazard_model_mae_games     delta  delta_ci_lower  delta_ci_upper  current_bins_mae_season_ppr_holding_ppg_fixed  hazard_model_mae_season_ppr_holding_ppg_fixed  delta_season
     ALL 8517                4.144175                3.587963 -0.556527       -0.656188       -0.475610                                      45.461641                                      42.146108     -3.315533
      QB 1089                3.937984                2.350718 -1.585760       -1.787874       -1.395942                                      65.827008                                      49.882425    -15.944582
      RB 2402                4.270774                3.064543 -1.205915       -1.287296       -1.132486                                      45.453899                                      37.276771     -8.177128
      WR 3223                4.250638                4.162349 -0.088477       -0.196450       -0.004677                                      46.422737                                      48.437261      2.014523
      TE 1803                3.909744                4.005803  0.094078       -0.056826        0.237553                                      31.453377                                      32.714557      1.261180

Knots (median across folds):
     knot_data  knot_hypothesized
pos                              
QB      3500.0             4500.0
RB      1000.0             1200.0
TE      1500.0             4500.0
WR      3000.0             4500.0
