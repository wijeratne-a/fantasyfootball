# Linear vs tree diagnostic

Generated 2026-08-25T21:58:41.943151+00:00 · scoring `dae0e05e986e5fe0` · linear_vs_tree_2026.08.25_research.

**Arm A** = PPG v4 `pred_blend_t2` (shrunk lagged components blended with prior PPG). Chosen because it is the strongest current linear on the ledger (2.846 vs prior-only 3.064 on n=6534). `points.py` ridge lost to prior-only (3.263 vs 3.064) and is not the comparison target.

**Arm B** = LightGBM `max_depth=3`, `min_child_samples=40`, `lambda_l1=0.1`, `lambda_l2=1.0`. Monotone +1 on target-share/receptions and carry-share/carries (and related volume lags). Early stopping uses only the last *training* year as validation — never the holdout year. Walk-forward `season < year`.

Identical input columns: `TREE_FEATURES` in `linear_vs_tree.py` (the lagged fields `component_ppg` reads). No extra features.

Research only. LightGBM is an optional `[trees]` extra. This result does not authorize adding trees to `points.py`, `ppg_v4.py`, or any production path.

## Results

               cohort    n  arm_a_mae  arm_b_mae  delta_b_minus_a  delta_ci_lower  delta_ci_upper  year_block_bootstrap_n winner ci_excludes_zero
                  ALL 8872   2.873639   3.107085         0.228495        0.078821        0.428886                     400  arm_a              yes
          veteran_all 6534   2.846206   3.014497         0.162322       -0.038672        0.443081                     400    tie               no
               rookie 2351   2.946991   3.363114         0.413911        0.260045        0.557187                     400  arm_a              yes
           year2_3_wr  877   2.844266   2.944139         0.094607       -0.085812        0.319100                     400    tie               no
        contingent_rb 1753   2.834486   3.013728         0.175239        0.008166        0.425056                     400  arm_a              yes
         rb_committee   78   4.112817   5.561788         1.336442       -0.445639        3.397854                     400    tie               no
veteran_injury_return  120   3.053437   3.388516         0.334420       -0.010263        0.713317                     400    tie               no
  veteran_role_change 2345   2.820756   2.911531         0.087443       -0.054657        0.267928                     400    tie               no
       veteran_stable  673   2.597060   3.049714         0.429313       -0.001292        0.974284                     400    tie               no
         te_hierarchy  329   2.018566   2.067148         0.047688       -0.144784        0.308879                     400    tie               no
         qb_component  221   4.535786   4.539478        -0.011710       -0.410262        0.476865                     400    tie               no
                other  125   3.096395   3.124365         0.020814       -0.169127        0.267737                     400    tie               no

## Verdict

Arm B does **not** beat Arm A with a year-block CI excluding zero in aggregate or in any reported cohort. The documented MAE plateau is **signal-limited, not architecture-limited**.

Recommendation: freeze on shrunk linear + (if separately validated) the volume simplex; deprioritize further model-family experiments; redirect remaining research toward feature acquisition (traveling OC profiles, role_rz_gap / red-zone share as a *future* candidate — not adopted here).

Pooled ALL: n=8872 MAE_A=2.874 MAE_B=3.107 Δ=0.228 CI [0.079, 0.429] winner=arm_a ci_excludes_zero=yes.