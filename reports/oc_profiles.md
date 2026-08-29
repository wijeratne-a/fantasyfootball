# Traveling OC profiles

Generated 2026-08-25T22:01:50.585105+00:00 · scoring `dae0e05e986e5fe0` · oc_profiles_2026.08.25_research.

Play-caller table: 544 team-seasons. Titled OC (not HC proxy): 78.7%.
Neutral script: |score differential| ≤ 8, 1st/2nd down, >120 seconds left in the half.
Personnel 11 vs 12/13: nflverse participation 2016+; earlier years NA (not interpolated).
RZ/GL dimensions are candidates linked to the explainability `role_rz_gap` finding — not adopted as player features.
Shrinkage: `ppg_v4.shrink_series` pattern (n-weighted toward league μ, k=8) with recency decay 0.70^age.

This does not change `org_features.py` production usage. Spec A does not consume those binary flags.

               cohort    n  baseline_mae  with_oc_profile_mae     delta  delta_ci_lower  delta_ci_upper ci_excludes_zero
                  ALL 6108      3.081905             3.118413  0.036716        0.008600        0.062651              yes
           year2_3_wr  815      3.123632             3.292240  0.168517        0.086702        0.254096              yes
        contingent_rb 1644      3.055160             3.023916 -0.031445       -0.060600       -0.002367              yes
         rb_committee   68      4.030290             4.030290  0.000000        0.000000        0.000000               no
veteran_injury_return  111      3.010581             2.988269 -0.025846       -0.222332        0.147478               no
  veteran_role_change 2205      3.007453             2.978653 -0.028250       -0.064423        0.002933               no
       veteran_stable  624      2.648895             2.931968  0.283093        0.203912        0.374203              yes
         te_hierarchy  305      2.091067             2.224071  0.133968        0.052404        0.230366              yes
         qb_component  206      6.169639             6.102596 -0.066321       -0.211435        0.085418               no
                other  117      3.543808             3.539777 -0.006176       -0.115777        0.109782               no

Cohort-specific CI-excluding-zero wins: contingent_rb.
Do not generalize a single-cohort win. Promotion still needs full-model year-block CI, championship simulation, disruption, and promotion.evaluate().
