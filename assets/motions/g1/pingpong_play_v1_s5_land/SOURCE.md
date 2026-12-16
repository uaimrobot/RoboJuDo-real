Copied 2026-12-08 from pingpong-version-1 logs/v1_steps/s5_land/2026-12-07_11-40-35_s5L-11 (model_31000.pt + params/):
fine-tune "s5_land" (s5L-11, Route 2 of the aim work), 1500 iterations on from the robot candidate s5_crouch model_29499 (staged in
../pingpong_play_v1_s5_crouch/). One training change: a reward on where the ball WOULD land. At every step of the strike window, the
training row's ball meets the racket's actual face and speed through the planner's contact model, and the miss on the table counts,
through the row's landing Jacobian, plus a lower net crossing than planned. No new inputs: the actor's observation is the same as
model_29499's. Same swing library; training table data/planner_tables/targets_v1_s5_land.npz (= targets_v1_s5_rally.npz's rows
unchanged + the per-row Jacobians, which the robot does not use).
Chosen 2026-12-08 as THE ROBOT CANDIDATE together with its learned aim correction (replaces s5_crouch model_29499, which stays as the
fallback). Checkpoint 31000, not the last one (32498): same aim, and 32498 loses a quarter of the
self-rally. Pick made on self-rally seeds 0-1; the numbers below come from fresh seeds (pingpong-version-1
docs/self_rally_test_analysis.md "Route 2 results"):
  - aim, MuJoCo self-rally, robot defaults (re-plane 0.10, inside-step 0.3), ball inside its 27.4 x 30.5 cm tile of a 5 x 5 grid,
    OptiTrack / camera:
      without correction (seeds 0-3): 54.0 / 47.4 % (model_29499: 44.6 / 40.4 %)
      WITH its correction data/aim_calib/aim_mlp_s5L_31000.json (fresh seeds 6-9): 75.8 / 67.6 %, median miss 9.6 / 11.3 cm
      (model_29499 + its own best correction: 69.4 / 60.6 %; model_29499 has never run a correction on the robot)
  - self-rally returns per rally WITH the correction (seeds 6-9): 12.64 / 8.39 vs model_29499 + its correction 12.30 / 8.13
    (+0.3 / +0.3, CIs include 0). Any correction shortens the self-rally: model_29499 without one has 18.2 / 10.5
    (31000 without one: 15.9 / 9.8).
  - launcher suite (% returned, one run each, vs model_29499): standard OptiTrack 94.7 / 97.1, camera 95.5 / 95.7, short 96.7 /
    97.3, wide 84.4 / 85.9, deep fast 87.7 / 84.2, mixed spin 91.6 / 91.2, out-of-distribution fast 51.6 / 46.5.
  - Isaac closed loop (% returned, vs model_29499): oracle 88.1 / 89.2, realistic 85.5 / 85.9, realistic spin60 77.5 / 78.0,
    oracle short 93.0 / 94.8. Gate stage4_robust PASSED 17/17; step quality and footwork as model_29499.
RoboJuDo inproc, 3 x 128 balls (pingpong-version-1 logs/c3_precision/aim_r2/robojudo_tilt_corr.txt): no tilt stop in any run.
  without correction 122 / 117 / 120 returned (93.5 %), WITH it 117 / 116 / 121 (92.2 %); model_29499 124 / 118 / 120 (94.3 %).
  Peak pelvis tilt p50 25.1-25.3 deg, max 31.6 deg (model_29499 max 32.3). Isaac oracle peak pelvis tilt p50 25.0, max 31.1 (24.7 /
  31.3).
COSTS to watch on the robot: the racket touches the table AFTER the hit more often (launcher mixed spin 3.9 -> 7.6 %, standard camera
4.1 -> 5.7 %); 1-2 points fewer returns on the launcher's standard and short balls.
THE AIM CORRECTION IS FITTED IN SIMULATION ONLY (MuJoCo self-rally misses of this checkpoint) and belongs to this checkpoint alone.
Nothing has run a correction on the real robot yet: the real racket errors may differ, so compare with and without it on the robot.
Untested on the real robot.
sha256 model_31000.pt: 41e87b6e4b60f813c8c3eed42a3dd52439301387bd5990decd3e7bdedb563411
sha256 data/aim_calib/aim_mlp_s5L_31000.json: e018e6c21ab69bd43e7f03048701241cb86aa59747056be1ec6ff8323a4f67f8
sha256 data/planner_tables/targets_v1_s5_land.npz: 0431ac212f9614131f842b5f45ac997baa17a79ab833b17af0d093cc93bea61e
NEEDS VERSION-1's pingpong package from 2026-12-08 or later: PINGPONG_ROOT must point at pingpong-version-1 or its robot branch
version-1 re-exported after 2026-12-08 (the run's table data/planner_tables/targets_v1_s5_land.npz, the correction
data/aim_calib/aim_mlp_s5L_31000.json, and runtime.py's aim_correction option are new). With an older checkout the table is missing; with
version-0 it cannot load. Re-plane 0.10 and inside-step 0.3 are on by default there.
Select it WITH the correction (the candidate):
  PINGPONG_ROOT=<pingpong-version-1> python scripts/run_pingpong.py -c g1_pingpong_real --log \
      --checkpoint assets/motions/g1/pingpong_play_v1_s5_land/model_31000.pt --aim-correction data/aim_calib/aim_mlp_s5L_31000.json
and without it (the same policy, the planner aims at the goal itself): drop --aim-correction.
(keep the default --max-tilt-deg 40; --aim-correction is pingpong-relative and must name THIS checkpoint's json)

LATE AIM CORRECTION (added 2026-12-09, optional, on top of the aim correction):
--aim-late data/aim_calib/aim_late_s5L_31000_250.json (pingpong-version-1 scripts/checks/aim_late_learn.py, cutoff 250 ms). The aim
correction above is decided once, at the first plan (~0.76 s before the strike, when the planner's spin estimate is close to a guess);
this decides it again at every re-plan up to 250 ms before the strike, from that re-plan's ball prediction and spin estimate, then keeps
the goal. Fitted on 12 MuJoCo self-rally runs of this checkpoint without a correction (seeds 0-5). Fresh seeds 6-9, robot defaults,
OptiTrack / camera (pingpong-version-1 logs/c3_precision/late/, docs/self_rally_test_analysis.md "The late aim correction"):
  5 x 5 tiles 83.6 / 75.1 % vs 75.8 / 67.6 % with the aim correction only (+7.1 .. +9.2 points on every seed x sensing);
  returns per rally 13.41 / 9.49 vs 12.64 / 8.39; rim hits, contact offset, not played, return faults, table contacts unchanged.
RoboJuDo inproc, 3 x 128 balls (logs/c3_precision/late/robojudo_tilt_late.txt): 124 / 120 / 118 returned (94.3 %) vs 117 / 116 / 121
(92.2 %) with the aim correction only; no tilt stop, peak pelvis tilt max 31.1 deg; re-plan time unchanged (~1.2 ms).
The goal moves p50 ~7 cm (p90 17) from the first plan's, mostly at the first re-plan (~0.7 s before the strike), never after 250 ms.
SIMULATION ONLY: on the robot, the spin estimate's errors and the swing's response to the moved goal are untested.

WHOLE-HALF AIM (added 2026-12-09, optional: the edges too, the row next to the net included):
--aim-range whole --aim-correction data/aim_calib/aim_mlp_s5L_31000_wh.json --aim-late data/aim_calib/aim_late_s5L_31000_wh_250.json
The planner's goals are drawn between the outer tile centres of a 5 x 5 grid (0.14-1.23 m past the net, |y| <= 0.61 m) instead of the
inner 3 x 3 tiles; the two corrections were refitted on 24 whole-half + 12 inner self-rally runs of this checkpoint (goal limits
0.10-1.33 m past the net, |y| <= 0.72 m). The runtime refuses corrections fitted for the other range (json "aim_range"). Keep the
inner corrections for --aim-range inner: the whole-half ones place the same there but cut the rallies ~20 %.
MuJoCo self-rally aiming at all 25 tiles, fresh seeds 12-15 (pingpong-version-1 logs/c3_precision/edge_corr/report.txt), in the
aimed tile OptiTrack / camera: no correction 36 / 34 %, inner corrections 55 / 49 %, whole-half corrections 60 / 53 % (outer ring
49 / 43 %, row next to the net ~20 %). RoboJuDo inproc, 3 x 128 balls: 85.2 % returned (out 12.2 %) vs 94.3 % (out 4.9 %) with the
inner aim; without corrections 85.9 % (out 13.3 %); no tilt stop, peak pelvis tilt max 31.6 deg.
A training run for the whole half (s6_edge, 2026-12-09) did not improve the placement and shortened the rallies: not adopted.
SIMULATION ONLY.

RE-CHECK 2026-12-16 (pingpong-version-1 logs/c3_precision/robot_check/compare.txt): RoboJuDo inproc, 3 x 128 balls, aim correction + late:
version-1's code of today and the robot branch version-1 @ 90679b1 both repeat the 2026-12-09 runs exactly (124 / 120 / 118 returned, no tilt
stop). With --pose-body torso and the measured planner time: 120 / 118 / 119 (93.0 %), peak pelvis tilt max 30.8 deg; fix8 the same way 111 /
105 / 107 (84.1 %), max 38.2 deg. SIMULATION ONLY.
