# G1 table tennis: deployment guide

Two programs (dual deployment), the same in simulation and on the robot. Only what feeds PERCEPTION and what the PLAYER drives change.

```
 simulation:  MuJoCo world's simulated cameras --.                                 .-- MuJoCo robot
                                                 >-- raw --> PERCEPTION --table--> PLAYER --<
 real robot:  Motive --> natnet_relay.py --------'  UDP 7770   (one program)  frame  (one     '-- G1 (unitree_cpp)
                                                                              UDP 7780 program)
```

| | PERCEPTION | PLAYER |
|---|---|---|
| program | `scripts/deploy/run_perception.py` (pingpong folder) | `scripts/run_pingpong.py` (RoboJuDo) |
| in | raw OptiTrack frames: the pelvis rigid body + unlabeled markers, OptiTrack's coordinates (UDP 7770) | perception's messages (UDP 7780) + the robot's IMU and joints |
| does | table frame (calibration), pelvis pose in the table frame, which marker is the incoming ball, shot start / end | ball estimator, planner, swing clock, policy (`pingpong.deploy.PingPongRuntime`) |
| out | one message per frame, table frame (`pingpong/deploy/perception.py`) | joint targets |
| sim vs real | identical command | `-c g1_pingpong` (MuJoCo) or `-c g1_pingpong_real` (G1) |

The player never sees OptiTrack's coordinates; perception never sees the robot's joints. Timestamps need no clock synchronization on the
robot (each message carries its age) and follow the simulated world's clock in simulation (`pingpong/deploy/mocap.py`), where the player
and perception run in lockstep, so a simulation may run at any speed.

**Status: runs in simulation, never on the robot.** What was run and what was not: "What is tested".

Python: RoboJuDo's environment, `conda_env/robojudo/bin/python` (written `python` below); it has numba. Folders: RoboJuDo =
`humanoid_deployment/RoboJuDo`, pingpong = `playground/humanoid_pingpong/pingpong-version-0`.

## A. Simulation

**A1. Unit tests** (pingpong folder), each prints `all passed`:
```bash
for t in shot_detector table_frame emulator mocap_calibration perception table_rigid_body table_markers_layouts ball_markers natnet_relay; do
  python tests/deploy/test_$t.py | tail -1; done
```

**A2. The two programs.** Either may start first; the player waits for perception before anything moves.
```bash
# terminal 1 (RoboJuDo): the player; its MuJoCo world sends the simulated cameras' raw frames to UDP 7770
python scripts/run_pingpong.py -c g1_pingpong --window --realtime
# terminal 2 (pingpong): perception, calibrating on the simulated table markers first
python scripts/deploy/run_perception.py run --calibrate-first --out calibration/table_frame_sim.json
```
What you see: perception prints the calibrated table (height, width, length against `table.yaml`), then a status line every 2 s (pelvis
seen, the pelvis in the table frame, shots and how they ended). The player prints `perception is up: pelvis at (...)` next to the simulated
truth, then plays. Window: the ball orange, the racket target blue, the station green, home grey. At the end: each ball's outcome, the
stage timings, joint targets outside the joint range, perception messages and lockstep timeouts (should be 0). Drop `--window --realtime`
for a headless run as fast as the computer goes.

The opponent serves without end: the scenario's 64 sequences of 8 balls in turn (512 balls, then again), or fresh balls with
`--random standard` (or `topspin`, `short`, `deep_fast`, ...). Stop with Ctrl-C or by closing the window; `--n-shots N` or `--max-seconds S`
set a limit. A progress line every 10 balls; the summary at the end.

**A3. Variations** (player flags): `--sensing camera` (100 Hz, 5 mm, 30 ms; give perception `--noise 0.005`), `--start-offset 0.2 0.1 10`
(start off home), `--balls topspin`, `--env-idx 5` (another ball sequence), `--opti-frame fixed`.
`--avoid-late [TYPE ...]` (planner: a footwork step or another stroke type that starts on time before a late swing; default types
forehand backhand). Opt-in, OFF by default: on fix6-7 @16500 (2026-11-03, 128 paired balls, lab sensing) it halved late plans (32 -> 17 %)
but returned 90.6 vs 94.5 % nominal and 67.2 vs 68.8 % with 20 ms motor delay + 300 g paddle - no gain.

**A4. Fast batch runs** (one process, perception inside, planner inline): `python scripts/run_pingpong.py -c g1_pingpong_inproc --n-shots 64
--compute-scale 0`. Same play; use it for statistics.

**A5. The game: you throw the balls.** The real robot's command with `-c g1_pingpong_game` instead of `-c g1_pingpong_real`, then open
http://localhost:8770 (`--game-port`): stand at your end of the table, point, click. Drag the ball to
move its start, drag beside the table to look around, W A S D Q E, the wheel and
Shift + drag to move, or pick a spot to stand at. Same policy settings and flags as on the robot; the
world has the lab's ball noise and dropouts. `--joint-correction` also makes the simulated sensor read wrong by as much (as on the robot).
**Real-life noise** (`scripts/pingpong_noise.py`; the button on the page, live, or `--noise` at the start): 35 settings - ball, table and
paddle bounce and friction, the paddle's mount, ball tracking (jitter, scatter, disappearing), camera delay and lag spikes, joint friction,
motor / sensor / planner delay, program freezes - most with a random part (±) drawn anew for every throw. Presets: `off`, `standard` (default,
the game as before), `real`, `hard`; `--noise real paddle_e=0.7:0.05` changes one. The policy and the planner are not told. `real` uses the lab's
measured numbers where there are any (the settings' tips say which); its 35 ms motor delay is FITTED: it stands for the real arm's lateness in full
swings, whose cause is unknown. Check (2026-12-30, model_31000, 92 of the robot's
real throws, one run each): returned off 86 %, standard 82 %, real 26 %, hard 15 %; with `real` the paddle is 114 mm off and 26 ms late (median; the robot on
12-29: about 23 % returned, 135-140 mm, 30 ms). Each saved throw
has its seed, its numbers and the `--noise` words that repeat the settings.
**Rally** (the page's switch "Rally: who hits the ball back?", `pingpong_game_web/rally.js`): *Me* gives you a paddle, *Auto* hits every ball
back by itself, *Nobody* is one throw at a time. You throw the first ball; then hold the paddle (the mouse) in the ring where the ball will come:
the hit happens by itself when the ball is there. Moving sideways as it hits steers, moving up hits faster; speed, spin and path are the sliders'.
Reach: easy 25 cm, normal 16 cm, real size 9.5 cm. The robot plays each of your hits as a new ball from where your paddle met it, so your paddle is
not simulated physics: any hit that reaches the ball is a good one. The random numbers of a throw stay for its whole rally. A throw waits until 1 s
after the last ball's end (the robot's tracker and arm must be free).
**Policy and command** (the page's button "Change...", `scripts/pingpong_game_command.py`): the running command as text to edit, with lists
for `--checkpoint` (every `assets/motions/g1/*pingpong*/**/*.pt`), `--aim-correction` and `--aim-late` (`data/aim_calib/aim_*.json` of the
pingpong packages) and `--joint-correction`; the folders are read again every 3 s while it is open. Another checkpoint brings its own aim
files (matched by the number in the name) or none; the noise settings are part of the command. "Run this command" ends the simulation and starts it again in the same terminal and
on the same port (about 10 s); if it cannot start, the command before it comes back and the page says why. Only `-c g1_pingpong_game` runs from the page, never the robot.
Every throw is saved in `logs/pingpong-game/`, `--log` writes the usual shot record to `logs/pingpong-sim/`. Needs the humanoid-pingpong
and pingpong-version-1 folders side by side (it puts them together itself; no `PINGPONG_ROOT` needed).

## B. The real robot

Nothing changes in the player but `-c g1_pingpong_real`; nothing changes in perception at all. What is new is what feeds them.

**B1. Install** on the control PC (an external PC on the robot's Ethernet; the G1's own computer is too slow for the planner): RoboJuDo's
environment + `numba`, `unitree_sdk2` + `unitree_cpp` (`docs/unitree_setup.md`), the pingpong folder (or `pingpong/`, `configs/`,
`data/motions/npz/swings_mix.npz`, `data/planner_tables/`, `calibration/`; `PINGPONG_ROOT` if it lives elsewhere). Since 2026-11-03 the robot's pingpong files come from GitHub (public): `git clone https://github.com/uaimrobot/humanoid-pingpong-uaim ~/humanoid-pingpong-uaim`, `export PINGPONG_ROOT=~/humanoid-pingpong-uaim`, updates with `git pull` (the robot's own `calibration/table_frame.json` is tracked there: `git stash` before a pull if perception rewrote it). The policy
itself is in RoboJuDo: `assets/motions/g1/pingpong_play_fix8/model_16000.pt` + its `params/` (stage4-fix8-7 @16000, the default for
simulation and the robot since 2026-11-11; `--checkpoint` for another). **Version-1 robot candidate (2026-12-08):**
`assets/motions/g1/pingpong_play_v1_s5_land/model_31000.pt` with its learned aim correction, `--aim-correction
data/aim_calib/aim_mlp_s5L_31000.json` (SOURCE.md there; untested on the robot; needs a version-1 checkout re-exported after
2026-12-08). A fine-tune of the 2026-12-07 candidate below with a reward on where the ball would land. In MuJoCo self-rally it puts
75.8 % of returns inside the goal's 27.4 x 30.5 cm tile on OptiTrack settings (67.6 % on camera), against 69.4 / 60.6 % for the
2026-12-07 candidate with its own correction, at the same rally length; on launcher balls it returns 1-2 points fewer standard and
short balls, with no tilt stop (peak max 31.6 deg over 3 x 128 balls). The correction is fitted in simulation only and no correction
has run on the robot: compare with and without `--aim-correction` (the run log's `meta.aim_correction` records it). **Late aim correction (2026-12-09, optional, on top of it):**
`--aim-late data/aim_calib/aim_late_s5L_31000_250.json` decides the correction again at every re-plan up to 250 ms before the strike,
with the better ball prediction and spin estimate then (today's correction is decided once, ~0.76 s before the strike). MuJoCo
self-rally, fresh seeds: 5 x 5 tiles 83.6 / 75.1 % OptiTrack / camera vs 75.8 / 67.6 % without, rallies 6 / 13 % longer; RoboJuDo
inproc 3 x 128 balls 94.3 vs 92.2 % returned, no tilt stop; the goal moves ~7 cm, mostly ~0.7 s before the strike. Needs
`--aim-correction` and a version-1 checkout re-exported after 2026-12-09; simulation only, so compare with and without it on the
robot (`meta.aim_late`). **Aim range (2026-12-09, optional):** `--aim-range whole` aims the returns over the whole far half
(goals between the outer tile centres of a 5 x 5 grid, the row next to the net included) instead of the inner 3 x 3 tiles (the
default, `inner`). Give it the whole-half corrections, `--aim-correction data/aim_calib/aim_mlp_s5L_31000_wh.json --aim-late
data/aim_calib/aim_late_s5L_31000_wh_250.json`; the runtime refuses corrections fitted for the other range. MuJoCo self-rally aiming
at all 25 tiles: 60 / 53 % of returns in the aimed tile OptiTrack / camera (36 / 34 % without correction); the row next to the net
stays ~20 % (those balls land ~20 cm long). The cost: RoboJuDo inproc, 3 x 128 launcher balls, 85.2 % returned vs 94.3 % with the
inner aim, mostly balls out (12.2 vs 4.9 %; 85.9 % and 13.3 % without corrections, so it is the aim near the lines, not the
corrections); no tilt stop (peak max 31.6 deg). Needs a version-1 checkout re-exported after 2026-12-09 (`meta.aim_range`);
simulation only. **Aim plan (2026-12-12, optional):** `--aim-plan 'ROW,COL[@SPEED]; ...'` picks the tile (5 x 5 grid, row 1-5 from
the net, column 1-5 from the robot's right; `*` = the usual random aim) and / or the ball speed off the racket in m/s for each
incoming ball in turn, e.g. `--aim-plan '3,3'`, `'2,2; 4,4'`, `'3,3@5.0; 3,3@6.0'`, `'*@5.5'`. The inner range allows rows and
columns 2-4 only (outer tiles need `--aim-range whole` and its corrections; refused at start otherwise). A speed out of reach for
that ball (within the trained flight times, clearing the net) is clamped to the nearest one (plan field `ft_clamped`). The usable
range is ~4.0-7.3 m/s on the inner tiles (to ~8.6 on the deep ones): below is physics, above the policy's trained racket speeds;
widening the planner's flight times did not help in MuJoCo. Shot records get `aim`,
`meta.aim_plan` the text; `'*'` plays exactly as no plan. MuJoCo self-rally: a named tile is hit as often as a random one; a
reachable speed is met to ~0.3-0.6 m/s; slower returns are more accurate (5 x 5 87.4 % at 4.5 m/s, 83.1 % random, 72.1 % at
6.5). Inproc 128 balls: identical to no plan with `'*'`, 123 vs 124 returned with `'3,3@5.0; 2,2; 4,4@6.0'`. Usage and results:
pingpong-version-1 `docs/deployment.md`, "Choosing the tile and the ball speed". Needs a version-1 checkout re-exported after
2026-12-12 (older ones refuse it at start); simulation only. Its fallback is
**the 2026-12-07 candidate:** the fine-tune of the stage-5 policy
`assets/motions/g1/pingpong_play_v1_s5_crouch/model_29499.pt` (SOURCE.md there; untested on the robot). In simulation it gave the longest
self-rallies yet (17.4 vs 13.7 returns per rally on OptiTrack settings, 10.6 vs 9.1 on camera) and was better on 6 of 7 launcher suites,
with no tilt stop. It tilts the pelvis about 2 degrees more (peak max 32.3 deg over 3 x 128 balls) and touches the table before the hit
a little more often in self-rally simulation (3.3 vs 1.7 % of robot returns): watch both on the robot. Before it came the stage-5
"rally" policy it was trained from, `assets/motions/g1/pingpong_play_v1_s5/model_26500.pt` (the candidate from 2026-12-06); the
pelvis-tilt policy `assets/motions/g1/pingpong_play_v1_tilt/model_24499.pt` is the one before that. Version-1's pingpong files turn on **re-plane** by default (2026-12-06, 0.10 m). When a late re-plan finds no valid
crossing at the committed strike plane, the planner may move the plane and the station forward or back by up to 0.10 m. In self-rally
simulation this cut stale-plan balls from 4–6 % to 1–2 % of robot returns and gave +1.5 returns per rally (OptiTrack settings). It has no
cost on launcher balls. It is untested on the robot: `--replane-max 0` turns it off, and the run log's `meta.replane_max` records the value
used. Version-0 has no re-plane. They also turn on the **inside-step preference** by default (2026-12-06, 0.3 m): a plan that needs a sideways
step of more than 0.3 m toward the body (a forehand stepping left) is used only when no other stroke at any forward or back step needs less.
Those forehands returned only 30–56 % in simulation. Their replacement is usually a backhand push or drive with a forward step, about 6 % of
robot returns. In self-rally simulation this gave +2.4 returns per rally on OptiTrack settings (10.3 → 12.7) and +1.7 on camera, on top of re-plane.
It is untested on the robot: `--inside-step-pref 0` turns it off, and the run log's `meta.inside_step_pref` records the value used. Both
need version-1's pingpong files:
the robot repo's branch `version-1` (written by pingpong-version-1's `scripts/deploy/export_robot_repo.sh`), cloned next to version-0's checkout
(`git clone -b version-1 ... ~/humanoid-pingpong-v1`, copy `calibration/table_frame.json` over, `export PINGPONG_ROOT=~/humanoid-pingpong-v1`), and
`--checkpoint` on every player command; fix8 also loads from that checkout. Check:
`python -c "from robojudo.environment import UnitreeCppEnv"`. Without torch there: `Actor('model_16000.pt').export_npz('actor.npz')` and
`--actor-path actor.npz`.

**Balls thrown like a serve** bounce on the thrower's half first. The estimator then counts that bounce as the one on the robot's half,
and most of these balls get no plan (12-23 robot runs: 46 of 249 balls; the MuJoCo twin returned 4 of them). Throw balls that bounce
once, on the robot's half. `--far-bounce-restart` (off by default; version-1's pingpong files from 6ed8d68) starts such a ball afresh
from its first bounce, so they are planned. In MuJoCo (model_31000, 256 serve-like balls seeded from real ones) it raised the returns
from 1.2 to 65 %, but the paddle touched the table on 59 % of those balls (8 % on ordinary balls, unchanged by the flag). After two
bounces they come through 7–13 cm lower, and the paddle goes down to the table. With fix8 it also tripped the 40° pelvis-tilt stop
twice in 158 such balls (2026-12-24, RoboJuDo MuJoCo; model_31000: none in 256). On balls that bounce once it changes nothing (same
joint targets, ball for ball). It is untested on the robot: watch the table and the tilt, and the run log's `meta.far_bounce_restart`
records the value used.

**Skipping swings.** `--skip-swings NAME ...` stops the planner from choosing those swings: swing names (e.g. `block_fh`) or stroke
type names (e.g. `forehand` = all its tempos) of the checkpoint's library. Off by default; needs version-1's pingpong files from
dda32ba (2026-12-24). A name the library lacks stops the program at start. For model_31000, `--skip-swings block_fh fh_drive_p35` was tested in
MuJoCo on the 12-23 robot runs' normal throws (138 real balls, launch fitted from their samples, lab-like sensing, 4 seeds): returned
75.3 → 81.6 % (each seed 81–83 % vs 73–79 %), most of the gain from balls moved to `yt_fh_high` and `ttmd6_fh_push_p5`. Either swing
alone gave only +1–2 points. The paddle touched the table more often (2.5 → 4.4 % of balls). On the standard balls nothing changed
(91 %). It is untested on the robot: watch the table, and the run log's `meta.skip_swings` records the swings skipped.

**Last-resort swings.** `--last-resort-swings TYPE ...` makes the planner try those stroke types only when no other type can play the
ball: stroke type names (e.g. `forehand` = all its tempos) of the checkpoint's library, added after the checkpoint's own fallback types.
Unlike `--skip-swings`, those swings stay for the balls nothing else can play. A swing name or a name the library lacks stops the
program at start. Off by default; needs version-1's pingpong files from
f5824a8 (2026-12-29). Why: in the 12-23 robot runs model_31000's
`forehand` broke down when the real plans kept moving (MuJoCo twin of those runs: 49 % of its 35 balls returned, 92 % with steady
plans), while fix8 played such balls with `yt_fh_high`. For model_31000, `--last-resort-swings forehand fh_push_p5 fh_push_p9
fh_drive_p35` was tested in the MuJoCo twin of the 15:26 + 16:11 runs (105 normal throws, the real ball samples through the live
planner): returned 55 → 66 balls (`--skip-swings block_fh fh_drive_p35`: 59), and 73 → 76 with `--fitted-bounce --retime-max 6`
(fix8 with those: 79). In RoboJuDo MuJoCo on the 16:11 real throw paths (lab-like sensing, with `--fitted-bounce --retime-max 6`):
67.8 → 72.5 %, the paddle touching the table 3.9 → 3.1 % of balls; on the standard balls 79.2 → 76.8 % (re-running one setting moves
these by 2–3 points). Keep all four: without `fh_drive_p35` the balls went to it instead (65.5 %, table contact 7.8 %). Untested on the
robot; the run log's `meta.last_resort_swings` records the list.

**The fitted bounce.** `--fitted-bounce` changes the planner's model of the incoming ball's bounce on the robot's half to the one fitted
to the real balls of the 12-23 robot runs: table restitution 0.945 → 0.92, friction 0.25 → 0.15, and no curve from the spin after the
bounce. The spin itself is kept, so the paddle hit is still planned with it. Off by default; needs version-1's pingpong files from
c17d982 (2026-12-27). Why: on those runs the ball curved less after the bounce than the planner predicted. Plans made more than 0.45 s before the
strike missed the ball's position at the strike by 10–12 cm, 8.5–10 cm with this (values fitted on one policy's runs, tested on the
other's). Tests: the MuJoCo twin of those runs (the real ball samples through the live planner), normal throws returned, model_31000
52.4 → 62.9 %, fix8 68.6 → 74.5 %. In plain MuJoCo, where the ball does bounce as the simulator's model, model_31000 returned
93 → 81 % (standard balls), 81 → 70 % (mixed spin), 70 → 58 % (heavy spin). Which of the two the robot's rally balls follow is only
known from a robot test: compare blocks with and without it. The run log's `meta.fitted_bounce` records it.

**Re-timing the swing.** `--retime-max STEPS` lets the strike time of a swing that has already started follow the re-plans. Without
it, the swing clip keeps the strike time it started with (about 0.5 s before the strike), and later plans can only move the target
point. With it, each re-plan moves the clip's strike one step (20 ms) toward the plan's: later = the reference stands still for a
step, sooner = the clip skips a frame. At most STEPS steps either way per swing, and nothing in the last 3 steps. Off by default
(0); needs version-1's pingpong files from 2bc7383 (2026-12-28). Tested only in the MuJoCo twin of the 12-23 model_31000 robot
runs (15:26 + 16:11, 105 normal throws, the real ball samples through the live planner): the strike-time error left at the strike fell from a
median of 60 ms (p90 160 ms) to 0 (p90 20 ms), and returns rose 55 → 60 balls with `--retime-max 10`, 66 → 73 with
`--fitted-bounce --retime-max 6`, no falls. That gain is small and not proven on its own. model_31000 was trained with neither
mid-swing stalls nor skips (only with the wait before the swing starts). Untested on the robot: try `--retime-max 6` in its own
blocks. The run log's `meta.retime_max` records the value, and each logged plan's `retimed` how far the strike had been moved.

**Starting the swing earlier.** `--swing-lead-ms MS` makes the swing strike MS milliseconds before the plan's strike time, at the
plan's own target point, and the planner uses the same lead when it judges whether a swing can still start on time. It is for an arm
that runs late. On 2026-12-29 robot_1's joints put the paddle a median 140 mm off its planned point at the plan's strike time: 30 ms
late along the swing (F settings: 22 ms) and 99 mm sideways, against 62-71 mm and 3-6 ms in MuJoCo with the same settings on the same
throws. 26 of the 29 misses were the paddle's placement, not the ball's prediction (3-4 cm). The lead fixes only the late part, not
the sideways part. Off by default (0), 0 to 100 ms; 20 (one policy step) is the clean value, others round the strike to the 20 ms
steps and slide the target for the rest. Needs version-1's pingpong files from e08a17d (2026-12-29). In RoboJuDo MuJoCo (F
settings, lab-like sensing; 3 x 128 standard balls / the 23 real throws x 3 seeds): the paddle comes about the lead earlier. With the
simulator's on-time arm, a 20 ms lead left returns at 70.6 -> 70.8 % / 75.8 -> 68.2 % (the drop is not significant, +2 -7). With every
target sent 40 ms late (`--action-delay-ms 40`: paddle +11 / +28 ms late, returns 48.0 / 48.4 %), a 20 ms lead gave 51.3 / 56.1 %
(ball for ball +33 -24 / +11 -5, not significant) and 40 ms overshot (50.6 / 40.9 %). So it is a small gain at best and not proven.
Untested on the robot: try `--swing-lead-ms 20` against F in alternating blocks, and check that the paddle's lateness (each step's
`face_x/y/z` against the plan's `p_face` at `t_strike`) falls from about +22 ms toward 0. The run log's `meta.swing_lead_ms` records it.

**B2. Network.** The control PC on the G1's subnet (192.168.123.x): `NET_IF` in `robojudo/config/g1/g1_pingpong_cfg.py`. Perception may run
on the control PC (default ports, localhost) or elsewhere (`--send <player host>:7780`).

**B3. OptiTrack.** Ground plane set so z = 0 is the floor; stream **Z-up**; a pelvis rigid body with its pivot at the pelvis origin and the
pelvis axes (x forward, z up). The table: markers on (at least) the table top's near-left, near-right and a far corner, at one height, plus any
others you like (e.g. the lab table: 4 corners on the top + the middle of each side on the side faces, 8 markers; calibration finds the
corners by the table's size, and the simulation uses this layout), made a rigid body
named `table` (recommended: its markers then travel apart from the unlabeled ones, can never pass for the ball, stay on during
play, and perception's status line says if the table moves). Without a table rigid body, plain corner markers work too: calibrate, then
take them off. **The ball** stays unlabeled (no rigid body: it spins too fast for Motive to keep one). A ball with dot stickers gives
one unlabeled marker per sticker the cameras see (often 2-5); the relay sends them all and perception makes them one ball (B4).
The relay reads Motive with the lab's unicast NatNet client (`scripts/deploy/natnet_client.py`) and runs on any computer that reaches
Motive, simplest the control PC next to perception (pingpong folder):
```bash
python scripts/deploy/natnet_relay.py    # defaults: Motive 192.168.123.200, this computer 192.168.123.164, to 127.0.0.1:7770
# elsewhere: --client <its address> (or '' for any), --to <perception's computer>
```
Motive > Streaming: Unicast; Rigid Bodies, Labeled Markers, Unlabeled Markers on. Motive's default y-up axes are turned to z-up by the
relay (`--up y`, the default; `--up z` if Motive streams z-up). Its status line every 2 s: Motive's frame rate, latency (from Motive's
camera timestamps), `clock +0.0%`, pelvis tracked, `table markers 8.0/frame`, unlabeled markers per frame. Tested only against a fake Motive
(`tests/deploy/test_natnet_relay.py`), not a real one.

**Check `clock` before playing.** It is this computer's clock against Motive's frame times, measured every 5 s. Above 1 % the relay prints a
`WARNING` every 10 s, and it says which side is wrong (`clock OK again` when it clears); do not play while it shows. Perception and the
player take every time from this clock, so nothing else shows the fault: on 2026-11-04 the clock ran 8.3 % fast after the G1 PC restarted, for
at least the first 20 min: Motive at 240 Hz read 221 frames/s, balls fell at 8.2 m/s^2 in the log and the 50 Hz loop was about 54 Hz. Look with
`chronyc tracking`; `sudo chronyc makestep` should end it at once (not yet tried on the robot).

**B4. Perception.** The robot standing at home:
```bash
python scripts/deploy/run_perception.py calibrate --marker-height <marker radius>   # -> calibration/table_frame.json; within 1 cm of table.yaml?
python scripts/deploy/run_perception.py run              # status every 2 s: carry the robot, the pelvis follows; roll a ball, a shot starts
```
**The robot must face the table squarely during `calibrate`**: Motive gives a new rigid body its world's axes, whichever way the
robot faced, so calibration measures the pelvis rigid body's heading and corrects it to 0 (`pelvis: the rigid body's x axis was at
+37.0 deg ...`; saved in table_frame.json; a placement error stays as a heading error: use a line on the floor). A rigid body whose
up axis is more than 20 deg from vertical is refused (fix it in Motive). `--keep-pelvis-axes` takes Motive's axes as they are.
**The heading is measured once and kept** (since 2026-11-02): later calibrations redo the table only and print `heading correction
... kept from the previous calibration`, so a robot hanging a few degrees turned that day does not become a heading error.
`--recalibrate-pelvis` measures it again (robot standing still, facing the table squarely). **Live, while the player runs:** type
`h` + Enter in perception's terminal once the robot STANDS at home facing the table squarely, BEFORE THE FIRST BALL: it measures for
2 s while perception keeps sending, turns the correction in over 1 s and saves it (refused above 15 deg or if the robot moves). After
balls `h` is refused (`h!` forces it): the robot turns during play (in simulation ~13 deg after a few balls, as on the robot), and
measuring then makes that turn its "facing the table" - in simulation that cost 98 % -> 62 % returned. A ball on: refused.
**How exact the heading must be** (2026-11-03, the deployed policy fix6-7 @16500 in Isaac, the same 1905 balls with the heading the
policy sees off by exactly +-N deg; `eval_closed_loop.py --heading_bias N`): 0 / 2 / 4 / 6 / 8 / 10 deg = 90.1 / 89.4 / 85.9 / 77.1 /
58.2 / 37.5 % returned. **Keep it within 2 deg** (free); 4 deg costs 4 points, 6 deg 13. The racket lands where a turned robot would
put it (10 cm and 9 deg off at 10 deg), and no policy can notice: a robustness-trained policy (fix7c, +-6 deg in training) did the
same at 10 deg and lost 5-8 points everywhere else. A pelvis position 4 cm off costs 2 points (`--pelvis_offset 0.04`).
With a table rigid body the status line ends in `table steady (0.1 mm)`; `table MOVED 12 mm: STOP and recalibrate` means it was bumped.
The ball (`--ball`, `pingpong/deploy/ball_markers.py`): `stickers` (the default) groups the markers within one ball diameter into one
ball and fits the sphere of the ball's radius through them, which finds the centre; the markers' mean would sit ~6 mm toward the
cameras, since they see the stickers that face them. A sample needs 3 or more markers (1-2 are 8-20 mm off; simulation: with them the
robot returned 2 points fewer balls). The status line shows `markers per ball sample 3:27% 4:52% 5:21%`: if shots are not detected or
few samples come, too few stickers are seen - add stickers, spread evenly. `covered`: a ball covered in reflective material, one
marker at its centre (with `stickers` such a ball is never seen: shots 0). Stickers add mass and change the bounce: weigh the ball
(`ball.yaml`: 2.7 g) and fit its model to real flights (B8).
With plain corner markers, take them off after `calibrate`.
(or `run --calibrate-first`, as in simulation). Redo the calibration whenever the table may have moved.

**B4b. Seeing it in rviz2 (optional).** `run --publish-data` also publishes perception's data to ROS 2 (`pingpong/deploy/ros_viz.py`,
60 Hz, `--publish-hz`), all in the table frame `pp_table`:

| | |
|---|---|
| TF | `optitrack -> pp_table` (the calibration, static), `pp_table -> pp_pelvis` |
| `/pingpong/pelvis` | `geometry_msgs/PoseStamped` |
| `/pingpong/ball` | `geometry_msgs/PointStamped`, while a shot is on |
| `/pingpong/ball_centre` | `geometry_msgs/PointStamped`, the ball's fitted centre whenever it is seen (held, rolled, in flight) |
| `/pingpong/table` | `geometry_msgs/PolygonStamped`, the top's 4 corners |
| `/pingpong/markers` | `visualization_msgs/MarkerArray`: table top + outline + centre line, net, home, the ball's centre (one orange dot per ball), during a shot a red shell + its trail, the table rigid body's markers (green); with `--publish-raw-markers` also every unlabeled marker (white: each sticker) |

rclpy on Foxy is built for Python 3.8, so perception runs on a Python 3.8: the conda env `scripts/deploy/g1_perception_env.yml`
(python 3.8, numpy 1.24, PyYAML: all that the relay and perception import) with ROS sourced after activating, or the system
python3 with `python3-numpy python3-yaml`. Perception's code runs on 3.8 (tested):
```bash
conda activate pingpong_perception && source /opt/ros/foxy/setup.bash
cd <pingpong folder> && python scripts/deploy/run_perception.py run --publish-data
# on a computer with a screen, same network and ROS_DOMAIN_ID:
source /opt/ros/foxy/setup.bash && rviz2 -d <pingpong folder>/scripts/deploy/pingpong.rviz
```
Check `ros2 topic list` / `ros2 topic hz /pingpong/markers` where rviz2 runs. A display without data: set its topic in the Displays
panel (Add > By topic lists them). Tested against stand-in ROS modules only (`tests/deploy/test_ros_viz.py`), not a real ROS 2.

**B5. Player, dry run** (no torque; robot hanging or sitting): `python scripts/run_pingpong.py -c g1_pingpong_real --dry-run`. It waits
for perception, prints the pelvis pose, then computes everything every step. Look at the stage timings (the robot's part under ~5 ms),
`ActionMonitor` warnings, a rolled ball's shot and swing.

**B6. Gantry, feet off the floor:** `python scripts/run_pingpong.py -c g1_pingpong_real`. After perception is up: the joints ramp to the
READY pose in 3 s, the policy blends in over 3 s, then holds the ready pose. Remote: **A** = shutdown, **Select** = soft stop, **Start** =
guard pose.

**B7. On the floor** (rope slack, attached): stand 1-2 min; measure the motor delay (command to motion; fix6-7 trained with 0-20 ms).

**B7b. Pelvis axes (pitch and roll).** The heading calibration turns the pelvis rigid body only about the vertical, so a rigid body mounted a
few degrees off stays that far off in pitch and roll. Beside the height line the player logs, every 5 s and at the end,
```
[player] pelvis axes (feet flat, ...): Motive minus IMU pitch -3.3, roll +2.5 deg (...; on the IMU the soles are level to 0.6 deg) -> the pelvis
rigid body is 4.1 deg off: the policy is not affected (its gravity is the IMU's), but the logged paddle face is, by 3.6 cm at 0.5 m reach
```
kept in the log (`meta.pelvis_check`; `analyze_shots.py` prints it from the new `g_imu_*`, `g_mocap_*` step fields). In simulation a mount error of
-3.3 / +2.5 deg was reported as -3.2 / +2.5; returns stayed within run-to-run noise (88-92 % without it, 90-93 % with it, 128 balls) while the LOG's balls within 8 cm fell
103 -> 74: read racket numbers with this line in mind. The 2026-11-03 session had about -3.3 / +1.8..+3.2 deg (from the legs): corrected for it and the
2 cm pivot, the wide forehand's -91 mm was -32 mm.

**B7-delay. The motor delay, joint by joint** (`scripts/measure_motor_delay.py`, 2026-11-03). The robot HANGS from the gantry, feet at
least 5 cm off the floor; the gains are the policy's. One joint at a time (all others hold the ready pose): steps of 0.10 rad and a sine
of 0.05 rad at 1-5 Hz, sent at 200 Hz but changing at 50 Hz like the policy's targets; the angle and the motor's torque (`tau_est`)
recorded at 200 Hz. Stops as the player's (remote A / Select / Start, Ctrl-C -> the guard stop); at the end it holds the ready pose until
Ctrl-C.
```bash
python scripts/measure_motor_delay.py -c g1_pingpong_real --dry-run                     # the plan and the robot state's fields, no torque
python scripts/measure_motor_delay.py -c g1_pingpong_real --joints arms --log \
    --compare logs/pingpong-sim/motor_delay_sim_reference.json                         # ~1.5 min; then: --joints legs waist
python scripts/measure_motor_delay.py -c g1_pingpong_real --joints ankles --log          # ankle pitch and roll alone, ~1 min
```
`--compare` needs the reference file on the robot; without it the log can be compared afterwards. Per joint: first motion
(command to 2 mrad of motion), dead time (command to 10 % of the step), t63, overshoot, share of the step reached, the sine's delay and gain,
and at rest kp x error against the motor's torque; with `--compare` the difference to the simulation (the robot's EXTRA delay: training
covered 0-20 ms). The log's `meta.rest` has every joint's target, angle and torque before the test. The simulation reference is
`-c g1_pingpong --joints all --log motor_delay_sim_reference.json` (logs/pingpong-sim/): the torso held in the air (`--hang-body`), gravity
loading what hangs from it. The earlier reference was weightless (the whole robot in free fall between resets), kept as `*_weightless.json`.

Read the delay from first motion, as the median over joints: friction holds a joint back on small steps, which stretches dead time and t63
and bends the sine's delay. One joint much slower than its mirror = that motor; all joints alike = the system's latency. Read the torque
of a joint that does not move: the motor's torque near kp x error = the motor pushes and something holds the joint (friction, contact);
near 0 = the motor is not pushing. The share reached against the simulation's gives the joint's sticking torque: kp x step x the
difference (it cannot read more than kp x step: 2.9 N m on the ankles). The robot state has no motor temperatures or battery voltage.

Robot, 2026-11-04 (hanging, feet clear): extra delay +3 ms (median, 15 joints): within training. Sticking torque against the simulation's
0.1 N m: shoulders 0-0.25, elbows 0.5-0.6, waist 0.7, hip pitch 2.5-3.2, knees 2.9-5.6 N m. The ankles did not move: 6.8 / 5.0 N m at rest
and up to 9.5 N m on the steps moved them 0.004-0.007 rad, though in play they move 0.3-0.4 rad per swing. Tested: a stand-in robot with a
known delay (20 ms recovered within 0-3 ms; a stuck joint with and without the motor pushing; the remote's stop held 40 ms stops, a one-packet
blip does not; the guard stop runs), and MuJoCo with 20 ms added to every motor (first motion +20 ms as the median, 13 of 17 joints within
3 ms; the shoulders read 10-18 ms low: they are still settling from the last step). The torque columns have not run on the robot yet.

**The planner's paddle restitution (`--planner-e`).** The planner assumes 0.65 by default (`PingPongPolicyCfg.planner_paddle_e`, robot and
simulation); `--planner-e 0.74` overrides it for a run. The simulated ball keeps `ball.yaml`'s 0.74 (a 30 cm drop test, 2.4 m/s); the robot's returns
on 2026-11-04 fit about 0.56 at 3.3 m/s, and 0.65 lies between. In simulation (256 balls each, returned / net): ball 0.56 with planner 0.74: 41 % / 36 %; planner 0.65: 66 % / 24 %; planner 0.56: 89 % /
4 %; ball 0.74 with planner 0.65: 86 % / 2 %; planner 0.56: 67 % / 0; planner 0.74: 91 % / 2 %. A policy follows only the racket speeds it was trained
on: staged_fix8 covers 0.56-0.74.

**Two policies (2026-11-04; default switched 2026-11-11).** The default is fix8 @16000 (`assets/motions/g1/pingpong_play_fix8`: trained on
the measured numbers, friction and racket speeds; needs `targets_mixfix_aim_mixspin_mixe.npz` from pingpong); fix6 @16500 is `--checkpoint
assets/motions/g1/pingpong_play/model_16500.pt`. On the robot (2026-11-06 and 11-09, planner 0.65) fix8 returned 24 of the 25 balls it
reached and fix6 73 of 100 (p = 0.014), and fix8 won both sessions that ran the two; fix8 also returned all 12 of its late swings. In simulation they tie where the robot's friction is modelled (Isaac 86.9 / 86.3 %, net 5.6 / 3.2 %,
racket 43 / 39 mm); fix8 has the calmer feet (slide p95 0.060 vs 0.081 m/s) and loses 3 points on the low-friction standard test. Only the robot can tell.

**Bad pelvis frames.** `pingpong/deploy/pelvis_gate.py` leaves out pelvis samples further from the last good one than the pelvis can have moved (up to
6 in a row, so a real jump gets through in 29 ms). The log's `meta.pelvis_gate` counts them. The player's pelvis-too-low stop is unchanged.

**B7a. Pelvis pivot (do it at the first floor stand).** Motive's pivot of the pelvis rigid body is where Motive put it (the markers'
centre unless moved), not the pelvis origin the policy was trained with; every target the policy sees is measured from the pelvis, so
an offset shifts them all. In simulation a pivot 10 cm low cut the returns from 100 % to 42 % (64 balls; corrected: 98 %). The player
checks it: while the robot stands on flat feet, the legs (joint angles + IMU, `pingpong/deploy/pelvis_height.py`) give the true pelvis
height, and every 5 s and at the end it logs
```
[player] pelvis height (feet flat, ...): legs 0.761 m, perception 0.668 m ... -> perception reads the pelvis 9.3 cm LOW: ...;
perception: --pelvis-pivot 0 0 +0.093 (added to its pivot z now, if one is set)
```
Restart perception with that value (`run --calibrate-first --pelvis-pivot 0 0 0.093`); it is saved in table_frame.json and kept by
later calibrations (`0 0 0` clears it). The next run should log `agree (within 5 mm)`. Only valid with the robot's weight on its feet
(hanging in the gantry with level feet looks the same to the legs); the sim's ready stance is 0.76 m. Redo it whenever the pelvis rigid
body is edited in Motive. Only the vertical part is measured; x / y stay Motive's.

**B8. Balls:** slow, well-placed serves from a launcher first; fit the ball and rubber models (`ball.yaml`) to real flights before judging.

**B9. Recording a session (where do the misses come from?).** Run the player with `--log` (logs go inside this workspace, git-ignored: `logs/pingpong/` for the robot, **`logs/pingpong-sim/` for every simulation player**: `--log` alone names the file `<shots|shadow|manual>_<date>_<time>.json`, `--log name.json` or a relative path puts it there too; `--script-plans name.json` also finds a shot log there by name): the runtime's shot recorder
keeps, per ball, the samples perception sent, every plan applied (the predicted ball at the strike, the racket target) and, every
control step, the paddle face from the joint angles. Then, on any computer with the pingpong folder:
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --log      # robot -> logs/pingpong/shots_<date>_<time>.json, written when it ends
python scripts/deploy/analyze_shots.py <RoboJuDo>/logs/pingpong/shots_20261102_1430.json --shots    # pingpong folder
```
With the Motive PC's `run_motive_pc.py run --record` the log also goes over to that PC when the program ends, after the motors are released, into one
file with Motive's data (`pingpong/deploy/recording.py`; `session.py --extract` takes it out again). It stays in `logs/pingpong/` too.
It splits each shot into the ball model (predicted vs seen ball at the strike), timing (swing vs ball at the hitting plane), the racket
(closest approach of the face to its target) and the ball's closest approach to the face. Compare with simulation, same command with
`-c g1_pingpong --log sim.json` (8 balls, all returned: ball model 5 mm, racket 27 mm ~40 ms after the commanded strike, ball 42 mm from
the face centre, 8/8 within the blade). The racket comes from the joints, not a tracked paddle. Motive at 120 Hz (the lab, 2026-11-02)
gives the estimator half the samples of the simulations (240 Hz): `--sensing optitrack120` simulates it.
**Perception guards (2026-11-02, from the first real shot logs).** Perception now (1) turns a pelvis that Motive solved upside down back
(a 180 deg turn about one of the rigid body's axes; the status line says `PELVIS UPSIDE DOWN in Motive N frames` - fix the rigid body:
more markers, asymmetric, clear of the arms), (2) drops ball candidates below the table top over the table (the glossy table's mirror
image; `table reflections dropped N`), (3) declares "turned" from the last 50 ms (a line fit, 3 cm back from the ball's nearest point)
instead of the last 3 samples: with 6 mm ball noise the old rule fired on every slow ball rising after the bounce (80/80 in a
synthetic test, 0/80 now) and stopped its plans; real hits are still detected (80/80, ~7 cm after the hit). "stalled" now also needs the
samples to sit within 2 cm. The recorder adds `joint_names`, `q`, `q_target` per step and `tilt` / `grav_err` (the pelvis pose against the
IMU's gravity: ~0 good, 100-180 upside down); analyze_shots prints both (joint target minus angle at the strike; shots with a bad pose).
`--racket-z-offset M` (player) adds M to the racket target's height in the policy's observation only: in simulation with a +90 g paddle
it did NOT help (0 cm 98.4 %, +4 cm 92.2 %, +7 cm 78.1 %: the policy follows only ~30-55 % of the shift and the sim arm barely sags) -
default 0; use it on the robot only as a logged experiment (the metadata records it) after the joint log shows where the arm sags.

**Weak tracking (opt-in, `run_perception.py ... --track-weak`).** A stickered ball seen with only 1-2 stickers (centre 1-2 cm off) still
helps the shot detector start and follow the ball - bridging frames the camera coverage loses (the lab: 17-29 % of frames without a
3-sticker sample over the far half) - but is never sent as a ball sample: the estimator sees 3+ stickers only; a shot still needs 2
good samples to start and "turned" looks at good samples only. Status line: `ball followed through 1-2 stickers N frames`. In
simulation with the lab's noise and far-half losses (`--sensing lab --far-drop 0.12`, 64 balls each): lost shots 4 -> 1, late plans
25 -> 21, returns 96.9 vs 95.3 % (1 ball, not significant). Try it on the robot and compare the logs' start x and lost shots.

**Ball noise (2026-11-02).** The lab's stickered ball scatters ~6 mm per axis after the sphere fit (first shot log), not ~1.4 mm as
simulated; with the estimator told 1 mm it reads the scatter as spin and its first plans miss by 23-31 cm. `g1_pingpong_real` now tells
it 7 mm (`PingPongPolicyCfg(noise=0.007)`; `--ball-noise-mm` overrides): in simulation with the lab's noise (`--sensing lab`: 120 Hz,
5.5 mm per sticker marker) first plans 235 -> 34 mm off, returned 89 % -> 94-97 % (64 balls). Perception's `--noise` can stay 1 mm.
**Capture times (2026-11-02).** Times used to be the arrival minus the sender's age, which carried the arrival's jitter (120 Hz frames
logged 6.6-8.3 ms apart, some 0.6 ms). Both receivers (perception from the relay, the player from perception) now take the sender's own
times - Motive's frame times, perception's capture times - plus the median offset to their clock (`pingpong/deploy/mocap.py` ClockMap):
the frames are back on the exact grid, the mean latency is unchanged. Perception's status and the player's 5 s line show `arrival jitter
removed p95 x ms` (how much was taken out). A relay without Motive's timestamps falls back to arrival minus age.

**Planner timing (2026-11-02).** On the robot the first plan's job took 36 ms median, 80 ms p95 (session 1751; re-plans 7 / 37 ms), each
20 ms one step of preparation lost. The jobs already run on a worker thread (the 50 Hz loop never waits for them, `n_busy` 0), so the
question is whether the CPU is slow or the thread waits for Python's interpreter lock. On the robot, player stopped, pingpong folder:
```bash
python scripts/deploy/planner_timing.py <RoboJuDo>/logs/pingpong/shots_1751.json     # robojudo env, PINGPONG_ROOT set; ~3 min
python scripts/deploy/planner_timing.py <RoboJuDo>/logs/pingpong/shots_1751.json --modes thread,process --extra-thread 500 0.2   # if inconclusive
```
It replays the log's balls through the player's runtime and times the jobs `alone` (nothing else running), as `thread` (as deployed, with
the 50 Hz loop and a receiver thread) and as a separate `process`, beside the live times. alone ~ live: the CPU is slow (the planner
must do less); thread ~ live >> alone: the lock (a planner process helps if `process` ~ `alone`); both << live: something the replay
does not run (the SDK / ROS threads: `--extra-thread`). On an x86 desktop (6 shots): first plan 13 ms alone, 18 thread, 22 process; with
a 500 Hz x 0.5 ms Python thread added, thread mode stalled once (re-plan 69 ms, the loop 50 ms late), process mode not at all.

**B10. Testing the planner and the policy apart (2026-11-02).** They meet only at the 12 command numbers of the swing clock.
*The planner alone* (offline, any computer with torch): would the ball have gone back with a perfect racket?
```bash
python scripts/deploy/planner_check.py shots_1751.json --checkpoint <run>/model_N.pt --shots     # pingpong folder
```
It fits the real ball in hindsight (all its samples, bounce and spin), puts an exact racket where and when each plan said, and flies
the ball with the sim's contact physics. Session 1751: of the 20 balls seen after their bounce with a sound fit, the LAST plan returns
18 (90 %; 16/17 when the ball was seen up to the strike, ball error 15 mm), the FIRST plan 3 (ball error 139 mm: the early plans
are far off, the re-plans fix them). 10 balls were lost at or before the bounce, 7 tracks were not one ball's flight (perception).
*The policy alone* - shadow swings, no ball: the player replays a log's plans to the swing clock at the times they were applied live
(`pingpong/deploy/script_plans.py`), ignoring balls; perception runs as usual for the pelvis. The recorder then gives the racket
against the same targets:
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --script-plans shots_1751.json --log      # robot (the shot log by name from logs/pingpong/)
python scripts/run_pingpong.py -c g1_pingpong_inproc --script-plans shots_1751.json --log    # sim reference -> logs/pingpong-sim/shadow_*.json (finds the robot's shots_1751.json in logs/pingpong/)
python scripts/deploy/analyze_shots.py <RoboJuDo>/logs/pingpong/shadow_<date>_<time>.json        # pingpong folder: its racket rows
```
The first scripted swing starts 3 s after the policy runs, each next one 1 s after the last swing is over (37 shots ~1.5 min); the
robot steps where the plans say. On the robot it keeps standing when done (Ctrl-C writes the log); in simulation it serves no ball and
ends. Same plans (1751): simulation racket 40 mm from its target (median; p90 172), normal 5.6 deg, +47 ms after the commanded strike;
live on the robot 101 mm (flips corrected), normal 18 deg, z -58 mm. The robot's shadow run separates the policy + robot from
perception's pelvis pose and the ball. A paddle rigid body in Motive (3-4 markers on the blade back) would check the joints' FK.

*The policy alone, live: you are the planner* (2026-11-03). The player takes swings typed in a console instead of the planner's
(`pingpong/deploy/manual_plans.py`; balls ignored, perception runs for the pelvis):
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --manual --log    # terminal 1 -> logs/pingpong/manual_<date>_<time>.json
# simulation: -c g1_pingpong_inproc --manual --window --log   (--window opens the MuJoCo viewer; --manual paces it to real time; log in logs/pingpong-sim/)
python scripts/deploy/planner_console.py                                                          # terminal 2, pingpong folder
```
A bare swing name (`fh_t100`, `bh_t125`, `bh_flick_t100`, ...; `list` shows them) is that swing's DEFAULT target: the typical row
of the planner table the run trained on (not the clip's own strike: the planner's face normal comes from the ball's physics and
differs from the clip's by 35-105 deg). Nudge it: `fh_t100 dz=-3cm dy=2cm`, `in=1.2` (s to the strike), `step=0.2,0` (forward,
left; the target moves with it), `speed=1.2`, `up=10` / `yaw=-5` (face normal, deg), `random [swing]` (a random training row),
`replan dz=2cm` (during the swing), `again`, `status`, `help`. Refused, with the reason: y/z beyond the planner's reach box (y +-25,
z -30..+10 cm from the swing's strike), a step beyond the run's footwork, a strike sooner than the swing's lead, a second swing while
one is on, a swing the run never trained with targets (`bh_banana_t100`). Allowed with a WARNING: x, normal or speed outside the
training rows. After each swing the console gets its result: the paddle face's closest approach to the target and when (as
`analyze_shots.py`), the normal's error, the pelvis against the station. The player listens on 127.0.0.1:7790; a console on another
computer: `--manual-host 0.0.0.0` on the player, `--host <robot>` on the console.
Simulation (inproc, 2026-11-03), defaults: fh_t100 3-13 mm, bh_t100 8, fh_t125 19, flick_t100 17, push 52, fh_high 13 mm at
+33..+50 ms, normal 3-11 deg; nudged fh_t100 dz -5 / +5 / dy -8 cm: 1 / 19 / 22 mm; step 0.3 m: 10 mm; up 10 deg: 6 mm, 3.4 deg;
a re-plan dz -4 cm mid-swing: 4 mm. FIRST FINDING: `random bh_flick_t125` row 600 (racket 2.3 m/s mostly sideways) makes the
policy present the OTHER face (normal 160 deg off, reproducible); the default and 5 other rows 9-15 deg.

## Watchdogs and stops

Every stop on the robot is RoboJuDo's guard stop: **legs and waist go limp at once (damped), the arms brace in the guard pose. The
robot falls unless the gantry or rope holds it** (in MuJoCo the pelvis drops from 0.79 to 0.39 m in 1.5 s). The control loop carries
the guard out, so after a stop the player keeps running and holds it **until Ctrl-C**; then it ends and the motors are released.
With `--log`, the record is written the moment the stop begins (on a thread, the stepping goes on) and again, whole, when the program
ends: a player that is killed instead of ended with that second Ctrl-C still leaves its log in `logs/pingpong/` (`logs/pingpong-sim/` in simulation).

| what stops | when |
|---|---|
| remote **A**, **Select** or **Start** | during play, and during the start-up ramp and blend (read from the robot's raw remote state there; held for 2 control steps, 40 ms, so one corrupted radio packet does not stop it) |
| **Ctrl-C** in the player's terminal | any time; a second Ctrl-C ends the program |
| watchdogs | perception's pelvis pose not fresh for `--stale-steps` steps (default 15 = 0.3 s), pelvis below 0.45 m or tilted more than `--max-tilt-deg` (40), a NaN in the targets |

Before perception is up nothing is commanded (the player gives up after `--wait-perception` s without moving). Without a stop button
on the remote the player refuses to apply torque. **A stop needs the player running**: if it is killed or hangs, the last command
stays - keep the rope on and Unitree's own stop (power) at hand. Not run on the robot: tested against a stand-in robot (the remote's
button word, start-up, the hold) and RoboJuDo's MuJoCo environment. A ball that comes while the robot is still in a swing is not
planned (`shots while busy`).

## Things to know before the first run

* **Targets beyond the joint range:** in about 5 % of steps the policy's targets lie past the stop (left ankle pitch up to ~0.6 rad,
  waist pitch ~0.5, waist roll ~0.4; printed at the end of a run). Training does the same, so it is what the policy expects; the motor
  pushes into the stop with up to ~14-17 N m. Watch ankle and waist temperatures; decide on clipping after a dry run.
* **Pelvis pose latency:** OptiTrack's pose is 10-30 ms old; the player carries it forward to the present at its fitted velocity.
* **Planner jobs on a worker thread** (`threaded=True` on the robot and in `g1_pingpong`), with numba's `nogil`, so a 20 ms job never holds
  up the 50 Hz loop; one math thread per process.
* **The ball model** (`ball.yaml`, from published values) predicts every plan: fit it to your ball, table and rubber.
* **Paddle mount:** about 2 degrees is tolerable (1 degree about the blade's long axis); weigh the parts `robot_parts.yaml` marks `estimate`.
* The robot must stand roughly at home, facing the table (within ~10 degrees), when the first ball comes.

## What is tested

| | |
|---|---|
| unit tests (A1) | shot detector (real flights, clutter, dropouts, a stray marker next to a static one), table frame, emulator, raw packet + UDP + calibration, perception messages + their wire format in both clock modes, table rigid body + marker layouts, stickered ball (centre within 1.4 mm p50 from 4+ markers, 2 mm from 3) |
| stickered ball, `sim_runtime.py --ball_stickers 6` (pingpong), 512 balls | returned 90.0 % vs 90.6 % with a one-marker ball (standard balls; 5 vs 2 balls differ, not significant), 86.9 % vs 86.5 % (topspin); every ball detected. Simulated: 8 cameras round the table 2.7 m up, a sticker seen when 2 face it within 65 deg, 10 % missed |
| `live_mujoco.py` on the shared code | identical to the original script shot for shot (224 shots, 4 settings) |
| `scripts/deploy/sim_runtime.py` (pingpong) | 512 balls: 90.8 % with emulated OptiTrack vs 92.8 % with ideal inputs (not significant); splitting perception out changed none of the 512 shots |
| the two programs in simulation (A2) | 8/8 and 7/8 on two ball sequences, the same as the one-process run; perception calibrated exactly; either start order; 0 lockstep timeouts |
| perception against `fake_relay.py` (real-time timestamps) | calibrates the relay's frame, 240 frames/s, shots detected |
| `natnet_relay.py` against a fake Motive (pingpong `tests/deploy/test_natnet_relay.py`) | NatNet 4.1 packets as the lab client parses them, y-up: pelvis pose, the table's 8 markers (occluded left out), unlabeled markers, latency 4.5 ms from the camera timestamps; the chain fake Motive -> relay -> perception calibrates the table exactly and detects the stickered ball's serves |
| pelvis pivot (`tests/deploy/test_pelvis_pivot.py`, dual sim) | legs' FK = MuJoCo's to 0.0000 mm (100 random poses); `--pelvis-pivot` reads the truth within 0.06 mm at any heading / tilt / rigid body axes; dual sim with a 10 cm fake pivot (`--fake-pivot 0 0 0.10`): the player measured +0.100, returns 100 % / 42.2 % / 98.4 % (no pivot / uncorrected / corrected, 64 balls each) |
| **not tested** | anything with a real Motive or on the G1: the relay on a real stream, `UnitreeCppEnv` with this policy, `prepare()` to the ready pose, the remote's stops, motor delay, the real ball model, the watchdogs against a real fault |
