"""The game's "Command" panel: the page shows run_pingpong.py's command, lists the files it can name, and runs another one.

Only this game's command: words for run_pingpong.py's own parser, never a shell, and always -c g1_pingpong_game (no robot can be reached from
the page). A new command starts the program again in the same terminal (same process id, same port). If it cannot start, the one before it comes
back and the page says why.
"""

import json
import os
import re
import shlex
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCRIPT = "scripts/run_pingpong.py"
AIM_DIR = "data/aim_calib"
BACK, WHY = "ROBOJUDO_GAME_BACK", "ROBOJUDO_GAME_WHY"  # environment: the command to go back to, and why it came back

roots = []  # the pingpong packages, the first one's files winning (pingpong_game.use_game_root sets it)
given_root = None  # PINGPONG_ROOT as the user had it
next_args = None  # the command to start when this one has ended
opened = False  # has the page been up?


def check_args(a):
    """run_pingpong.py's parsed options: do they go with the game? ValueError says what does not."""
    from pingpong_noise import parse

    for k in ("balls", "env_idx", "n_shots", "random", "script_plans", "manual", "raw_to", "dry_run"):
        if getattr(a, k) not in (None, False):
            raise ValueError(f"--{k.replace('_', '-')} does not go with g1_pingpong_game: you throw the balls")
    try:
        parse(a.noise)
    except ValueError as e:
        raise ValueError(f"--noise: {e}") from None
    if a.log and a.log.endswith(".npz"):
        raise ValueError("--log: g1_pingpong_game writes a .json only")


def words_of(text):
    """The options in a typed command: '[python] .../run_pingpong.py -c ...' or only '-c ...'."""
    try:
        w = shlex.split(re.sub(r"\\\r?\n", " ", text))
    except ValueError as e:
        raise ValueError(f"The command cannot be read: {e}.") from None
    if w and w[0].startswith("-"):
        return w
    i = next((i for i, x in enumerate(w[:2]) if os.path.basename(x) == "run_pingpong.py"), None)
    if i is None or (i == 1 and not re.fullmatch(r"python[\d.]*", os.path.basename(w[0]))):
        raise ValueError(f"Only the game's own command runs here: python {SCRIPT} -c g1_pingpong_game ...")
    return w[i + 1:]


def find(name, *bases):
    return next((p for p in (Path(b) / name for b in bases) if p.is_file()), None)


def check_command(text, parser, joints, host, port):
    """A command typed in the page -> its options, or ValueError with the reason in plain words."""
    w = words_of(text)
    if {"-h", "--help"} & set(w):
        raise ValueError("--help prints in a terminal only.")
    ap = parser()

    def error(message):
        raise ValueError(message)

    ap.error = error
    a = ap.parse_args(w)
    if a.config != "g1_pingpong_game":
        raise ValueError(f"-c {a.config}: this page runs -c g1_pingpong_game only.")
    check_args(a)
    if a.game_port != port:
        if any(x.startswith("--game-p") for x in w):
            raise ValueError(f"--game-port {a.game_port}: this page stays on port {port}. Another port needs a start from the terminal.")
        w += ["--game-port", str(port)]
    if a.game_host != host:
        if any(x.startswith("--game-h") for x in w):
            raise ValueError(f"--game-host {a.game_host}: this page stays on {host}. Another one needs a start from the terminal.")
        w += ["--game-host", host]
    if a.checkpoint and (not a.checkpoint.endswith(".pt") or not find(a.checkpoint, os.getcwd(), *roots)):
        raise ValueError(f"--checkpoint {a.checkpoint}: no such .pt file.")
    for flag, x in (("--actor-path", a.actor_path), ("--aim-correction", a.aim_correction), ("--aim-late", a.aim_late)):
        if x and not find(x, *(([os.getcwd()] if flag == "--actor-path" else []) + list(roots))):
            raise ValueError(f"{flag} {x}: no such file.")
    if a.aim_late and not a.aim_correction:
        raise ValueError("--aim-late needs --aim-correction as well.")
    for flag, x in (("--log", a.log), ("--pose-record", a.pose_record)):
        if x and (os.path.isabs(x) or ".." in Path(x).parts):
            raise ValueError(f"{flag} {x}: from this page only a name, it goes into logs/pingpong-sim/.")
    for flag, items in (("--joint-correction", a.joint_correction), ("--joint-reading-error", a.joint_reading_error)):
        for x in items or ():
            name, sep, deg = x.partition("=")
            try:
                ok = bool(sep) and abs(float(deg)) <= 90
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{flag} {x}: JOINT=DEGREES (at most 90), e.g. right_shoulder_roll_joint=-7")
            if name.strip() not in joints:
                raise ValueError(f"{flag} {x}: the robot has no joint {name!r}.")
    return w


_seen = {}  # aim files already read: path -> (mtime, type, range)


def aim_files():
    """The aim files on disk now: {file, kind: mlp / mlp_late, range, model: the checkpoint's number in the name}."""
    out = {}
    for r in roots:
        for f in sorted((r / AIM_DIR).glob("aim_*.json")):
            if f.name in out:
                continue
            try:
                m = f.stat().st_mtime
                if _seen.get(f, (None,))[0] != m:
                    d = json.loads(f.read_text())
                    _seen[f] = (m, "late" if d.get("type") == "mlp_late" else "aim", d.get("aim_range", "inner"))
            except (OSError, ValueError, AttributeError):  # (being written just now)
                continue
            n = re.search(r"\d{4,}", f.name)
            out[f.name] = dict(path=f"{AIM_DIR}/{f.name}", name=f.stem, kind=_seen[f][1], range=_seen[f][2], model=int(n.group()) if n else None)
    return [out[k] for k in sorted(out)]


def options(joints):
    """What the panel's lists show, read from the folders each time."""
    base = REPO / "assets" / "motions" / "g1"
    cks = []
    for f in sorted(base.glob("*pingpong*/**/*.pt")):
        n = re.search(r"(\d+)$", f.stem)
        cks.append(dict(path=str(f.relative_to(REPO)), name=f"{f.parent.relative_to(base)} / {f.stem}", model=int(n.group(1)) if n else None,
                        ok=(f.parent / "params" / "training.yaml").is_file()))
    return dict(checkpoints=cks, aim=aim_files(), joints=list(joints), args=sys.argv[1:], why=os.environ.get(WHY, ""))


def _start(args, back=None, why=""):
    """This program again, in this process, with other options."""
    for k, v in ((BACK, json.dumps(back) if back is not None else None), (WHY, why or None), ("PINGPONG_ROOT", given_root)):
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    print(f"\n=== {'back to' if why else 'starting'}: python {SCRIPT} {' '.join(shlex.quote(x) for x in args)}\n", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, str(HERE / "run_pingpong.py"), *args])


def supervise(main):
    """run_pingpong.py's main() for the game, then the command the page asked for, if any."""
    back = os.environ.pop(BACK, None)
    try:
        code = main()
    except (Exception, SystemExit) as e:
        if back is None or opened or (isinstance(e, SystemExit) and not e.code):
            raise
        traceback.print_exc()
        text = str(e) or type(e).__name__
        _start(json.loads(back), why=text[-600:])
    if next_args is not None:
        _start(next_args, back=sys.argv[1:])
    return code
