"""Runner for the reward-design comparison (issue #35, spec #26, ADR 0002).

    python -m scripts.runner sweep [--parallel N] [--root runs] [--designs D1 D2 ...]
    python -m scripts.runner full  [--parallel N] [--root runs] [--designs D1 D2 ...]

Launches headless training runs (`main.py` with HEADLESS=1) as
subprocesses, each in its own run directory:

    <root>/sweep/<design>/<config>/seed<N>   tuning sweep, SWEEP_BUDGET steps
    <root>/full/<design>/<config>/seed<N>    full runs, FULL_BUDGET steps

`sweep` runs every design's grid (GRIDS) × SWEEP_SEEDS. A design whose
upstream designs haven't been selected yet waits for them: D1 and D2 first,
then D3, D4 and D6 (they share D2's terminal), then D5 (D4's TTC_MAX too).
Once all of a design's sweep runs have finished, the selection rule picks
its config and writes `<root>/sweep/<design>/selection.json`. Deleting that
file only scores the finished runs again; to sweep anew, move the design's
run directories away too.

`full` runs FULL_SEEDS from each design's selected config and refuses a
design without a selection record.

Both modes read each run's manifest: finished runs are skipped, unfinished
ones are launched again and resume in place. A run directory whose manifest
has other constants or another budget than the run should (an upstream
selection or a budget changed since) is never reused: its design stops
with a message, to be moved away by hand. A design whose module isn't
in game/reward/ yet is skipped with a message. Each run's output goes to
`runner.log` in its run directory.

Grids may be adjusted before a design's sweep starts by writing
`<root>/grids.json`, mapping a design to new values for any of its axes,
e.g. {"D3": {"CROSS_TRACK_WEIGHT": [0.05, 0.1]}}. It is read once when the runner
starts. The change is recorded in the design's selection record.
"""
import argparse
import csv
import dataclasses
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from game import game_eval, game_run, reward as reward_designs  # noqa: E402

SWEEP = "sweep"
FULL = "full"
SWEEP_BUDGET = 250_000
FULL_BUDGET = 1_000_000
# Disjoint from the full runs' seeds, so a full run never repeats the
# initial weights and early exploration of the sweep run that chose its
# config.
SWEEP_SEEDS = (1000, 1001)
FULL_SEEDS = (0, 1, 2, 3, 4)
TRACK = "template5"
SELECTION_NAME = "selection.json"
GRIDS_NAME = "grids.json"
LOG_NAME = "runner.log"
SELECTION_RULE = (
    "On the final evaluation round, averaged over the sweep seeds: mean "
    "completion highest first, then crash rate lowest, then mean lap time "
    "lowest (over the seeds that completed a lap; none counts as infinite). "
    "A tie on all three goes to the config listed first in the grid.")


@dataclasses.dataclass(frozen=True)
class Grid:
    """One design's tuning sweep.

    `axes` are the swept values, in grid order (the first axis varies
    slowest). A point's constants are `fixed`, then the constants inherited
    from the upstream designs' selected configs (`inherits`: design -> keys),
    then `derive(point)`. The constant names are the design module's config
    keys.
    """
    design: str
    axes: Tuple[Tuple[str, Tuple], ...]
    fixed: Mapping[str, object] = dataclasses.field(default_factory=dict)
    inherits: Mapping[str, Tuple[str, ...]] = dataclasses.field(
        default_factory=dict)
    derive: Optional[Callable[[Mapping[str, object]], Dict[str, object]]] = None

    @property
    def upstream(self):
        return tuple(self.inherits)

    def with_axes(self, axes):
        return dataclasses.replace(self, axes=tuple(axes))

    def points(self):
        """Every combination of axis values, in grid order."""
        points = [{}]
        for name, values in self.axes:
            points = [dict(point, **{name: value})
                      for point in points for value in values]
        return points

    def constants(self, point, selections):
        """The REWARD_CONSTANTS of one grid point, given the upstream
        designs' selection records."""
        constants = dict(self.fixed)
        for upstream, keys in self.inherits.items():
            selected = selections[upstream]["selected"]["constants"]
            for key in keys:
                constants[key] = selected[key]
        constants.update(self.derive(point) if self.derive else point)
        return constants


def _d2_terminal(point):
    # Swept as λ and the ratio η/λ, so the speed-scaled part is set
    # relative to the fixed one.
    return {"CRASH_BASE": point["CRASH_BASE"],
            "CRASH_SEVERITY": point["CRASH_BASE"] * point["SEVERITY_RATIO"]}


_D2_TERMINAL = ("CRASH_BASE", "CRASH_SEVERITY")

# The grids of spec #26, in sweep order. Every constant a grid sets must be
# a key of its design's config (tests/test_runner.py checks the designs
# that exist; D5's and D6's keys are fixed here for their modules to use). Edit grids.json, not these, to
# adjust a grid: these are the reference a selection record's grid
# changes are measured against.
GRIDS = (
    Grid("D1", (("CHECKPOINT_BONUS", (25, 50, 100, 200)),)),
    Grid("D2", (("CRASH_BASE", (10, 30)), ("SEVERITY_RATIO", (0.25, 1))),
         derive=_d2_terminal),
    Grid("D3", (("CROSS_TRACK_WEIGHT", (0.1, 0.5)),
                ("HEADING_WEIGHT", (0.5, 1))),
         inherits={"D2": _D2_TERMINAL}),
    Grid("D4", (("TTC_MAX", (3, 8)), ("W_TTC", (0.1, 0.5))),
         fixed={"W_LANE": 0.1}, inherits={"D2": _D2_TERMINAL}),
    Grid("D6", (("TAU", (-0.05, -0.1, -0.2, -0.4)),),
         inherits={"D2": _D2_TERMINAL}),
    Grid("D5", (("GATE_EPSILON", (0.05, 0.2)), ("LANE_GATE", (True, False))),
         inherits={"D2": _D2_TERMINAL, "D4": ("TTC_MAX",)}),
)
DESIGN_ORDER = tuple(grid.design for grid in GRIDS)


def _format_value(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def config_label(point):
    """A grid point's name, used for its run directories:
    "CRASH_BASE=10,SEVERITY_RATIO=0.25"."""
    return ",".join(f"{name}={_format_value(value)}"
                    for name, value in point.items())


@dataclasses.dataclass(frozen=True)
class RunSpec:
    mode: str
    design: str
    config: str
    seed: int
    budget: int
    constants: Mapping[str, object]
    run_dir: str

    def env(self):
        """The env vars that launch (or resume) this run."""
        return {
            "HEADLESS": "1",
            "RUN_DIR": self.run_dir,
            "SEED": str(self.seed),
            "TRAIN_STEPS": str(self.budget),
            # Pinned, so the caller's shell can't change the track.
            "TRACK_TEMPLATE": TRACK,
            "REWARD_DESIGN": self.design,
            "REWARD_CONFIG": reward_designs.DEFAULT_CONFIG,
            "REWARD_CONSTANTS": json.dumps(dict(self.constants),
                                           sort_keys=True),
        }


def run_status(run_dir):
    """"finished", "running" (started, not finished) or None (not started),
    from the run's manifest."""
    manifest = game_run.read_manifest(run_dir)
    return None if manifest is None else manifest.get("status")


def is_finished(run_dir):
    return run_status(run_dir) == game_run.STATUS_FINISHED


def conflict(run):
    """Why the run directory can't hold this run (its manifest records other
    constants or another budget), or None."""
    manifest = game_run.read_manifest(run.run_dir)
    if manifest is None:
        return None
    recorded = manifest.get("reward_overrides")
    if recorded is not None and recorded != dict(run.constants):
        return f"it was made with constants {recorded}, not {dict(run.constants)}"
    if manifest.get("budget", run.budget) != run.budget:
        return f"its budget is {manifest['budget']}, not {run.budget}"
    return None


# ---------------------------------------------------------------- selection

@dataclasses.dataclass(frozen=True)
class ConfigScore:
    """A config's final evaluation round, averaged over the sweep seeds."""
    completion: float
    crash_rate: float
    lap_time: float  # math.inf when no seed completed a lap

    def key(self):
        return (-self.completion, self.crash_rate, self.lap_time)


def final_round(run_dir):
    """The last evaluation round in the run's eval_metrics.csv (the final
    round, at the budget, in a finished run)."""
    path = os.path.join(run_dir, "logs", "eval_metrics.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no evaluation rounds")
    # max keeps the first maximum: reversed, so a rerun round (same step,
    # logged again after an interrupt) wins over the stale one.
    row = max(reversed(rows), key=lambda r: int(r["step"]))
    missing = {"mean_completion", "crash_rate", "mean_lap_time"} - set(row)
    if missing:
        raise ValueError(f"{path} has no {sorted(missing)} columns; not an "
                         f"evaluation protocol run")
    return row


def score(rounds):
    """ConfigScore of a config from its seeds' final rounds (eval_metrics.csv
    rows). Lap time is averaged over the seeds that completed a lap."""
    if not rounds:
        raise ValueError("no final rounds to score")
    completion = sum(float(r["mean_completion"]) for r in rounds) / len(rounds)
    crash_rate = sum(float(r["crash_rate"]) for r in rounds) / len(rounds)
    lap_times = [float(r["mean_lap_time"]) for r in rounds
                 if r["mean_lap_time"] not in ("", None)]
    lap_time = sum(lap_times) / len(lap_times) if lap_times else math.inf
    return ConfigScore(completion, crash_rate, lap_time)


def select(scores):
    """Index of the selected config in `scores` (in grid order): completion
    highest, then crash rate lowest, then lap time lowest; the first one on
    a full tie."""
    if not scores:
        raise ValueError("no configs to select from")
    return min(range(len(scores)), key=lambda i: (scores[i].key(), i))


# ---------------------------------------------------------------- the runner

def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _json_value(value):
    return None if isinstance(value, float) and math.isinf(value) else value


class Runner:
    """Works through one mode of the comparison matrix.

    `command` is what launches one run (with RunSpec.env() added to the
    environment), from `cwd`. `available` lists the designs that have a
    module in game/reward/.
    """

    def __init__(self, root, parallel=1, command=None, cwd=REPO_ROOT,
                 available=None, grids=GRIDS, sweep_seeds=SWEEP_SEEDS,
                 full_seeds=FULL_SEEDS, sweep_budget=SWEEP_BUDGET,
                 full_budget=FULL_BUDGET, poll_seconds=1.0, out=print):
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        self.root = os.path.abspath(root)
        self.parallel = parallel
        self.command = list(command or [sys.executable, "main.py"])
        self.cwd = cwd
        self.available = set(reward_designs.design_ids()
                             if available is None else available)
        self.spec_grids = {grid.design: grid for grid in grids}
        # Read once: a grid must not change under a sweep in progress.
        self.grid_overrides = _read_json(
            os.path.join(self.root, GRIDS_NAME)) or {}
        unknown = set(self.grid_overrides) - set(self.spec_grids)
        if unknown:
            raise ValueError(f"{GRIDS_NAME}: unknown designs {sorted(unknown)}")
        self.grids = {design: self._grid(design) for design in self.spec_grids}
        self.design_order = tuple(grid.design for grid in grids)
        self.sweep_seeds = tuple(sweep_seeds)
        self.full_seeds = tuple(full_seeds)
        self.sweep_budget = sweep_budget
        self.full_budget = full_budget
        self.poll_seconds = poll_seconds
        self.out = out

    # Paths and records.

    def run_dir(self, mode, design, config, seed):
        return os.path.join(self.root, mode, design, config, f"seed{seed}")

    def selection_path(self, design):
        return os.path.join(self.root, SWEEP, design, SELECTION_NAME)

    def selection(self, design):
        return _read_json(self.selection_path(design))

    def grid(self, design):
        """The design's grid with grids.json's changes applied, and the
        changes: {axis: {"spec": [...], "used": [...]}}."""
        return self.grids[design]

    def _grid(self, design):
        grid = self.spec_grids[design]
        overrides = self.grid_overrides.get(design, {})
        axes = dict(grid.axes)
        unknown = set(overrides) - set(axes)
        if unknown:
            raise ValueError(f"{GRIDS_NAME}: {design} has no axes "
                             f"{sorted(unknown)}; its axes are {list(axes)}")
        changes = {}
        for name, values in overrides.items():
            values = tuple(values)
            if not values:
                raise ValueError(f"{GRIDS_NAME}: {design} {name} is empty")
            if values != axes[name]:
                changes[name] = {"spec": list(axes[name]), "used": list(values)}
                axes[name] = values
        grid = grid.with_axes((name, axes[name]) for name, _ in grid.axes)
        labels = [config_label(point) for point in grid.points()]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{design}: two grid points share a name "
                             f"({labels}); use values that differ visibly")
        return grid, changes

    def sweep_runs(self, design):
        """The design's sweep runs, grouped per config, in grid order:
        [(label, constants, [RunSpec per seed])]. Needs its upstream
        selections."""
        grid, _ = self.grid(design)
        selections = {up: self.selection(up) for up in grid.upstream}
        configs = []
        for point in grid.points():
            label = config_label(point)
            constants = grid.constants(point, selections)
            runs = [RunSpec(SWEEP, design, label, seed, self.sweep_budget,
                            constants, self.run_dir(SWEEP, design, label, seed))
                    for seed in self.sweep_seeds]
            configs.append((label, constants, runs))
        return configs

    def full_runs(self, design):
        selected = self.selection(design)["selected"]
        return [RunSpec(FULL, design, selected["config"], seed,
                        self.full_budget, selected["constants"],
                        self.run_dir(FULL, design, selected["config"], seed))
                for seed in self.full_seeds]

    def write_selection(self, design):
        """Apply the selection rule to the design's finished sweep and write
        its selection record. Returns the record."""
        grid, changes = self.grid(design)
        configs = self.sweep_runs(design)
        scores, entries = [], []
        for label, constants, runs in configs:
            rounds = [final_round(run.run_dir) for run in runs]
            config_score = score(rounds)
            scores.append(config_score)
            entries.append({
                "config": label,
                "constants": constants,
                "completion": config_score.completion,
                "crash_rate": config_score.crash_rate,
                "lap_time": _json_value(config_score.lap_time),
                "seeds": {
                    str(run.seed): {
                        "run_dir": os.path.relpath(run.run_dir, self.root),
                        "step": int(row["step"]),
                        "mean_completion": float(row["mean_completion"]),
                        "crash_rate": float(row["crash_rate"]),
                        "mean_lap_time": (float(row["mean_lap_time"])
                                          if row["mean_lap_time"] else None),
                    }
                    for run, row in zip(runs, rounds)},
            })
        chosen = select(scores)
        order = sorted(range(len(scores)), key=lambda i: (scores[i].key(), i))
        for rank, index in enumerate(order, 1):
            entries[index]["rank"] = rank
        record = {
            "design": design,
            "rule": SELECTION_RULE,
            "eval_protocol": game_eval.PROTOCOL_VERSION,
            "budget": self.sweep_budget,
            "seeds": list(self.sweep_seeds),
            "grid": {name: list(values) for name, values in grid.axes},
            "fixed": dict(grid.fixed),
            "inherited": {
                up: {key: self.selection(up)["selected"]["constants"][key]
                     for key in keys}
                for up, keys in grid.inherits.items()},
            "grid_changes": changes,
            "configs": entries,
            "selected": {"config": entries[chosen]["config"],
                         "constants": entries[chosen]["constants"]},
            "selected_at": _now(),
        }
        _write_json(self.selection_path(design), record)
        self.out(f"{design}: selected {record['selected']['config']} "
                 f"({self.selection_path(design)})")
        return record

    # Scheduling.

    def _designs(self, designs):
        designs = list(designs or self.design_order)
        unknown = [d for d in designs if d not in self.spec_grids]
        if unknown:
            raise ValueError(f"unknown designs {unknown}; expected some of "
                             f"{', '.join(self.design_order)}")
        # Always in sweep order, whatever order they were given in.
        return [d for d in self.design_order if d in designs]

    def _available(self, designs):
        kept = []
        for design in designs:
            if design in self.available:
                kept.append(design)
            else:
                self.out(f"{design}: skipped, no reward design module for it "
                         f"in game/reward/ yet")
        return kept

    def sweep(self, designs=None):
        """Run the tuning sweep of `designs` (default all), each once its
        upstream selections exist, and write each design's selection record
        as soon as its sweep has finished. Returns True if every requested
        design has a selection record."""
        designs = self._available(self._designs(designs))
        reported = set()  # designs whose state was already printed
        stuck = set()  # waiting on an upstream design that can't be selected

        def report(design, message):
            if design not in reported:
                reported.add(design)
                self.out(f"{design}: {message}")

        def plan(failed, busy):
            """Runs to launch now. Writes the selection of every design
            whose sweep has just finished."""
            runs = []
            for design in designs:
                record = self.selection(design)
                if record is not None:
                    report(design, f"selected {record['selected']['config']}")
                    continue
                upstream = self.spec_grids[design].upstream
                missing = [up for up in upstream if self.selection(up) is None]
                if missing:
                    # Waits while an upstream design can still be selected
                    # by this invocation.
                    blockers = [up for up in missing
                                if up not in designs or up in failed
                                or up in stuck]
                    if blockers:
                        stuck.add(design)
                        report(design, f"not started, it needs the "
                                       f"selection of {', '.join(blockers)}")
                    continue
                if design in failed:
                    continue
                sweep = [run for _, _, group in self.sweep_runs(design)
                         for run in group]
                if not self._no_conflicts(sweep):
                    failed.add(design)
                    continue
                unfinished = [run for run in sweep
                              if not is_finished(run.run_dir)]
                if not unfinished:
                    try:
                        self.write_selection(design)
                    except (ValueError, KeyError, OSError) as error:
                        self.out(f"{design}: can't select a config: {error}")
                        failed.add(design)
                        continue
                    reported.add(design)
                    continue
                runs.extend(run for run in unfinished
                            if run.run_dir not in busy)
            return runs

        failed = self._execute(plan, by_design=True)
        for design in designs:
            if design in failed:
                self.out(f"{design}: sweep stopped, no selection written")
        return all(self.selection(design) is not None for design in designs)

    def full(self, designs=None):
        """Run the full runs of `designs` (default all) from their selected
        configs. Designs without a selection record are refused. Returns True
        if every requested design's full runs finished."""
        designs = self._available(self._designs(designs))
        ok = True
        runs = []
        for design in designs:
            if self.selection(design) is None:
                self.out(f"{design}: refused, no selection record "
                         f"({self.selection_path(design)}); run its sweep "
                         f"first")
                ok = False
                continue
            full = self.full_runs(design)
            if not self._no_conflicts(full):
                ok = False
                continue
            unfinished = [run for run in full if not is_finished(run.run_dir)]
            if not unfinished:
                self.out(f"{design}: full runs already finished")
            runs.extend(unfinished)
        # Full runs are independent: one that doesn't finish stops no other.
        failed = self._execute(
            lambda failed, busy: [run for run in runs
                                  if run.run_dir not in busy],
            by_design=False)
        return ok and not failed

    def _no_conflicts(self, runs):
        """True if no run directory holds another run (see `conflict`);
        prints the ones that do."""
        clashes = [(run, conflict(run)) for run in runs]
        clashes = [(run, why) for run, why in clashes if why]
        for run, why in clashes:
            self.out(f"{run.design}: {self._name(run)} can't be reused, {why}; "
                     f"move it away to run it again")
        return not clashes

    def _execute(self, plan, by_design):
        """Launch the runs `plan(failed, busy)` returns, at most `parallel`
        at once, asking it again whenever a run ends, until it has nothing
        new and none is running. `busy` holds the run directories already
        launched by this call (each run is launched at most once). A run
        that ends unfinished adds its design to `failed` and, with
        `by_design`, stops that design's other queued runs (a sweep can't be
        selected from anyway). Returns `failed`."""
        failed, busy = set(), set()
        active = []  # (process, log file, run)
        try:
            while True:
                queue = [run for run in plan(failed, busy)
                         if not (by_design and run.design in failed)]
                while queue and len(active) < self.parallel:
                    run = queue.pop(0)
                    busy.add(run.run_dir)
                    active.append(self._launch(run))
                if not active:
                    return failed
                time.sleep(self.poll_seconds)
                still_active = []
                for process, log, run in active:
                    if process.poll() is None:
                        still_active.append((process, log, run))
                        continue
                    log.close()
                    if is_finished(run.run_dir):
                        self.out(f"finished {self._name(run)}")
                    else:
                        self.out(f"did not finish {self._name(run)} (exit "
                                 f"code {process.returncode}, see "
                                 f"{os.path.join(run.run_dir, LOG_NAME)})")
                        failed.add(run.design)
                active = still_active
        except BaseException as error:
            # Ctrl+C reaches the runs too (same process group). On any other
            # error, interrupt them the same way. Either way each saves its
            # checkpoint and stays resumable; wait for them to do so.
            if not isinstance(error, KeyboardInterrupt):
                for process, _, _ in active:
                    _interrupt(process)
            self.out("\nStopping, waiting for the runs to save...")
            for process, log, _ in active:
                process.wait()
                log.close()
            raise

    def _name(self, run):
        return os.path.relpath(run.run_dir, self.root)

    def _launch(self, run):
        resuming = run_status(run.run_dir) is not None
        self.out(f"{'resuming' if resuming else 'starting'} {self._name(run)}")
        os.makedirs(run.run_dir, exist_ok=True)
        log = open(os.path.join(run.run_dir, LOG_NAME), "a", encoding="utf-8")
        env = dict(os.environ, **run.env())
        try:
            process = subprocess.Popen(self.command, cwd=self.cwd, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
        except BaseException:
            log.close()
            raise
        return process, log, run


def _interrupt(process):
    """Ask a run to stop as Ctrl+C would (it saves first)."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        process.terminate()  # no SIGINT for a child on Windows
    else:
        process.send_signal(signal.SIGINT)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the reward-design comparison: the tuning sweep, or "
                    "the full runs from the selected configs.")
    parser.add_argument("mode", choices=(SWEEP, FULL))
    parser.add_argument("--parallel", type=int, default=1,
                        help="runs at once (default 1)")
    parser.add_argument("--root", default="runs",
                        help="directory holding every run (default runs)")
    parser.add_argument("--designs", nargs="+", metavar="ID",
                        help=f"only these designs (default all: "
                             f"{' '.join(DESIGN_ORDER)})")
    args = parser.parse_args(argv)
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    try:
        runner = Runner(args.root, parallel=args.parallel)
        if args.mode == SWEEP:
            ok = runner.sweep(args.designs)
        else:
            ok = runner.full(args.designs)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return 130
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
