"""Comparison report: driving-outcome and learning-performance tables
(issue #36, spec #26, ADR 0002).

    python -m scripts.report [--root runs] [--out DIR] [--protocol N] [--budget N]

Reads every finished full run under `<root>/full` (the runner's layout) of
the given evaluation protocol and budget, and writes a dated report folder,
`<root>/reports/<YYYY-MM-DD>` unless --out is given.
Each table goes out as markdown and as CSV, and `report.md` holds them all,
plus the plots of scripts/report_plots.py (issue #37), linked as PNGs.

Statistics are over a design's seeds (scripts/report_stats.py): IQM with a
95 % percentile bootstrap CI, and the probability of improvement over D1.
Episode reward is never compared across designs: each design has its own
reward scale, so the tables hold only driving outcomes.
"""
import argparse
import dataclasses
import datetime
import json
import math
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from game import game_eval, game_run  # noqa: E402
from scripts import report_plots, report_stats, runner  # noqa: E402

BASELINE = "D1"

# Driving outcomes compared across designs, from an evaluation round's
# summary (eval_metrics.csv), with whether a higher value is better.
OUTCOME_METRICS = (
    ("mean_completion", True),
    ("success_rate", True),
    ("crash_rate", False),
    ("stall_rate", False),
    ("mean_lap_time", False),
    ("mean_speed", True),
    ("min_ray_distance", True),  # wall clearance
    ("action_change_rate", False),  # comfort, per 100 steps
    ("steering_reversal_rate", False),
    ("throttle_reversal_rate", False),
)


def _design_key(design):
    """D1 … D6 in number order, anything else after them."""
    number = design[1:]
    return (0, int(number), "") if design[:1] == "D" and number.isdigit() \
        else (1, 0, design)


@dataclasses.dataclass(frozen=True)
class RunLog:
    """One run's eval_metrics.csv: `log` every row as written, `rounds` one
    per step in step order, a round logged again after an interrupt
    replacing the earlier row. `budget` is the run's training budget,
    `run_dir` its directory and `seed` its manifest's seed."""
    log: pd.DataFrame
    budget: int
    run_dir: Optional[str] = None
    seed: Optional[int] = None

    @property
    def rounds(self):
        return (self.log.drop_duplicates("step", keep="last")
                .sort_values("step", kind="stable").reset_index(drop=True))


REQUIRED_ROUND_COLUMNS = {"step", "min_laps", "new_best",
                          *(metric for metric, _ in OUTCOME_METRICS)}


def _rounds_or_reason(run_dir, budget, seed):
    """(RunLog, None), or (None, why the run's eval log can't be used)."""
    path = os.path.join(run_dir, "logs", "eval_metrics.csv")
    if not os.path.exists(path):
        return None, "no evaluation rounds (no logs/eval_metrics.csv)"
    rounds = pd.read_csv(path)
    missing = REQUIRED_ROUND_COLUMNS - set(rounds.columns)
    if missing:
        return None, (f"eval_metrics.csv lacks {sorted(missing)}: not an "
                      f"evaluation-protocol log")
    if rounds.empty:
        return None, "no evaluation rounds"
    return RunLog(rounds, budget, run_dir, seed), None


def load_selections(root, protocol):
    """({design: selection record}, excluded) for the runner's sweep
    selection records of this protocol version."""
    selections, excluded = {}, []
    sweep = os.path.join(root, "sweep")
    for design in sorted(os.listdir(sweep)) if os.path.isdir(sweep) else []:
        path = os.path.join(sweep, design, "selection.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        if record.get("eval_protocol") != protocol:
            excluded.append((os.path.relpath(path, root),
                             f"evaluation protocol "
                             f"{record.get('eval_protocol')}, not {protocol}"))
            continue
        selections[record.get("design", design).upper()] = record
    return selections, excluded


def find_runs(root):
    """Every run directory (one holding a manifest) under `<root>/full`."""
    runs = []
    for directory, _, files in os.walk(os.path.join(root, "full")):
        if game_run.MANIFEST_NAME in files:
            runs.append(directory)
    return sorted(runs)


def _exclusion(manifest, protocol, budget, selection):
    """Why a run can't be reported, or None. `selection` is its design's
    selection record, if any."""
    if manifest.get("eval_protocol") != protocol:
        recorded = manifest.get("eval_protocol")
        return (f"evaluation protocol "
                f"{'none' if recorded is None else recorded}, not {protocol}")
    if manifest.get("status") != game_run.STATUS_FINISHED:
        return "not finished: its last round is not the final policy"
    if manifest.get("budget") != budget:
        return f"budget {manifest.get('budget')}, not {budget}"
    if (selection is not None and manifest.get("reward_overrides")
            != selection["selected"]["constants"]):
        return (f"not the selected config "
                f"({selection['selected']['config']})")
    return None


def load_runs(root, protocol, budget, selections):
    """({design: [RunLog, ...]}, excluded) for the full runs, `excluded` a
    list of (run_dir relative to root, reason)."""
    by_design, excluded = {}, []
    for run_dir in find_runs(root):
        manifest = game_run.read_manifest(run_dir)
        design = str(manifest.get("reward_design")).upper()
        reason = _exclusion(manifest, protocol, budget, selections.get(design))
        rounds = None
        if reason is None:
            rounds, reason = _rounds_or_reason(run_dir, budget,
                                               manifest.get("seed"))
        if reason is not None:
            excluded.append((os.path.relpath(run_dir, root), reason))
            continue
        by_design.setdefault(design, []).append(rounds)
    by_design = dict(sorted(by_design.items(),
                            key=lambda item: _design_key(item[0])))
    return by_design, excluded


OUTCOME_COLUMNS = ["design", "metric", "runs", "iqm", "ci_low", "ci_high",
                   f"poi_vs_{BASELINE}"]


def final_round(run):
    """The final policy's round: the last one, at the budget."""
    return run.rounds.iloc[-1]


def best_round(run):
    """The run's best round, the last row it flagged new_best (ranked by
    checkpoints passed, game_eval.is_better), or None. Read from every row
    written: a round rerun after an interrupt that only ties the best it
    set before logs new_best 0, yet best.pt holds that round's policy."""
    best = run.log[run.log["new_best"] == 1]
    return None if best.empty else best.iloc[-1]


def outcome_table(by_design, pick):
    """One row per design and metric over the round `pick(run)` of each
    run: seeds with a value, IQM, bootstrap CI and probability of
    improvement over the baseline's seeds."""
    picked = {design: [r for r in map(pick, runs) if r is not None]
              for design, runs in by_design.items()}
    rows = []
    for design, rounds in picked.items():
        for metric, higher in OUTCOME_METRICS:
            values = [r[metric] for r in rounds]
            low, high = report_stats.bootstrap_ci(values)
            baseline = picked.get(BASELINE)
            poi = (float("nan") if design == BASELINE or baseline is None
                   else report_stats.probability_of_improvement(
                       values, [r[metric] for r in baseline], higher))
            rows.append({
                "design": design, "metric": metric,
                "runs": int(np.count_nonzero(~np.isnan(np.asarray(values, float)))),
                "iqm": report_stats.iqm(values), "ci_low": low,
                "ci_high": high, f"poi_vs_{BASELINE}": poi})
    return pd.DataFrame(rows, columns=OUTCOME_COLUMNS)


LEARNING_COLUMNS = [
    "design", "runs", "reached_two_laps", "steps_to_two_laps_iqm",
    "steps_to_two_laps_ci_low", "steps_to_two_laps_ci_high",
    "completion_auc_iqm", "completion_auc_ci_low", "completion_auc_ci_high",
    "completion_auc_sd", "final_completion_sd"]
SWEEP_COLUMNS = ["design", "config", "selected", "rank", "completion",
                 "crash_rate", "lap_time", "constants"]

# Learning performance counts a design as having learned the track once a
# round completes this many laps from every evaluation start.
LEARNED_LAPS = 2


def steps_to_learned(run):
    """Learning step of the first round in which every evaluation episode
    completed LEARNED_LAPS laps. A run in which none did counts as its
    budget (censored), so a design is not flattered by leaving its
    slowest seeds out."""
    rounds = run.rounds
    learned = rounds[rounds["min_laps"] >= LEARNED_LAPS]
    return float(run.budget) if learned.empty else float(learned["step"].iloc[0])


def reached_learned(run):
    """Whether any round of the run completed LEARNED_LAPS laps from every
    evaluation start."""
    return bool((run.rounds["min_laps"] >= LEARNED_LAPS).any())


def completion_auc(rounds):
    """Area under the round-by-round mean completion over learning steps
    (trapezoids between rounds), divided by the steps the rounds span: the
    average completion from the first evaluation round to the last, 0 to 1
    (comparable across runs since every run of a protocol has the same
    round schedule). A single round gives its completion."""
    steps = rounds["step"].to_numpy(dtype=float)
    completion = rounds["mean_completion"].to_numpy(dtype=float)
    if steps.size == 1:
        return float(completion[0])
    area = np.sum((completion[1:] + completion[:-1]) / 2 * np.diff(steps))
    return float(area / (steps[-1] - steps[0]))


def _sd(values):
    """Sample standard deviation over seeds, NaN for fewer than two."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def learning_table(by_design):
    """One row per design: steps to the first round with LEARNED_LAPS laps
    from every start (IQM over seeds, one that never got there counting as
    its budget, and how many got there),
    area under the completion curve, and the seed spread of that area and
    of the final completion."""
    rows = []
    for design, runs in by_design.items():
        steps = [steps_to_learned(run) for run in runs]
        auc = [completion_auc(run.rounds) for run in runs]
        final = [final_round(run)["mean_completion"] for run in runs]
        row = {"design": design, "runs": len(runs),
               "reached_two_laps": sum(map(reached_learned, runs))}
        for name, values in (("steps_to_two_laps", steps),
                             ("completion_auc", auc)):
            low, high = report_stats.bootstrap_ci(values)
            row.update({f"{name}_iqm": report_stats.iqm(values),
                        f"{name}_ci_low": low, f"{name}_ci_high": high})
        row.update(completion_auc_sd=_sd(auc), final_completion_sd=_sd(final))
        rows.append(row)
    return pd.DataFrame(rows, columns=LEARNING_COLUMNS)


def sweep_table(selections):
    """Every config of each design's tuning sweep, in its selection
    record's order, with the rule's scores and rank and the selected one
    marked."""
    rows = []
    for design in sorted(selections, key=_design_key):
        record = selections[design]
        for entry in record["configs"]:
            lap_time = entry.get("lap_time")
            rows.append({
                "design": design, "config": entry["config"],
                "selected": entry["config"] == record["selected"]["config"],
                "rank": entry.get("rank"),
                "completion": entry["completion"],
                "crash_rate": entry["crash_rate"],
                "lap_time": float("nan") if lap_time is None else lap_time,
                "constants": json.dumps(entry["constants"], sort_keys=True)})
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


# ---------------------------------------------------------------- markdown

def _decimals(value):
    """Decimals that suit a number's size: none from 100, one from 10,
    three below."""
    return 0 if abs(value) >= 100 else 1 if abs(value) >= 10 else 3


def _fmt(value, decimals=None):
    """A value for a markdown cell; a number with `decimals` decimals (by
    its size if None) and thousands separators, "–" when it is missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "✓" if value else ""
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        if decimals is None:
            decimals = _decimals(value)
        return f"{value:,.{decimals}f}"
    return str(value).replace("|", "\\|")


def _interval(iqm, low, high):
    """"IQM [low, high]", all three to the precision of the largest."""
    if math.isnan(iqm):
        return _fmt(iqm)
    decimals = _decimals(max(abs(iqm), abs(low), abs(high)))
    return (f"{_fmt(iqm, decimals)} "
            f"[{_fmt(low, decimals)}, {_fmt(high, decimals)}]")


def markdown_table(headers, rows):
    """A GitHub markdown table, or a note that it is empty."""
    if not rows:
        return "_None._"
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(cell) for cell in row) + " |"
              for row in rows]
    return "\n".join(lines)


_ARROW = {True: "↑", False: "↓"}


def outcome_markdown(table, by_design):
    """IQM [95 % CI] per metric (rows) and design (columns), then the
    probability of improvement over the baseline."""
    designs = list(dict.fromkeys(table["design"]))
    cells = {(r["design"], r["metric"]): r for r in table.to_dict("records")}
    rows = []
    for metric, higher in OUTCOME_METRICS:
        row = [f"{metric} {_ARROW[higher]}"]
        for design in designs:
            cell = cells[design, metric]
            text = _interval(cell["iqm"], cell["ci_low"], cell["ci_high"])
            if cell["runs"] < len(by_design[design]):
                text += f" (n={cell['runs']})"
            row.append(text)
        rows.append(row)
    parts = ["IQM over seeds [95 % bootstrap CI]; ↑ higher is better, ↓ lower. "
             "(n=…) marks a cell with fewer seeds than the design has runs, "
             "e.g. lap time when a seed completed no lap.",
             markdown_table(["metric", *designs], rows)]
    others = [d for d in designs if d != BASELINE]
    if BASELINE not in designs:
        parts.append(f"No probability of improvement: there are no "
                     f"{BASELINE} runs.")
    elif others:
        poi = f"poi_vs_{BASELINE}"
        parts += [f"Probability of improvement over {BASELINE}: the chance a "
                  f"random seed of the design beats a random seed of "
                  f"{BASELINE} on the metric, ties counting half.",
                  markdown_table(
                      ["metric", *others],
                      [[f"{metric} {_ARROW[higher]}",
                        *(cells[d, metric][poi] for d in others)]
                       for metric, higher in OUTCOME_METRICS])]
    return "\n\n".join(parts)


def learning_markdown(table):
    rows = [[r["design"], r["runs"],
             f"{r['reached_two_laps']}/{r['runs']}",
             _interval(r["steps_to_two_laps_iqm"],
                       r["steps_to_two_laps_ci_low"],
                       r["steps_to_two_laps_ci_high"]),
             _interval(r["completion_auc_iqm"], r["completion_auc_ci_low"],
                       r["completion_auc_ci_high"]),
             r["completion_auc_sd"], r["final_completion_sd"]]
            for r in table.to_dict("records")]
    return "\n\n".join([
        f"Steps to two laps: learning steps until the first round in which "
        f"every evaluation episode completed {LEARNED_LAPS} laps, IQM [95 % "
        f"CI] over seeds; a seed that never got there counts as the "
        f"training budget. Completion AUC: mean completion "
        f"of the rounds integrated over learning steps, from the first round "
        f"to the last, and divided by the steps they span (0–1), IQM [95 % "
        f"CI]. Seed spread: sample standard "
        f"deviation over seeds.",
        markdown_table(["design", "runs", "reached 2 laps",
                        "steps to 2 laps", "completion AUC", "AUC seed sd",
                        "final completion seed sd"], rows)])


def sweep_markdown(table):
    rows = [[r["design"], r["config"], r["selected"], r["rank"],
             r["completion"], r["crash_rate"], r["lap_time"]]
            for r in table.to_dict("records")]
    return "\n\n".join([
        "Every config of each design's tuning sweep, scored on the final "
        "round averaged over the sweep seeds (the runner's selection rule: "
        "completion ↑, then crash rate ↓, then lap time ↓).",
        markdown_table(["design", "config", "selected", "rank", "completion",
                        "crash rate", "lap time"], rows)])


def excluded_markdown(table):
    return markdown_table(["path", "reason"], table.values.tolist())


def write_report(root, out_dir, protocol=game_eval.PROTOCOL_VERSION,
                 budget=runner.FULL_BUDGET):
    """Write the report for the runs under `root` into `out_dir`: each
    table as `<name>.csv` and `<name>.md`, and `report.md` with them all.
    Only full runs of evaluation protocol `protocol` and training budget
    `budget` are reported."""
    os.makedirs(out_dir, exist_ok=True)
    selections, excluded = load_selections(root, protocol)
    by_design, excluded_runs = load_runs(root, protocol, budget, selections)
    excluded = pd.DataFrame(excluded + excluded_runs,
                            columns=["path", "reason"])
    final = outcome_table(by_design, final_round)
    best = outcome_table(by_design, best_round)
    learning = learning_table(by_design)
    sweep = sweep_table(selections)
    sections = [
        ("final_outcomes", "Driving outcomes of the final policy", final,
         outcome_markdown(final, by_design)),
        ("best_round_outcomes", "Best-round driving outcomes (secondary)",
         best, "Each run's best evaluation round, ranked by checkpoints "
               "passed, so optimistic (ADR 0002).\n\n"
               + outcome_markdown(best, by_design)),
        ("learning_performance", "Learning performance", learning,
         learning_markdown(learning)),
        ("sweep", "Tuning sweep", sweep, sweep_markdown(sweep)),
        ("excluded_runs", "Excluded", excluded, excluded_markdown(excluded)),
    ]
    for name, title, table, markdown in sections:
        table.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
        _write_text(os.path.join(out_dir, name + ".md"),
                    f"# {title}\n\n{markdown}\n")
    runs = ", ".join(f"{design}: {len(r)}" for design, r in by_design.items())
    header = "\n".join([
        "# Reward-design comparison report",
        "",
        f"- Generated: {datetime.date.today().isoformat()}",
        f"- Runs: `{os.path.abspath(root)}`",
        f"- Evaluation protocol: v{protocol}",
        f"- Training budget: {budget:,} learning steps",
        f"- Full runs per design: {runs or 'none'}",
        f"- Bootstrap: {report_stats.BOOTSTRAP_REPS:,} resamples over seeds, "
        f"seed {report_stats.BOOTSTRAP_SEED}",
        "",
        "Episode reward is not compared across designs: each design has its "
        "own reward scale, so only driving outcomes are (ADR 0002).",
    ])
    body = "\n\n".join(f"## {title}\n\n{markdown}"
                         for _, title, _, markdown in sections)
    plots = report_plots.write_plots(by_design, final, out_dir)
    body += "\n\n## Plots\n\n" + "\n\n".join(
        f"### {title}\n\n{caption}\n\n![{title}]({name}.png)"
        for name, title, caption in plots)
    _write_text(os.path.join(out_dir, "report.md"), f"{header}\n\n{body}\n")


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m scripts.report",
        description="Driving-outcome and learning-performance tables for "
                    "the reward-design comparison.")
    parser.add_argument("--root", default="runs",
                        help="the runner's root directory (default: runs)")
    parser.add_argument("--out", help="report folder (default: "
                        "<root>/reports/<today>)")
    parser.add_argument("--protocol", type=int,
                        default=game_eval.PROTOCOL_VERSION,
                        help="evaluation protocol version to report (default: "
                             f"{game_eval.PROTOCOL_VERSION}); runs of any "
                             "other are excluded")
    parser.add_argument("--budget", type=int, default=runner.FULL_BUDGET,
                        help="training budget of the runs to report (default: "
                             f"{runner.FULL_BUDGET}, the runner's full runs); "
                             "runs of any other are excluded")
    args = parser.parse_args(argv)
    out = args.out or os.path.join(args.root, "reports",
                                   datetime.date.today().isoformat())
    write_report(args.root, out, protocol=args.protocol, budget=args.budget)
    print(f"Report written to {os.path.join(out, 'report.md')}")


if __name__ == "__main__":
    main()
