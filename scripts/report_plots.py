"""Plots for the comparison report (issue #37, spec #26, ADR 0002).

Each plot is a PNG in the report folder, linked from report.md, and its
data also goes out as `<name>.csv` so it can be redrawn or checked without
reading pixels. Drawn with matplotlib's Figure API on the Agg canvas, so no
display is needed and no global pyplot state is touched.

One colour per design (D1 … D6 keep theirs whichever designs are present),
so the plots read the same with one design or six.
"""
import os

import matplotlib

matplotlib.use("Agg")  # headless, before anything can pick a GUI backend

from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import report_stats  # noqa: E402

DPI = 120
_PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
            "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")


def design_colour(design, order):
    """D<n> keeps the n-th colour; any other design takes the next free
    one by its place in `order`."""
    number = design[1:]
    if design[:1] == "D" and number.isdigit() and 1 <= int(number) <= 6:
        return _PALETTE[int(number) - 1]
    return _PALETTE[(6 + order.index(design)) % len(_PALETTE)]


def _no_data(ax, text="No runs"):
    ax.text(0.5, 0.5, text, ha="center", va="center",
            transform=ax.transAxes, color="#7f7f7f")
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=DPI,
                bbox_inches="tight")


# ----------------------------------------------------------- learning curves

CURVE_METRICS = (("mean_completion", "completion", (0, 1)),
                 ("crash_rate", "crash rate", (0, 1)))
CURVE_COLUMNS = ["design", "metric", "step", "runs", "iqm", "ci_low",
                 "ci_high"]


def learning_curves(by_design):
    """Per design, metric and evaluation-round step: IQM over the seeds
    with a round at that step and its 95 % bootstrap CI."""
    rows = []
    for design, runs in by_design.items():
        rounds = pd.concat([run.rounds for run in runs])
        for metric, _, _ in CURVE_METRICS:
            for step, values in rounds.groupby("step")[metric]:
                low, high = report_stats.bootstrap_ci(values.to_numpy())
                rows.append({"design": design, "metric": metric,
                             "step": int(step), "runs": int(values.count()),
                             "iqm": report_stats.iqm(values.to_numpy()),
                             "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


def plot_learning_curves(data, out_dir, name="learning_curves"):
    designs = list(dict.fromkeys(data["design"]))
    fig = Figure(figsize=(11, 4.2))
    axes = fig.subplots(1, len(CURVE_METRICS), sharex=True)
    for ax, (metric, label, limits) in zip(axes, CURVE_METRICS):
        ax.set_title(f"{label} (IQM, 95 % CI)")
        ax.set_xlabel("learning steps")
        ax.set_ylabel(label)
        if not designs:
            _no_data(ax)
            continue
        for design in designs:
            curve = data[(data["design"] == design)
                         & (data["metric"] == metric)]
            colour = design_colour(design, designs)
            ax.plot(curve["step"], curve["iqm"], color=colour, label=design,
                    marker="o", markersize=3)
            ax.fill_between(curve["step"], curve["ci_low"], curve["ci_high"],
                            color=colour, alpha=0.18, linewidth=0)
        ax.set_ylim(limits[0] - 0.03, limits[1] + 0.03)
        ax.grid(alpha=0.3)
    if designs:
        axes[0].legend(loc="best", fontsize="small")
    _save(fig, out_dir, name)


# ------------------------------------------------------------------ pareto

PARETO_COLUMNS = ["design", "kind", "seed", "lap_time", "crash_rate",
                  "lap_time_ci_low", "lap_time_ci_high", "crash_rate_ci_low",
                  "crash_rate_ci_high"]


def pareto_points(by_design):
    """Per design, one "seed" row per run with the final policy's mean lap
    time and crash rate (its last round, the one at the budget; never the
    best round), then an "iqm" row with their IQM and 95 % CI over seeds.
    A seed whose final policy completed no lap has no lap time but still
    counts for crash rate, so the marker isn't read off the luckier seeds."""
    rows = []
    for design, runs in by_design.items():
        finals = [run.rounds.iloc[-1] for run in runs]
        seeds = [{"design": design, "kind": "seed", "seed": run.seed,
                  "lap_time": float(final["mean_lap_time"]),
                  "crash_rate": float(final["crash_rate"])}
                 for run, final in zip(runs, finals)]
        summary = {"design": design, "kind": "iqm"}
        for column in ("lap_time", "crash_rate"):
            values = [seed[column] for seed in seeds]
            low, high = report_stats.bootstrap_ci(values)
            summary.update({column: report_stats.iqm(values),
                            f"{column}_ci_low": low,
                            f"{column}_ci_high": high})
        rows += seeds + [summary]
    points = pd.DataFrame(rows, columns=PARETO_COLUMNS)
    # An iqm row has no seed; keep the seeds integers.
    return points.astype({"seed": "Int64"})


def plot_pareto(points, out_dir, name="pareto"):
    """Per-seed points (small, faint) and each design's IQM (large, 95 % CI
    whiskers). Lower left is better on both axes. Seeds and designs with no
    lap time sit in a "no lap" column right of the rest."""
    designs = list(dict.fromkeys(points["design"]))
    fig = Figure(figsize=(7.5, 5.2))
    ax = fig.subplots()
    ax.set_title("Final policy: lap time × crash rate")
    ax.set_xlabel("mean lap time (steps) ← better")
    ax.set_ylabel("crash rate ← better")
    if not designs:
        _no_data(ax)
        _save(fig, out_dir, name)
        return
    timed = points["lap_time"].dropna()
    no_lap = timed.max() * 1.1 if not timed.empty else 1.0
    for design in designs:
        colour = design_colour(design, designs)
        rows = points[points["design"] == design]
        seeds = rows[rows["kind"] == "seed"]
        iqm = rows[rows["kind"] == "iqm"].iloc[0]
        ax.scatter(seeds["lap_time"].fillna(no_lap), seeds["crash_rate"],
                   color=colour, alpha=0.45, s=22, linewidths=0)
        x = iqm["lap_time"]
        xerr = None
        if np.isnan(x):
            x = no_lap
        else:
            xerr = [[x - iqm["lap_time_ci_low"]],
                    [iqm["lap_time_ci_high"] - x]]
        y = iqm["crash_rate"]
        ax.errorbar(x, y, xerr=xerr,
                    yerr=[[y - iqm["crash_rate_ci_low"]],
                          [iqm["crash_rate_ci_high"] - y]],
                    color=colour, marker="D", markersize=9,
                    markeredgecolor="white", capsize=3,
                    label=f"{design} (n={len(seeds)})")
    if points["lap_time"].isna().any():
        ax.axvline(no_lap * 0.97 if not timed.empty else no_lap,
                   color="#7f7f7f", linestyle="--", linewidth=0.8)
        ax.annotate("no lap", (no_lap, 1.0), xytext=(0, 6),
                    textcoords="offset points", ha="center",
                    color="#7f7f7f", fontsize="small")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    _save(fig, out_dir, name)


# ----------------------------------------------------------------- comfort

COMFORT_METRICS = (("action_change_rate", "action changes"),
                   ("steering_reversal_rate", "steering reversals"),
                   ("throttle_reversal_rate", "throttle reversals"))
COMFORT_COLUMNS = ["design", "metric", "runs", "iqm", "ci_low", "ci_high"]


def comfort(final):
    """The comfort rows of the final-policy outcome table."""
    names = [metric for metric, _ in COMFORT_METRICS]
    return final[final["metric"].isin(names)][COMFORT_COLUMNS] \
        .reset_index(drop=True)


def plot_comfort(data, out_dir, name="comfort"):
    """Grouped bars: one group per comfort rate, one bar per design (IQM
    over seeds, 95 % CI whiskers). Lower is smoother."""
    designs = list(dict.fromkeys(data["design"]))
    fig = Figure(figsize=(max(7, 2.2 + 1.4 * len(designs)), 4.4))
    ax = fig.subplots()
    ax.set_title("Final policy comfort (IQM, 95 % CI)")
    ax.set_ylabel("per 100 steps ← smoother")
    if not designs:
        _no_data(ax)
        _save(fig, out_dir, name)
        return
    width = 0.8 / len(designs)
    groups = np.arange(len(COMFORT_METRICS))
    for i, design in enumerate(designs):
        rows = data[data["design"] == design].set_index("metric")
        rows = rows.reindex([metric for metric, _ in COMFORT_METRICS])
        iqm = rows["iqm"].to_numpy(float)
        errors = np.nan_to_num([iqm - rows["ci_low"].to_numpy(float),
                                rows["ci_high"].to_numpy(float) - iqm])
        ax.bar(groups + (i - (len(designs) - 1) / 2) * width, iqm, width,
               yerr=errors, capsize=3, label=design,
               color=design_colour(design, designs))
    ax.set_xticks(groups, [label for _, label in COMFORT_METRICS])
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize="small", ncol=min(len(designs), 6))
    _save(fig, out_dir, name)


# ----------------------------------------------------------- distributions

QUANTILES = (("p5", 5), ("p25", 25), ("median", 50), ("p75", 75),
             ("p95", 95))
DISTRIBUTION_STATS = [name for name, _ in QUANTILES] + ["mean"]


def _distribution(values):
    """{p5, p25, median, p75, p95, mean} of the values (NaN left out),
    each NaN if there are none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return {name: float("nan") for name in DISTRIBUTION_STATS}
    stats = dict(zip([name for name, _ in QUANTILES],
                     np.percentile(values, [q for _, q in QUANTILES])))
    stats["mean"] = float(values.mean())
    return {name: float(value) for name, value in stats.items()}


def _box(row, label):
    """A matplotlib bxp() box from a distribution row: box p25–p75,
    whiskers p5–p95, line at the median, marker at the mean."""
    return {"label": label, "med": row["median"], "q1": row["p25"],
            "q3": row["p75"], "whislo": row["p5"], "whishi": row["p95"],
            "mean": row["mean"], "fliers": []}


def _draw_boxes(ax, boxes, colours, positions=None):
    parts = ax.bxp(boxes, positions=positions, showmeans=True,
                   showfliers=False,
                   patch_artist=True, widths=0.6,
                   meanprops={"marker": "o", "markerfacecolor": "white",
                              "markeredgecolor": "black", "markersize": 4},
                   medianprops={"color": "black"})
    for patch, colour in zip(parts["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.6)


TD_COLUMNS = ["design", "head", "runs", "learning_steps",
              *DISTRIBUTION_STATS]
# training_metrics.csv columns of a design with reward channels (D6),
# whose avg_td_error is the sum of its heads'.
TD_HEADS = (("safety", "td_error_safe"), ("progress", "td_error_prog"))


def _td_head_logs(path):
    """{head: per-learning-step mean |TD error|} from one training log:
    {"": avg_td_error}, or one entry per head when it logs heads (D6);
    {} when the log is missing."""
    if not os.path.exists(path):
        return {}
    columns = pd.read_csv(path, nrows=0).columns
    if all(column in columns for _, column in TD_HEADS):
        heads = TD_HEADS
    else:
        heads = (("", "avg_td_error"),)
    log = pd.read_csv(path, usecols=[column for _, column in heads])
    return {head: log[column].to_numpy(float) for head, column in heads}


def td_errors(by_design):
    """Per design (and head, for a design that learns one per reward
    channel), the distribution of every learning step's mean |TD error|
    in training_metrics.csv, pooled over the seeds with a training log."""
    rows = []
    for design, runs in by_design.items():
        pooled = {}
        for run in runs:
            path = os.path.join(run.run_dir, "logs", "training_metrics.csv")
            for head, values in _td_head_logs(path).items():
                pooled.setdefault(head, []).append(values)
        for head, logs in (pooled or {"": []}).items():
            values = np.concatenate(logs) if logs else np.array([])
            rows.append({"design": design, "head": head, "runs": len(logs),
                         "learning_steps": int(values.size),
                         **_distribution(values)})
    return pd.DataFrame(rows, columns=TD_COLUMNS)


def plot_td_errors(data, out_dir, name="td_errors"):
    data = data[data["learning_steps"] > 0]
    designs = list(dict.fromkeys(data["design"]))
    fig = Figure(figsize=(max(6, 1.5 + 1.1 * len(data)), 4.4))
    ax = fig.subplots()
    ax.set_title("TD error per learning step (mean |δ| of the batch)")
    ax.set_ylabel("|TD error| (log scale)")
    if not designs:
        _no_data(ax, "No training logs")
        _save(fig, out_dir, name)
        return
    rows = data.to_dict("records")
    _draw_boxes(ax, [_box(row, f"{row['design']} {row['head']}".strip())
                     for row in rows],
                [design_colour(row["design"], designs) for row in rows])
    if (data["p5"] > 0).all():
        ax.set_yscale("log")
    else:
        ax.set_ylabel("|TD error|")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir, name)


COMPONENT_PREFIX = "reward_"
COMPONENT_COLUMNS = ["design", "component", "aggregation", "runs", "episodes",
                     *DISTRIBUTION_STATS]
EPISODE_SUM, STEP_MEAN = "episode sum", "per-step mean"


def _factors(design):
    """The design's FACTORS (components logged as a per-step mean), or ()
    for a design not registered in game.reward."""
    from game import reward
    try:
        return reward.resolve(design, None)[0].FACTORS
    except ValueError:
        return ()


def reward_components(by_design):
    """Per design and reward component (episode_rewards.csv's reward_<name>
    columns, in log order), the distribution of its per-episode value over
    every training episode of the design's seeds: the episode's sum, or for
    a FACTORS component its per-step mean, as logged."""
    rows = []
    for design, runs in by_design.items():
        logs = []
        for run in runs:
            path = os.path.join(run.run_dir, "logs", "episode_rewards.csv")
            if os.path.exists(path):
                log = pd.read_csv(path)
                logs.append(log[[c for c in log.columns
                                 if c.startswith(COMPONENT_PREFIX)]])
        if not logs:
            continue
        episodes = pd.concat(logs, ignore_index=True)
        factors = _factors(design)
        for column in episodes.columns:
            component = column[len(COMPONENT_PREFIX):]
            values = episodes[column].to_numpy(float)
            rows.append({
                "design": design, "component": component,
                "aggregation": STEP_MEAN if component in factors else EPISODE_SUM,
                "runs": sum(column in log.columns for log in logs),
                "episodes": int(np.count_nonzero(~np.isnan(values))),
                **_distribution(values)})
    return pd.DataFrame(rows, columns=COMPONENT_COLUMNS)


def plot_reward_components(data, out_dir, name="reward_components"):
    """One panel per design, each on its own scale: a box per component's
    episode sums, and the per-step-mean factors (D5's gates, 0–1) on a
    right-hand axis of their own."""
    designs = list(dict.fromkeys(data["design"]))
    columns = min(3, max(len(designs), 1))
    grid_rows = -(-max(len(designs), 1) // columns)
    fig = Figure(figsize=(4.6 * columns, 3.9 * grid_rows))
    axes = np.atleast_1d(fig.subplots(grid_rows, columns)).ravel()
    fig.suptitle("Reward components per training episode")
    if not designs:
        _no_data(axes[0], "No training episode logs")
    for ax, design in zip(axes, designs):
        rows = data[data["design"] == design].to_dict("records")
        sums = [r for r in rows if r["aggregation"] == EPISODE_SUM]
        means = [r for r in rows if r["aggregation"] == STEP_MEAN]
        colour = design_colour(design, designs)
        ax.set_title(design)
        if sums:
            ax.set_ylabel("episode sum")
            _draw_boxes(ax, [_box(r, r["component"]) for r in sums],
                        [colour] * len(sums))
            ax.axhline(0, color="#7f7f7f", linewidth=0.8)
        if means:
            right = ax.twinx()
            _draw_boxes(right, [_box(r, r["component"]) for r in means],
                        ["#bbbbbb"] * len(means),
                        positions=range(len(sums) + 1, len(rows) + 1))
            right.set_ylabel("per-step mean (factor)")
            right.set_ylim(-0.03, 1.03)
        ax.set_xlim(0.4, len(rows) + 0.6)
        ax.set_xticks(range(1, len(rows) + 1),
                      [r["component"] for r in sums + means],
                      rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[len(designs):] if designs else axes[1:]:
        ax.set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, name)


# ----------------------------------------------------------------- report

def write_plots(by_design, final, out_dir):
    """Draw every plot into `out_dir` and write each one's data as CSV.
    Returns [(name, title, caption)] for report.md, in report order."""
    curves = learning_curves(by_design)
    curves.to_csv(os.path.join(out_dir, "learning_curves.csv"), index=False)
    plot_learning_curves(curves, out_dir)
    points = pareto_points(by_design)
    points.to_csv(os.path.join(out_dir, "pareto.csv"), index=False)
    plot_pareto(points, out_dir)
    rates = comfort(final)
    rates.to_csv(os.path.join(out_dir, "comfort.csv"), index=False)
    plot_comfort(rates, out_dir)
    td = td_errors(by_design)
    td.to_csv(os.path.join(out_dir, "td_errors.csv"), index=False)
    plot_td_errors(td, out_dir)
    components = reward_components(by_design)
    components.to_csv(os.path.join(out_dir, "reward_components.csv"),
                      index=False)
    plot_reward_components(components, out_dir)
    return [
        ("learning_curves", "Learning curves",
         "Mean completion and crash rate of each evaluation round over "
         "learning steps: IQM over seeds, the band its 95 % bootstrap CI. "
         "Data: `learning_curves.csv`."),
        ("pareto", "Lap time × crash rate (final policy)",
         "Each run's final policy (its last evaluation round, at the "
         "budget): small points are seeds, the diamond is the design's IQM "
         "over seeds with 95 % bootstrap CI whiskers; lower left is "
         "better. A seed whose final policy completed no lap has no lap "
         "time: it is drawn in the \"no lap\" column on the right, counts "
         "for the design's crash rate, and is left out of its lap time (a "
         "design with no lap at all has its marker in that column). Data: "
         "`pareto.csv` (kind `seed` and `iqm` rows)."),
        ("comfort", "Comfort (final policy)",
         "Action-change, steering-reversal and throttle-reversal rates of "
         "each run's final policy, per 100 steps: IQM over seeds with 95 % "
         "bootstrap CI whiskers; lower is smoother. Data: `comfort.csv` "
         "(the same values as the final-outcome table)."),
        ("td_errors", "TD-error distribution",
         "The mean |TD error| of each learning step's batch, pooled over a "
         "design's seeds; D6, which learns a safety and a progress head, "
         "has a box per head. "
         "Box p25–p75, whiskers p5–p95, line the median, dot the mean. All "
         "designs share one learner and Huber loss, so a design whose "
         "rewards are larger sees larger TD errors and more clipped "
         "gradients: a known confound of the comparison (ADR 0002), not a "
         "driving outcome. Data: `td_errors.csv`."),
        ("reward_components", "Reward-component distributions",
         "Each reward component of a design over its training episodes, "
         "pooled over seeds: the episode's sum, or for a multiplicative "
         "factor (D5's gates) its per-step mean on the right-hand axis. "
         "Box p25–p75, whiskers p5–p95. Each design is on its own scale; "
         "the panels show how large each design's rewards are for the "
         "shared Huber loss (the confound above), not which design is "
         "better. Data: `reward_components.csv`."),
    ]
