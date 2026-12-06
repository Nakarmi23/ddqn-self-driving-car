"""A stand-in for `main.py` in the runner tests: no training, it only
writes what a finished comparison run leaves behind (manifest and final
evaluation round), so the runner's scheduling can be tested quickly.

Env, besides the run's own (RunSpec.env):
- FAKE_LAUNCH_LOG: file to append one JSON line per launch to, recording
  the run and which selection records existed at launch.
- FAKE_SCORES: JSON file mapping "<design>/<config>/seed<N>" to the final
  round's [mean_completion, crash_rate, mean_lap_time or null]; other runs
  get [0.5, 0.5, null].
- FAKE_FAIL: a design, or a "<design>/<config>/seed<N>" run, that exits
  without finishing.
- FAKE_NO_ROUNDS: a design whose runs finish with no evaluation round.
"""
import csv
import glob
import json
import os
import sys


def main():
    run_dir = os.environ["RUN_DIR"]
    design = os.environ["REWARD_DESIGN"]
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(run_dir))))
    key = "/".join(run_dir.split(os.sep)[-3:])
    selections = sorted(os.path.basename(os.path.dirname(path)) for path in
                        glob.glob(os.path.join(root, "sweep", "*",
                                               "selection.json")))
    with open(os.environ["FAKE_LAUNCH_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "run": key, "design": design,
            "constants": json.loads(os.environ["REWARD_CONSTANTS"]),
            "budget": int(os.environ["TRAIN_STEPS"]),
            "seed": int(os.environ["SEED"]),
            "selections": selections}) + "\n")

    manifest_path = os.path.join(run_dir, "manifest.json")
    manifest = {"status": "running", "budget": int(os.environ["TRAIN_STEPS"])}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    if os.environ.get("FAKE_FAIL") in (design, key):
        return 1

    scores = {}
    if os.environ.get("FAKE_SCORES"):
        with open(os.environ["FAKE_SCORES"], encoding="utf-8") as f:
            scores = json.load(f)
    completion, crash_rate, lap_time = scores.get(key, [0.5, 0.5, None])
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    with open(os.path.join(run_dir, "logs", "eval_metrics.csv"), "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "mean_completion", "crash_rate",
                         "mean_lap_time"])
        rounds = os.environ.get("FAKE_NO_ROUNDS") != design
        # An earlier round that would win, so only the final one may count.
        if rounds:
            writer.writerow([1, 1.0, 0.0, 1.0])
            writer.writerow([manifest["budget"], completion, crash_rate,
                             "" if lap_time is None else lap_time])
    manifest["status"] = "finished"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
