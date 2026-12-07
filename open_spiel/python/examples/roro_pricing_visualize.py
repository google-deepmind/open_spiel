# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run RoRo best-response compare and render payoff heatmaps."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _candidate_python_paths(repo_root):
  candidates = [repo_root / "build_vscode", repo_root / "build"]
  paths = [repo_root]
  for build_dir in candidates:
    if build_dir.exists():
      paths.append(build_dir)
      py_dir = build_dir / "python"
      if py_dir.exists():
        paths.append(py_dir)
  return paths


def _build_compare_env(repo_root):
  env = os.environ.copy()
  py_paths = [str(p) for p in _candidate_python_paths(repo_root)]
  existing = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = os.pathsep.join(py_paths + ([existing] if existing else []))

  if os.name == "nt":
    strawberry = Path(r"C:\Strawberry\c\bin")
    if strawberry.exists():
      env["PATH"] = str(strawberry) + os.pathsep + env.get("PATH", "")
  return env


def _run_compare(compare_script, output_json, params_json, external_json):
  cmd = [sys.executable, str(compare_script)]
  if params_json:
    cmd.extend(["--params_json", str(params_json)])
  if external_json:
    cmd.extend(["--external_result_json", str(external_json)])

  repo_root = compare_script.resolve().parents[3]
  result = subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      check=True,
      env=_build_compare_env(repo_root))

  # compare script can print extra JSON blocks when external comparison is used.
  # Parse the first full JSON object from stdout and write it cleanly.
  stdout = result.stdout.strip()
  start = stdout.find("{")
  if start < 0:
    raise ValueError("Could not find JSON in compare script output.")

  depth = 0
  end = -1
  for i in range(start, len(stdout)):
    ch = stdout[i]
    if ch == "{":
      depth += 1
    elif ch == "}":
      depth -= 1
      if depth == 0:
        end = i
        break

  if end < 0:
    raise ValueError("Could not parse JSON payload from compare script output.")

  payload = stdout[start:end + 1]
  data = json.loads(payload)
  output_json.parent.mkdir(parents=True, exist_ok=True)
  output_json.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
  return data


def _load_result_json(output_json):
  return json.loads(output_json.read_text(encoding="utf-8"))


def _render_heatmap(result_json, output_png):
  try:
    import matplotlib.pyplot as plt
    import numpy as np
  except ImportError as exc:
    raise RuntimeError(
        "matplotlib and numpy are required for plotting. "
        "Install with: pip install matplotlib numpy") from exc

  p0_action_ids = sorted(int(k) for k in result_json["player0_actions"].keys())
  p1_action_ids = sorted(int(k) for k in result_json["player1_actions"].keys())

  p0 = np.array(
      [[result_json["payoffs"][f"{i},{j}"][0] for j in p1_action_ids]
       for i in p0_action_ids],
      dtype=float)
  p1 = np.array(
      [[result_json["payoffs"][f"{i},{j}"][1] for j in p1_action_ids]
       for i in p0_action_ids],
      dtype=float)

  pure_nash = {tuple(eq) for eq in result_json.get("pure_nash_equilibria", [])}

  fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
  for idx, (ax, matrix, title) in enumerate(
      [(axes[0], p0, "Player 0 Payoff"), (axes[1], p1, "Player 1 Payoff")]):
    im = ax.imshow(matrix, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Player 1 action id")
    ax.set_ylabel("Player 0 action id")
    ax.set_xticks(range(len(p1_action_ids)), labels=p1_action_ids)
    ax.set_yticks(range(len(p0_action_ids)), labels=p0_action_ids)

    for r, action0 in enumerate(p0_action_ids):
      for c, action1 in enumerate(p1_action_ids):
        txt = f"{matrix[r, c]:.1f}"
        if (action0, action1) in pure_nash:
          txt += " *"
        ax.text(c, r, txt, ha="center", va="center", fontsize=8, color="white")

    fig.colorbar(im, ax=ax, shrink=0.9)

  output_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output_png, dpi=180)
  plt.close(fig)


def main():
  repo_root_default = Path(__file__).resolve().parents[3]
  compare_script_default = Path(__file__).resolve().with_name(
      "roro_pricing_best_response_compare.py")

  parser = argparse.ArgumentParser(
      description="Run RoRo best-response compare and save visualization outputs.")
  parser.add_argument(
      "--repo_root",
      type=Path,
      default=repo_root_default,
      help="Repository root where outputs are written by default.")
  parser.add_argument(
      "--compare_script",
      type=Path,
      default=compare_script_default,
      help="Path to roro_pricing_best_response_compare.py.")
  parser.add_argument(
      "--params_json",
      type=Path,
      default=None,
      help="Optional game parameters JSON passed to compare script.")
  parser.add_argument(
      "--external_result_json",
      type=Path,
      default=None,
      help="Optional external payload passed to compare script.")
  parser.add_argument(
      "--output_json",
      type=Path,
      default=None,
      help="Output JSON path. Defaults to <repo_root>/roro_result.json.")
  parser.add_argument(
      "--output_png",
      type=Path,
      default=None,
      help="Output PNG path. Defaults to <repo_root>/roro_payoff_heatmaps.png.")
  parser.add_argument(
      "--skip_compare",
      action="store_true",
      help="Skip compare run and only render from existing --output_json.")
  args = parser.parse_args()

  output_json = args.output_json or (args.repo_root / "roro_result.json")
  output_png = args.output_png or (args.repo_root / "roro_payoff_heatmaps.png")

  if args.skip_compare:
    if not output_json.exists():
      raise FileNotFoundError(
          f"--skip_compare requested but JSON does not exist: {output_json}")
    result_json = _load_result_json(output_json)
  else:
    result_json = _run_compare(args.compare_script, output_json,
                               args.params_json, args.external_result_json)

  _render_heatmap(result_json, output_png)

  print("Saved outputs:")
  print(f"  JSON: {output_json}")
  print(f"  PNG : {output_png}")
  print("  Note: cells marked with '*' are pure Nash candidates.")


if __name__ == "__main__":
  main()
