# RoRo pricing: end-to-end runbook for best-response experiments (Windows)

This file is a practical sequence to go from local setup to best-response runs for the custom `roro_pricing` game.

## 1) Pre-checks (once per machine)

Use a local working folder in:

`C:\Users\micqu\Desktop\Code Projects\open_spiel`

Check tools:

```powershell
python --version
cmake --version
git --version
```

Expected minimum:

- Python 3.11+ (3.13 worked in this setup)
- CMake >= 3.17
- C++ toolchain available

## 2) Get the repository files (copy-first or clone)

### Option A (recommended for your setup): copy prepared folder

If you already have this prepared OpenSpiel + RoRo version in another local folder, copy it directly into:

`C:\Users\micqu\Desktop\Code Projects\open_spiel`

Example:

```powershell
robocopy "C:\SOURCE\open_spiel" "C:\Users\micqu\Desktop\Code Projects\open_spiel" /MIR
```

If the copied folder already contains these dependency folders, you can skip cloning them:

- `pybind11`
- `open_spiel\pybind11_json`
- `open_spiel\abseil-cpp`
- `open_spiel\json`
- `open_spiel\pybind11_abseil`
- `open_spiel\games\bridge\double_dummy_solver`

### Option B: clone + dependency checkout

From repo root (only needed if the folders above are missing):

```powershell
git clone --single-branch --depth 1 https://github.com/pybind/pybind11.git pybind11
git clone --single-branch --depth 1 https://github.com/pybind/pybind11_json.git open_spiel\pybind11_json
git clone --single-branch --depth 1 https://github.com/abseil/abseil-cpp.git open_spiel\abseil-cpp
git clone --single-branch --depth 1 https://github.com/nlohmann/json.git open_spiel\json
git clone --single-branch --depth 1 https://github.com/pybind/pybind11_abseil.git open_spiel\pybind11_abseil
git clone -b develop --single-branch --depth 1 https://github.com/jblespiau/dds.git open_spiel\games\bridge\double_dummy_solver
```

Install Python deps:

```powershell
python -m pip install -r requirements.txt
```

## 3) Configure/build

```powershell
cmake -S open_spiel -B build
cmake --build build --target roro_pricing_test pyspiel --parallel 4
```

## 4) Quick validation before best-response runs

Run C++ game test:

```powershell
.\build\games\roro_pricing_test.exe
```

Run Python registry test (Windows + MinGW runtime):

```powershell
C:\Users\micqu\AppData\Local\miniconda3\python.exe -c "import os, runpy, sys; os.add_dll_directory(r'C:\Strawberry\c\bin'); sys.path[:0]=[r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\build', r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\build\python', r'C:\Users\micqu\Desktop\CodeProjects\open_spiel']; sys.argv=['pyspiel_test.py']; runpy.run_path(r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\open_spiel\python\tests\pyspiel_test.py', run_name='__main__')"
```

## 5) File edits you may need before experiments

Core model logic:

- `open_spiel\games\roro_pricing\roro_pricing.cc`
  - action discretization (`BuildAxis`, `BuildActionGrid`)
  - transition/payoff logic (`EvaluateActions`)
  - SAA sampling behavior (`num_saa_draws`, `random_seed`, `shock_stddev`)
- `open_spiel\games\roro_pricing\roro_pricing.h`
  - state/game fields and exposed helpers
- `open_spiel\games\roro_pricing\roro_pricing_test.cc`
  - deterministic and stochastic reproducibility checks

Integration wiring:

- `open_spiel\games\CMakeLists.txt`
- `open_spiel\python\tests\pyspiel_test.py`
- `open_spiel\integration_tests\playthroughs\roro_pricing.txt`

Best-response comparison:

- `open_spiel\python\examples\roro_pricing_best_response_compare.py`

## 6) Parameters to fill (experiment template)

Use these names exactly (from `roro_pricing` registration):

```json
{
  "roro_price_min": 20.0,
  "roro_price_max": 60.0,
  "roro_price_step": 20.0,
  "roro_frequency_min": 1.0,
  "roro_frequency_max": 3.0,
  "roro_frequency_step": 1.0,
  "road_price_min": 20.0,
  "road_price_max": 60.0,
  "road_price_step": 20.0,
  "road_frequency_min": 1.0,
  "road_frequency_max": 3.0,
  "road_frequency_step": 1.0,
  "total_market_demand": 100.0,
  "roro_base_utility": 2.0,
  "road_base_utility": 2.0,
  "outside_option_utility": 0.0,
  "price_sensitivity": 0.05,
  "frequency_sensitivity": 0.5,
  "roro_marginal_cost": 10.0,
  "road_marginal_cost": 10.0,
  "roro_frequency_cost": 50.0,
  "road_frequency_cost": 50.0,
  "shock_stddev": 0.0,
  "num_saa_draws": 1,
  "random_seed": 7
}
```

## 7) Range of possibilities and what they mean

| Parameter group | Typical range | Effect | Notes |
|---|---:|---|---|
| Price grid min/max/step | min 5–40, max 40–200, step 1–20 | Strategy resolution vs runtime | Finer step => larger action space |
| Frequency grid min/max/step | min 0–2, max 1–10, step 0.5–2 | Service-quality leverage | Higher frequency can dominate if cost too low |
| `price_sensitivity` | 0.01–0.30 | How strongly demand punishes high price | Higher => aggressive undercutting pressure |
| `frequency_sensitivity` | 0.05–2.00 | How strongly demand rewards frequency | Higher => incentive to oversupply unless frequency cost offsets |
| Marginal/frequency costs | domain-calibrated | Profit realism/stability | Tune against empirical economics |
| `outside_option_utility` | -5 to +5 | Market leakage to outside option | Higher => lower operator shares |
| `shock_stddev` | 0.0–2.0 | Random utility noise | 0 = deterministic |
| `num_saa_draws` | 1–1000 | SAA variance reduction | Higher N => slower but stabler estimates |
| `random_seed` | any int | Reproducibility | Keep fixed for fair model-vs-model comparison |

## 8) Best-response run modes

### A) Pure-strategy matrix scan (implemented now)

Use:

```powershell
C:\Users\micqu\AppData\Local\miniconda3\python.exe -c "import os, runpy, sys; os.add_dll_directory(r'C:\Strawberry\c\bin'); sys.path[:0]=[r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\build', r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\build\python', r'C:\Users\micqu\Desktop\CodeProjects\open_spiel']; sys.argv=['roro_pricing_best_response_compare.py']; runpy.run_path(r'C:\Users\micqu\Desktop\CodeProjects\open_spiel\open_spiel\python\examples\roro_pricing_best_response_compare.py', run_name='__main__')"
```

Outputs:

- payoff table
- per-player pure best responses
- pure Nash candidates

### B) Against external best-response output (implemented now)

Same script, add:

`--external_result_json <path-to-your-model-output.json>`

This prints both payloads side-by-side for mapping/comparison.

### C) Policy-based BR against fixed opponent policy (possible extension)

If you need OpenSpiel `BestResponsePolicy` directly:

1. Build/load a policy object for opponent behavior.
2. Compute BR value/action map using `open_spiel.python.algorithms.best_response`.

Use this when your benchmark is a stochastic or mixed policy, not just pure-action tables.

## 9) Deterministic vs stochastic (SAA) experiment plan

1. Start deterministic (`shock_stddev=0`, `num_saa_draws=1`) to debug economic logic.
2. Turn on stochasticity (`shock_stddev>0`) with small `N` first (e.g., 10).
3. Increase `N` (e.g., 100, 500, 1000) until BR outputs stabilize.
4. For external comparison, enforce the same seed/scenario assumptions on both sides.

## 10) Common failure points

- **`ImportError: pyspiel ... DLL load failed`**: add MinGW runtime dir (`C:\Strawberry\c\bin`) before importing `pyspiel`.
- **Type mismatch in game params**: use decimal for doubles (e.g., `1.0`, not `1`) in game strings/JSON.
- **Grid definition errors**: ensure `(max - min)` is divisible by `step`.
- **Overlarge action space**: reduce grid granularity first, then scale up.
