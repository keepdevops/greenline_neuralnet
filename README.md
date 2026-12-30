# greenline_neuralnet

Tkinter desktop app that loads OHLC-style tabular data, trains a linear close-price model with selectable weight optimizers, and shows analysis plots in a floating window.

**Part of [Cofiswarm](https://keepdevops.github.io/cofiswarm-desktop/).** Author: Bret Kuhne, Coficube LLC.

## What it does

The primary entry point is `grok_stock.py`. It opens a desktop GUI titled **Stock Grok Analysis** that:

- Loads market-like tables from several file formats (CSV, JSON, Parquet, Feather, HDF5/Keras `.h5`, DuckDB, Arrow IPC, Pickle)
- Expects columns `timestamp`, `open`, `high`, `low`, `close`, and volume as `vol` or `volume` (optional `ticker`)
- Trains a **linear** regressor: features `open, high, low, vol` → target `close`, with `StandardScaler` and MSE
- Updates weights through registered optimizers from `optimizers.py`: **AdaBelief**, **Lion**, **RAMS**, **HESM** (bias uses plain SGD)
- Shows a data grid, light/dark theme toggle, save/load model, and session autosave under `autosave/`
- Renders charts in a **detached** “Plot View” window (Float Plot), not in the main pane

This repository is Python research/prototype code in the Cofiswarm orbit. Unlike the Cofiswarm Go modules, it is a self-contained Tkinter application rather than a Go library package.

## How it fits in Cofiswarm

[Cofiswarm](https://keepdevops.github.io/cofiswarm-desktop/) is a larger desktop application made of self-supporting modules. This repo is adjacent tooling: experimental optimizers and a stock-analysis GUI. It is not imported as a Go module; run it on its own with Python.

## Requirements

- Python 3.12 verified in this environment (older docs mention 3.9+)
- Tkinter (`python3-tk` on Debian/Ubuntu)
- A display (local desktop or `DISPLAY` for X11)
- Packages in `requirements.txt` (see install below)

Optional system note: TensorFlow on this stack needed `numpy<2.2` (verified with `numpy==2.0.2` and `tensorflow==2.18.0`).

## Install / build

```bash
git clone https://github.com/keepdevops/greenline_neuralnet.git
cd greenline_neuralnet

sudo apt-get install -y python3-tk python3-venv   # Debian/Ubuntu; skip if already present

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

There is no compiled build step. The `Dockerfile` in this repo is **not** a working run path today (wrong `CMD` target and incomplete deps); use the venv flow above.

## Usage

### Main GUI (verified)

```bash
source .venv/bin/activate
python grok_stock.py
```

Then:

1. **Open File** → choose an OHLC CSV (or other supported format) with the required columns
2. Set **Optimizer** to a registered name (AdaBelief / Lion / RAMS / HESM)
3. Set iterations / learning rate → **Train Model**
4. **Float Plot** → choose a plot type (e.g. Stock Price, Returns Distribution)

Training writes `predictions.csv` in the working directory. Closing the app writes `autosave/last_session_state.json` and may write `autosave/model_autosave_*.h5`.

Verified in this environment with a 60-row sample OHLC CSV: window opened, CSV loaded into the grid, AdaBelief training completed, Float Plot showed Stock Price and Returns Distribution.

### Optimizer unit path (verified)

Registered optimizers reduce MSE on the same linear setup used by the GUI:

```bash
source .venv/bin/activate
python -c "from optimizers import optimizer_registry; print(optimizer_registry.get_optimizer_names())"
# -> ['AdaBelief', 'Lion', 'RAMS', 'HESM']
```

### Small demos that run today

```bash
source .venv/bin/activate
python grok_neuron_net.py   # toy 2-layer XOR net (runs; does not learn XOR well with current settings)
python CIPO.py              # standalone CIPO demo on synthetic data (prints final weights/loss)
```

## Configuration

There is no CLI flag set and no environment-variable configuration.

Settings live in the GUI (`StringVar`s) and are restored from `autosave/last_session_state.json` when present (window geometry, optimizer, learning rate, iterations, plot type, theme, last file path, some hyperparameter fields).

## Status / limitations

Honest inventory of what is incomplete or broken in the tree today:

| Area | Reality |
|------|---------|
| Model | Linear weights only in the main GUI—not a deep neural net despite some filenames |
| Optimizers in GUI | Only AdaBelief, Lion, RAMS, HESM from `optimizers.py`. AMDS / CIPO / BCIPO* live in other files or in `stock_grok.py` and are **not** registered for `grok_stock.py` |
| Default optimizer | `GridStockGrokGUI._init_variables` hard-codes `"AMDS"`, but parent `StockGrokGUI.__init__` then sets the first registered name (AdaBelief) before session restore—so the AMDS default is dead on the normal launch path |
| Plots | Main plot area is never packed; plots update only when floated. **Cumulative Returns** is listed but has no implementation branch. Learning Curves use mock random data. Trading buy/sell flags stay false after init. HESM Analysis builds a fresh optimizer (empty history) |
| Volume column | Training indexes `vol`; `volume` is renamed to `vol` on load, but a file missing both will break training |
| DuckDB / HDF5 loaders | DuckDB listing uses `sqlite_master` (likely wrong). HDF5 tries Keras `load_model` first, then a generic dataset walk—not a clean OHLC reader |
| Custom optimizers | UI has `+` / `↻`, but `custom_optimizers/` and `optimizer_template.py` are missing from the repo |
| `stock_grok.py` | Older/parallel GUI with inline AMDS/CIPO/BCIPO family; plot update code is truncated; Browse Data path is incomplete |
| Standalone scripts | `AMDS.py`, `SGD_ADAM.py` are non-runnable snippets. `AMDS_refined.py`, `AMDS_stock_data.py`, `BCIPO.py`, `BCIPO_Dropout.py`, `BCIPO-HESM.py` demos currently raise errors. `grok_stock_fixed.py` is a broken fragment. `sentiment_analysis.py` is unused. `neural_neural.py` simulates training with random values. `plot_results.py` targets burger/fries toy data, not OHLC |
| `data.csv` | Toy `sex,age,will_buy_fries,will_buy_hamburger` rows—not stock OHLC |
| Docker | `CMD` references missing `one_neuron_net.py`; image deps omit packages the GUI imports |
| Docs | `USER_MANUAL.md` overstates formats/features relative to the GUI; keyboard shortcuts claimed in older README text are not bound (only Ctrl+C / Ctrl+Q shut down) |
| Training UX | Training runs on the UI thread (window freezes). Progress text is easy to miss. Some GUI hyperparameter fields (e.g. L1/L2/dropout/weight init) are not applied in the training loop |

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2025 keepdevops.
