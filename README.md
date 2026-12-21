# FRIX — Friction-Realistic Intraday eXecution

![CI](https://github.com/kabNath/frix-project/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![PyPI](https://img.shields.io/pypi/v/frix.svg)](https://pypi.org/project/frix/)
[![Release](https://img.shields.io/github/v/release/kabNath/frix-project)](https://github.com/kabNath/frix-project/releases/latest)

An execution simulator and reproducible benchmark for classical strategies, deep reinforcement learning (PPO/SAC), and an LLM meta-controller on crypto limit-order-book data.

**What it demonstrates:** matching and queue contention, slippage, exchange fees, adverse selection, reproducible evaluation, and regression tests for execution and accounting bugs.

## Try it

```bash
pip install frix
```

From a clone, run the synthetic demonstration and offline tests:

```bash
pip install -r requirements-dev.txt
python demo.py
pytest -q
```

- [Browser demo source](spaces-static/): a JavaScript simulator with a Python reference self-check.
- [Local Gradio interface](app.py): execution cost decomposition, friction sweep and baseline selection.
- [PyPI](https://pypi.org/project/frix/) · [Releases](https://github.com/kabNath/frix-project/releases)

## Results and limitations

On the reported BTC and ETH test windows, none of the evaluated learned strategies had lower mean implementation shortfall than the selected classical reference. The LLM was evaluated on BTC only. **The real-data estimates and significance tests remain provisional**: the reference was selected on the test set, and the corrected selection protocol has not been used to recompute them.

The synthetic demonstration verifies the machinery, not performance on real markets. Historical fee columns for passive strategies also conflated fees and adverse selection; implementation shortfall is unaffected by that accounting split.

- [Technical guide: results, methods, installation and reproduction](docs/TECHNICAL_GUIDE.md)
- [Benchmark specification](docs/FRIX_execution_benchmark_spec.md)
- [Historical results](results.csv) · [Fee/adverse-selection correction](results/FEE_ADVERSE_SPLIT.md)

## Project map

| Path | Purpose |
|---|---|
| `frix/` | Simulator, classical policies, data loaders, RL and LLM |
| `tests/` | Offline regression tests |
| `results/`, `results.csv`, `figures/` | Published evidence and corrections |
| `spaces-static/`, `spaces/`, `app.py` | Browser and Python demonstrations |
| `extras/` | Supplementary experiments |
| [RELEASE.md](RELEASE.md) | Historical v0.1.0 release dossier |

[MIT license](LICENSE).
