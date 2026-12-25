# Repository guide

Replication of Tomonori Kanno, "Maximum-Likelihood Value: A Currency-Independent Standard of Value
from Relative Market Prices", arXiv:2612.40219v1.

## Layout

- `src/config.py`: every experiment parameter.
- `src/tyler.py`: Tyler's shape estimator and the closed-form weights.
- `src/mlv.py`: the NV -> IVNV -> MLV fit of one update date.
- `src/universe.py`, `src/rolling.py`: point-in-time universe and the update schedule.
- `src/evaluation.py`, `src/dependence.py`: indices, event windows, Kendall's tau-b.
- `src/invariance.py`, `src/verification.py`, `src/simulation.py`: Propositions 1, 2, 4 and Appendix E.
- `data/data_loader.py`: all market data. `data/generate_synthetic.py`: all synthetic data.
- `exp/exp1.py` to `exp/exp5.py`: experiments. `tests/`: pytest. `results/`: outputs.

## Commands

Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
python -m exp.exp1            # also exp2 to exp5
python -m exp.exp1 --full     # paper configuration with every eligible issuer (also exp3)
python -m exp.exp1 --currencies-only   # parts that need exchange rates only (also exp3)
```

## Conventions

- Parameters only in `src/config.py`.
- Market data only through `data/data_loader.py`; equity bars only from the QuantX Dataloader.
  TLS certificate verification stays on.
- API keys only in an uncommitted `.env`.
- Unit tests use synthetic inputs. Tests marked `market_data` use a small cached slice and are
  skipped without keys.
- Never commit market data or series derived from it; `results/` holds summary tables and static
  figures.
- A rerun of an experiment overwrites its files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by hand.
