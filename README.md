# Insider Early Detection

Code for the paper "Computer System for Early Detection of Insider Threats to Information
Confidentiality in Corporate Networks" (IDAACS 2027): a formal model of insider activity as
stages (normal work, reconnaissance, collection, preparation, exfiltration), a simulator, and
several detectors compared on simulated data.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Reproducing the paper results

The results come from `scripts/run_v6.py`. Seeds 0-29 were used during development
(`results/main_v6/`). Seeds 30-59 are the confirmatory run (`results/confirm_30_59/`).

```bash
# seeds 0-29
python scripts/run_v6.py run --seeds 0 30 --out results/main_v6 --workers 10
python scripts/run_v6.py main --out results/main_v6

# seeds 30-59
python scripts/run_v6.py run --seeds 30 60 --out results/confirm_30_59 --workers 10
python scripts/run_v6.py confirm --out results/confirm_30_59
```

`run` writes `per_seed.json`; `main` and `confirm` build the reports from it. One `run` of 30
seeds takes roughly 5-8 minutes on a 12-core Apple M3 Pro with 10 workers (estimated from file
timestamps, not measured). Adjust `--workers` to your machine.

Figure 3 is made by `paper/fig/fig3.py` from a `per_seed.json`:

```bash
python paper/fig/fig3.py results/confirm_30_59/per_seed.json fig3.png
```

## System of the paper and reproducibility

The system of the paper is the `Proposed user_counts` variant: resource-state mode
`user_counts` with gate (14). The LSTM, logistic regression and Isolation Forest baselines
receive the per-resource y_u(t).

Network training is not bit-for-bit reproducible across platforms and PyTorch versions.
An independent reproduction of seeds 30-59 on Linux is in `results/reproduction_linux/`
(see `INDEPENDENT_AUDIT.md`). Simulation, gate rates and the rule-based and DLP detectors
reproduce exactly; the networks differ by up to 4.7 points. H3 (gate (14) improves every
network) is reproduced. H1 (user counts > per-resource) is not: +3.3 pAUC-10, p = 0.22.

## Tests

```bash
pytest -q
```

## Layout

- `ied/` - model, stages, simulator, detectors, evaluation
- `scripts/run_v6.py` - the run used for the paper
- `scripts/run_experiment.py`, `scripts/run_diagnostics.py` - earlier versions
- `tests/` - tests
- `results/main_v6/`, `results/confirm_30_59/` - results used in the paper
- `results/` (everything else) - results of earlier versions, kept for reference
- `legacy/simulation.py` - early prototype, not used in the paper

## Citation

```bibtex
@inproceedings{balahur2027insider,
  title={Computer System for Early Detection of Insider Threats to Information Confidentiality in Corporate Networks},
  author={Balahur, Andrii and Kashtalian, Antonina and Savenko, Bohdan},
  booktitle={Proc. 14th IEEE International Conference on Intelligent Data Acquisition and Advanced Computing Systems (IDAACS)},
  year={2027},
  address={Athens, Greece}
}
```

## License

MIT, see [LICENSE](LICENSE).
