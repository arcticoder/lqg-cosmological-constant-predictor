# lqg-cosmological-constant-predictor

Research code that attempts a first-principles estimate of the vacuum energy density (cosmological constant) from a loop-quantum-gravity-inspired framework, with Bayesian and Monte Carlo uncertainty quantification and cross-scale consistency checks.

**Status: research prototype. This has not produced a validated prediction.** The result depends on model assumptions, polymer parameters and coefficients that are chosen by the author. The cosmological constant is observed to be extremely small compared with naive quantum-field estimates. Whether this framework reproduces that value for physical reasons, rather than through parameter choice, is an open question that this code does not settle. Independent review is needed before any result is cited.

## Layout

| File | Purpose |
|---|---|
| `predict_cosmological_constant.py` | Command-line entry point with `first_principles` and `validation` modes |
| `predict_cosmological_constant_clean.py` | Alternative version of the predictor |
| `cross_scale_validator.py` | Checks consistency across length scales |
| `enhanced_exotic_matter_budget.py` | Exotic-matter budget calculation that uses the predicted constant |
| `gravitational_constant_discrepancy_resolution.py` | Script for the gravitational-constant discrepancy analysis |
| `uq_027_complete_resolution.py` | UQ check script |
| `docs/` | Technical documentation and the UQ framework description |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
# First-principles prediction at a chosen scale
python predict_cosmological_constant.py --mode first_principles --scale 1e-15 --verbose

# Validation across a scale range
python predict_cosmological_constant.py --mode validation --scale_range 1e-35,1e-10 --validate --output results.json

# Parameters you can change: --mu_polymer (default 0.15), --gamma_coefficient (default 1.0)
```

The `--scale_range` format is checked by `parse_range` in the script; see the source for the expected syntax.

## Limitations

- The polymer parameter and coefficient defaults are assumptions. Results change with them, and the sensitivity analysis in `docs/` shows how much.
- "Cross-scale consistency" means agreement between the model's own calculations at different scales. It is not an observational test.
- Monte Carlo and Bayesian intervals describe the spread under the model's priors, not the uncertainty of the underlying physics.
- Older documentation in this repo uses phrases such as "production" and "validated". Those describe software status, not the physics.

## Licence

See [LICENSE](LICENSE).
