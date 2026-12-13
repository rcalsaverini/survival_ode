# Neural ODE-based survival analysis

A PyTorch research prototype for modeling time-to-event distributions with neural hazard rates and differentiable ordinary differential equation integration.

**Maturity: Research prototype.** Historical implementation; not validated for clinical or production use.

## Idea

Let h(t | x) be a nonnegative conditional hazard rate. Its cumulative hazard H satisfies dH/dt = h(t | x), with H(0 | x) = 0. The survival function is exp(-H(t | x)). For right-censored observations the usual log likelihood combines the negative cumulative hazard with an event-dependent log-hazard term.

This experiment uses a neural network for h and integrates the cumulative hazard with torchdiffeq, rather than assuming a fixed parametric survival distribution.

## Code

- [models.py](survival_ode/models.py): neural hazard, ODE integration and survival log likelihood.
- [network_building_utils.py](survival_ode/network_building_utils.py): construction of hazard networks.
- [train.py](survival_ode/train.py): training loop.
- [examples/fake_data.py](examples/fake_data.py): synthetic covariates and event/censoring times.

## Reproduction and limitations

The repository contains historical dependency requirements and tests. Inspect `requirements.txt` and `requirements_dev.txt` before creating an isolated environment; compatibility with current PyTorch versions is unverified.

The code needs scientific validation before use: check the censoring convention and likelihood tensor shapes, positivity of the hazard, and whether numerical integration starts at time zero. In particular, the current forward path passes observed times to the integrator without explicitly prepending zero. No empirical performance claims are made here.

## License

The original software is licensed under the [MIT License](LICENSE), matching the existing setup.py classifier.
