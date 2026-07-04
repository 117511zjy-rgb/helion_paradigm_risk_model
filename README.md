# Helion-Style Fusion Pathway Risk Model

This is a small, configurable Python research model for estimating subjective
milestone probabilities and systemic risk structure for a Helion-style fusion
pathway. It does not use internet access and it does not treat Helion as a
smaller tokamak. The model represents a coupled system built around pulsed FRC
compression, D-He3 / D-D fuel cycling, direct electricity recovery, and
AI/data-center demand narratives.

The default priors in `config/default_config.yaml` are explicitly subjective
placeholders, not facts. Edit that file to change assumptions.

## Run

```bash
python3 helion_risk_model.py
```

Optional overrides:

```bash
python3 helion_risk_model.py --config config/default_config.yaml --samples 50000
python3 helion_risk_model.py --output-dir outputs
```

## Outputs

The default run writes:

- `milestone_probabilities.csv`
- `sensitivity_rankings.csv`
- `melting_point_report.csv`
- `paradigm_impact_report.csv`
- `melting_curves.csv`
- `figures/milestone_probability_distributions.png`
- `figures/melting_curve_dhe3_hub.png`
- `figures/tornado_sensitivity.png`
- `figures/paradigm_impact_bar.png`
- `figures/dependency_network.png`

## Model Structure

Each variable is a 0-1 subjective prior with an uncertainty concentration. The
Monte Carlo sampler converts those priors into beta distributions. A larger
concentration means narrower uncertainty around the stated mean.

Milestones are computed from:

- Weighted geometric means of relevant variables.
- Logistic transforms, so scores stay in probability space.
- Nonlinear bottleneck penalties, because a single severe bottleneck can
  dominate.
- Explicit milestone dependencies, so downstream claims depend on upstream
  technical and commercial coherence.
- A D-He3 hub penalty, because D-He3-related risks weaken together.

The five default milestones deliberately stay distinct:

- Technical success: credible fusion-to-electricity demonstration by 2030.
- Engineering repeatability: stable 50 MW-class delivery by 2028-2030.
- Commercial net electricity: replicable commercial fusion power by 2035.
- AI infrastructure relevance: meaningful reduction of AI/data-center energy
  constraints by 2035.
- User-facing impact: visible downstream cost or usage-limit improvement for AI
  users by 2035.

## Why D-He3 Is A Hub

The model treats D-He3 as a coupled hub rather than a normal independent
variable. The hub contains:

- D-He3 reaction-rate adequacy.
- He3 fuel-cycle viability.
- D-D side reaction management.
- Tritium inventory and regulatory manageability.
- Neutron burden from D-D and secondary D-T reactions.
- Direct-energy-recovery relevance.

If the D-He3 hub weakens, multiple downstream claims weaken together: fuel-cycle
coherence, low-neutron narrative, regulatory simplicity, direct electricity
recovery relevance, and public credibility. Independent coin flips would
understate that coupled-chain failure mode.

## Melting Point

Here, "Melting Point" is not a physical materials temperature. It is the
system-level fragility threshold at which the pathway stops being commercially
coherent.

Operationally, the script computes the minimum deterioration applied to each
variable or cluster needed to push the target commercial-success probability
below `model.probability_threshold`. By default, the target milestone is
`replicable_commercial_power_2035` and the threshold is 10%.

Melting and sensitivity reports use deterministic mean-prior values so they are
easy to audit. Milestone probabilities use Monte Carlo sampling, so their means
can differ from deterministic mean-prior point estimates when bottleneck
penalties and logistic dependencies are nonlinear.

The D-He3 hub melting score is the proportional probability collapse after the
configured hub stress in `model.hub_melting_stress`.

## Paradigm Impact Factor

Paradigm Impact Factor is separate from success probability. A low-probability
pathway can still have high PIF if it would reorganize assumptions about fusion,
electricity conversion, infrastructure planning, or governance.

The script computes:

- Positive PIF = `P(success pathway) * impact_if_success`
- Negative PIF = `P(visible failure) * impact_if_failure`
- Net PIF = `Positive PIF - Negative PIF`
- Absolute PIF = `Positive PIF + Negative PIF`

`P(visible failure)` is modeled as non-success multiplied by a visibility score
from capital support, public credibility, and AI/data-center demand pull.

## Editing Assumptions

Most changes should be made in `config/default_config.yaml`:

- Change variable `mean` values to alter priors.
- Change `concentration` to widen or narrow uncertainty.
- Edit milestone `weights`, `intercept`, and dependency weights to change the
  model logic.
- Edit `clusters.dhe3_hub` to change what is coupled through the D-He3 hub.
- Edit `scenarios` to add bear, bull, stress, or custom cases.
- Edit `pif` components to change impact assumptions.

Because the model is subjective, the outputs are best read as structured
decision-support, not forecasts.
