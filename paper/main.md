# Hub-Coupled Risk and Paradigm Impact in Helion-Style Fusion: An Exploratory Monte Carlo Model

## Abstract

Helion-style fusion is a high-risk pathway whose importance is not fully captured by a single success probability. The project modeled here treats the pathway as a coupled system organized around pulsed field-reversed configuration (FRC) plasma compression, D-He3 / D-D fuel cycling, direct electricity recovery, and a demand narrative tied partly to AI and data-center electricity needs. The model is not a trained machine-learning system and is not a conventional statistical forecast. It is an exploratory, expert-elicited probability model with editable subjective priors, nonlinear bottleneck penalties, dependency clusters, Monte Carlo uncertainty, scenario analysis, and two additional metrics: Melting Point and Paradigm Impact Factor (PIF). In the generated base case, the model estimates a 31.8% mean probability of a credible fusion-to-electricity demonstration by 2030, 13.8% for stable 50 MW-class delivery or equivalent demonstration in 2028-2030, 15.3% for replicable commercial fusion by 2035, 8.3% for meaningful reduction of AI/data-center energy constraints by 2035, and 3.4% for visible downstream AI user cost or usage-limit improvement by 2035. The D-He3 hub is the most fragile cluster: a 15% deterioration produces the largest deterministic commercial-success probability drop, and a 35% hub deterioration crosses the configured 10% commercial-coherence threshold. The central finding is that this pathway may have low commercial-success probability under cautious priors while retaining high paradigm relevance.

## 1. Introduction

Fusion pathways differ not only in engineering design but also in the paradigms they imply. A pathway based on pulsed FRC formation, plasma acceleration and compression, D-He3 / D-D fuel logic, and direct electricity recovery is not well represented as a scaled-down tokamak or as a generic fusion project with a checklist of independent technical risks. It is better treated as a coupled system in which one cluster of assumptions can support, or weaken, multiple downstream claims at once.

This paper summarizes the research model already generated in this project. The model estimates subjective probabilities for five milestones: a credible fusion-to-electricity demonstration by 2030; stable 50 MW-class delivery or equivalent commercial demonstration during 2028-2030; replicable commercial fusion power by 2035; meaningful reduction of AI/data-center energy constraints by 2035; and visible downstream cost or usage-limit improvement for AI users by 2035. These milestones are intentionally distinct. Technical demonstration is not the same as repeatable engineering. Repeatable engineering is not the same as commercial net electricity. Commercial net electricity is not the same as broad AI infrastructure relevance. AI infrastructure relevance is not the same as cheaper or less constrained AI products for end users.

Success probability alone is also insufficient. A pathway can be unlikely yet still capable of reorganizing expectations if it succeeds, or capable of reshaping funding and regulatory sentiment if it fails visibly. The model therefore adds two exploratory metrics. The first is Melting Point, defined here not as a physical material temperature but as a systemic fragility threshold: the minimum deterioration in one or more central variables required to push commercial-success probability below a chosen threshold. The second is Paradigm Impact Factor, which separates probability from impact. PIF asks how much a pathway would change the field if it succeeds or visibly fails, rather than asking only whether success is likely.

## 2. Background

The background in this paper is intentionally cautious. The local project does not include verified external references, proprietary data, or experimental datasets. The technical description here is therefore limited to the pathway framing used by the model brief and project documentation, and should be source-checked before external publication.

The modeled pathway centers on a pulsed FRC approach. In broad terms, an FRC is a compact plasma configuration with closed magnetic field lines and no large central toroidal field coil. The model assumes a pathway in which plasmas are formed, accelerated, and compressed in pulses rather than confined continuously in a conventional thermal plant. It also assumes that electrical recovery is central to the system claim: a major part of the pathway's appeal is not merely producing fusion reactions, but doing so in a machine architecture where direct recovery of charged-particle energy could reduce dependence on a traditional steam-cycle heat engine.

Fuel logic is equally central. The model represents D-He3 as attractive because it can support a lower-neutron and direct-conversion narrative relative to more conventional D-T framing. It also represents D-He3 as fragile because practical D-He3 operation cannot be isolated from D-D side reactions, tritium inventory, neutron burden from side and secondary reactions, helium-3 fuel-cycle viability, and system-level net electricity accounting. These factors are not independent decorations around the model; they are tied to whether the pathway remains commercially coherent.

The model also includes AI/data-center demand pull. This is not a claim that fusion power would automatically reduce AI costs. Instead, it reflects the idea that rising electricity demand from compute infrastructure can strengthen the narrative and financing environment for advanced energy projects. The model treats downstream AI user price improvement as the most remote milestone because it requires not only technical and commercial fusion success, but enough deployment, cost reduction, grid or behind-the-meter relevance, and market transmission to affect user-facing AI products.

## 3. Conceptual Framework

The central conceptual choice is to model D-He3 as a hub rather than as one ordinary variable among many. In the default configuration, the D-He3 hub contains six variables: D-He3 reaction-rate adequacy, helium-3 fuel-cycle viability, D-D side reaction management, tritium inventory and regulatory manageability, neutron burden manageability, and direct energy recovery efficiency. These variables are linked because deterioration in one can weaken several claims simultaneously. For example, a weaker helium-3 fuel cycle does not merely reduce one technical score; it can also reduce commercial replicability, public credibility, and the plausibility of AI-scale infrastructure relevance. Similarly, neutron and tritium complications can weaken the low-neutron narrative, regulatory simplicity, maintainability, and the perceived value of the advanced-fuel route.

Hub-coupled failure means that the system does not fail as a set of independent coin flips. If the D-He3 hub weakens, the pathway can lose direct-recovery relevance, low-neutron differentiation, fuel-cycle coherence, commercial scalability, and public credibility together. This is why the model includes a hub penalty in milestone calculations and separately measures the D-He3 hub Melting Point.

The five milestone definitions enforce conceptual separation. A technical demonstration is credible fusion-to-electricity by 2030. It is closer to proof that the pathway can produce and measure meaningful electricity under controlled conditions. A 50 MW-class delivery milestone is an engineering-repeatability and delivery milestone for 2028-2030. Replicable commercial fusion by 2035 requires commercial coherence beyond a single showcase result. AI infrastructure relevance by 2035 requires the pathway to matter materially for data-center energy constraints. User-facing AI cost or usage-limit improvement is farther downstream still; it requires the energy effect to propagate through infrastructure, procurement, competition, and pricing.

Melting Point is defined as the minimum deterioration applied to a variable or cluster that pushes the target commercial-success probability below the configured threshold. In this project the target is replicable commercial fusion power by 2035 and the threshold is 10%. A low Melting Point indicates a fragile dependency.

Paradigm Impact Factor is not a probability of success. It is a probability-weighted impact measure. Positive PIF equals the success-pathway probability multiplied by an impact-if-success score. Negative PIF equals the visible-failure probability multiplied by an impact-if-failure score. Net PIF is Positive PIF minus Negative PIF. Absolute PIF is their sum, representing total paradigm relevance regardless of whether the outcome is favorable.

## 4. Model Design

The model is an exploratory expert-elicited probabilistic model. It uses editable priors stored in `config/default_config.yaml`, generated outputs in CSV form, and figures under `figures/`. It should not be read as a trained machine-learning model, a calibrated empirical forecast, or a standard generalized linear model. Its purpose is to make assumptions explicit and to examine how coupled bottlenecks affect subjective milestone probabilities.

Each technical or contextual variable has a 0-1 mean prior and a concentration parameter. The Monte Carlo sampler converts these into beta-distributed samples. The default sample count is 20,000. Higher concentration narrows uncertainty around the configured mean. Milestone scores use weighted geometric means, which makes weak inputs matter more than they would under a simple arithmetic average. Logistic transforms keep results in probability space. Nonlinear bottleneck penalties reduce milestone scores when a severe bottleneck falls below a configured threshold. Dependency weights link downstream milestones to upstream milestones, so downstream claims inherit some of the weakness of earlier stages.

The model also defines clusters. The D-He3 hub is the central cluster, but the configuration also includes an engineering chain, a commercialization chain, and an AI infrastructure relevance cluster. Scenario presets include a bear case, base case, bull case, D-He3 stress case, direct-energy-recovery stress case, AI-demand-pull bull case, and regulatory friction case.

Sensitivity analysis applies a configured 15% deterioration to each variable or cluster and computes the deterministic change in target commercial-success probability. Melting analysis applies a grid of deterioration values until the target probability crosses the configured 10% threshold. Sensitivity and melting calculations use deterministic mean-prior values, whereas milestone probability intervals use Monte Carlo sampling. Because the model is nonlinear, the deterministic point estimate for commercial success is not identical to the Monte Carlo mean.

PIF is computed from model-generated success probability and configured impact scores. In the base case, the success milestone is replicable commercial fusion power by 2035. Visible failure probability is modeled from non-success multiplied by a visibility score based on capital support, public credibility, and AI/data-center demand pull.

## 5. Variables and Assumptions

The default priors are subjective placeholders rather than empirical facts. Table 1 lists the key variables, their model role, D-He3 hub membership, and default prior value.

**Table 1. Key variables and default subjective priors**

| Variable | Role in model | D-He3 hub | Prior |
|---|---|---:|---:|
| FRC stability and repeatability | Pulsed formation, compression, and shot-to-shot repeatability | No | 0.46 |
| Plasma temperature / compression adequacy | Whether temperature, density, confinement, and compression align | No | 0.40 |
| D-He3 reaction-rate adequacy | Whether useful D-He3 burn contribution is plausible | Yes | 0.34 |
| D-D side reaction management | Whether D-D products remain manageable | Yes | 0.43 |
| Helium-3 fuel-cycle viability | Sourcing, breeding, recovery, or management of He3 | Yes | 0.32 |
| Tritium inventory and regulatory manageability | Tritium handling and regulatory manageability from side reactions | Yes | 0.46 |
| Neutron burden manageability | Activation, shielding, maintenance, and neutron-related claims | Yes | 0.41 |
| Direct energy recovery efficiency | Efficiency and reliability of pulsed direct recovery | Yes | 0.43 |
| Electrical diagnostics credibility | Credibility of electricity measurement and net accounting | No | 0.50 |
| Pulse repetition and component fatigue | Repetition rate, switching, coils, cycling, and fatigue | No | 0.34 |
| Materials / activation burden | First-wall, activation, shielding, and maintenance burden | No | 0.38 |
| System-level net electricity accounting | Recirculating power, duty cycle, auxiliaries, and net output | No | 0.37 |
| Cost and maintainability | Commercial maintainability beyond a showcase plant | No | 0.32 |
| Regulatory pathway | Licensing, safety case, fuel handling, and siting | No | 0.46 |
| Capital and partner support | Funding, partners, and offtake durability | No | 0.70 |
| AI/data-center demand pull | Strength of compute-electricity demand narrative | No | 0.76 |
| Public credibility and third-party validation | Outside validation, publications, and stakeholder trust | No | 0.50 |

The low priors on helium-3 fuel-cycle viability, pulse repetition and fatigue, cost and maintainability, D-He3 reaction-rate adequacy, and net electricity accounting encode a cautious view of the pathway. The higher priors on capital support and AI/data-center demand pull encode the assumption that external demand narratives and financing interest may remain strong even while technical uncertainties remain large.

## 6. Results

All numerical results in this section come from the generated CSV outputs in the project. The five requested figures were present: `milestone_probability_distributions.png`, `melting_curve_dhe3_hub.png`, `tornado_sensitivity.png`, `paradigm_impact_bar.png`, and `dependency_network.png`.

**Milestone probabilities.** In the base case, the model estimates 31.8% mean probability for credible fusion-to-electricity demonstration by 2030, with a 5-95% interval of 24.3-37.8%. Stable 50 MW-class delivery or equivalent commercial demonstration in 2028-2030 has a mean probability of 13.8%, with interval 8.5-19.3%. Replicable commercial fusion power by 2035 has a mean probability of 15.3%, with interval 8.7-22.3%. Meaningful reduction of AI/data-center energy constraints by 2035 is lower, at 8.3% with interval 3.9-13.3%. Visible downstream cost or usage-limit improvement for AI users by 2035 is lower still, at 3.4% with interval 1.3-6.0%. Figure 1, the milestone probability distribution plot, visualizes these distributions.

**Sensitivity rankings.** Deterministic sensitivity analysis targets replicable commercial fusion power by 2035. The base deterministic mean-prior probability for this target is 21.1%. A 15% deterioration of the D-He3 hub produces the largest absolute drop, from 21.1% to 16.3%, a 4.8 percentage point loss and a 22.7% relative drop. The next largest cluster losses are commercialization chain, from 21.1% to 18.3% (2.8 percentage points); AI infrastructure relevance, from 21.1% to 18.4% (2.7 percentage points); helium-3 fuel-cycle viability alone, from 21.1% to 18.7% (2.5 percentage points); and the pulsed FRC engineering chain, from 21.1% to 18.9% (2.2 percentage points). Figure 3, the tornado sensitivity plot, summarizes the largest sensitivity effects.

**Melting Point.** The D-He3 hub has the lowest cluster Melting Point. It crosses below the configured 10% commercial-success threshold after approximately 35% deterioration, with probability at the crossing of 9.999%. At the configured 25% stress level, the D-He3 hub reduces deterministic commercial-success probability from 21.1% to 13.1%, a 38.1% relative drop. The commercialization chain crosses at 49% deterioration, while AI infrastructure relevance and the engineering chain cross at 50%. Among individual variables, D-He3 reaction-rate adequacy crosses at 52%, helium-3 fuel-cycle viability at 54%, cost and maintainability at 58%, pulse repetition and component fatigue at 60%, and net electricity accounting at 60%. Figure 2, the D-He3 melting curve, shows the hub deterioration curve.

**Scenario comparison.** Scenario results preserve the basic ordering. In the bear case, replicable commercial fusion by 2035 falls to 10.1%, AI energy constraint reduction to 4.8%, and user-facing AI improvement to 1.6%. In the bull case, replicable commercial fusion rises to 21.4%, AI energy constraint reduction to 12.7%, and user-facing AI improvement to 5.9%. The D-He3 stress case is the most severe scenario for the commercial-success target, reducing replicable commercial fusion to 7.5%, AI energy constraint reduction to 3.8%, and user-facing AI improvement to 1.4%. The direct-energy-recovery stress case gives 11.8% for replicable commercial fusion, while the regulatory friction case gives 12.7%. The AI-demand-pull bull case improves AI-related outcomes, but only modestly: AI energy constraint reduction reaches 9.5% and user-facing improvement reaches 4.2%.

**Paradigm Impact Factor.** In the base case, success probability for the PIF target is 15.3%. The configured impact-if-success score is 0.804, the impact-if-failure score is 0.634, and visible-failure probability is 37.5%. Positive PIF is 0.123, Negative PIF is 0.238, Net PIF is -0.115, and Absolute PIF is 0.361. The model therefore classifies the base case as low probability but high paradigm impact. The bull case has the highest Absolute PIF, 0.432, and the D-He3 stress case has the most negative Net PIF, -0.190. Figure 4 presents the PIF comparison, and Figure 5 shows the dependency network with the D-He3 hub highlighted.

## 7. Discussion

The results support the thesis that Helion-style fusion should be evaluated as a hub-coupled pathway. The model does not say that commercial success is impossible. It says that under the current cautious subjective priors, the pathway's commercial-success probability remains low-to-moderate, and downstream AI user benefits are much less likely than an earlier technical demonstration.

D-He3 is attractive in the model for the same reason it is fragile. It supports the route's differentiating story: advanced fuel, lower-neutron ambitions, direct-energy-recovery relevance, and a different image of what a fusion power plant could be. But those claims depend on a tightly coupled set of conditions. If reaction rates, helium-3 fuel-cycle viability, D-D side reaction management, tritium inventory, neutron burden, or direct recovery weaken together, the pathway loses more than one technical component. It loses commercial coherence.

This helps explain why the D-He3 hub dominates sensitivity and melting analysis. A hub stress affects the target probability more than any single variable stress because it attacks the connective tissue of the pathway. The model's 35% D-He3 hub Melting Point does not mean that the physical machine melts. It means that the modeled commercial case falls below the configured 10% coherence threshold when the hub is weakened enough.

The AI results are also instructive. AI/data-center demand pull has a high prior, but demand pull alone does not make electricity cheaper or more available to AI users. The user-facing AI improvement milestone has the lowest base-case probability because it sits at the end of a long chain: technical success, repeatability, commercial net electricity, deployment scale, infrastructure relevance, and economic pass-through. This is why an AI-demand-pull bull scenario improves AI outcomes only modestly.

Finally, PIF clarifies why a low probability pathway can still matter. Commercial failure and scientific or conceptual significance are not the same. Even a failed high-profile advanced-fuel effort could affect FRC physics, pulsed power, diagnostics, high-power electronics, investor beliefs, regulatory categories, and public expectations about fusion timelines. That impact can be positive, negative, or both.

## 8. Limitations

The model has substantial limitations. The priors are subjective and editable. No proprietary Helion data are used. Public information is incomplete, and the local project did not include verified external references. The model structure reflects interpretive assumptions about which variables matter and how they are coupled. The resulting probabilities are not objective forecasts.

The D-He3 hub definition is also a modeling choice. A different analyst might include different variables, use different weights, or model coupling in a more mechanistic way. The nonlinear bottleneck penalties and dependency weights are transparent but not empirically calibrated. The beta priors encode uncertainty around subjective means, not observed frequency distributions.

Melting Point is a systemic metric, not a physical metric. It should not be confused with material melting temperature, wall loading limits, or thermal engineering margins. It measures when the modeled pathway loses commercial coherence under deteriorating assumptions. PIF is likewise conceptual. It is not a standard bibliometric indicator, market valuation, or social impact metric. Its purpose is to separate "how likely" from "how field-changing."

## 9. Conclusion

The generated model portrays Helion-style fusion as a low-probability but high-paradigm-impact pathway under cautious subjective priors. The base-case estimate for replicable commercial fusion by 2035 is 15.3%, while the user-facing AI improvement milestone is only 3.4%. Yet the pathway remains paradigm-relevant because success would challenge assumptions about fusion plant architecture, fuel choice, direct conversion, and energy-intensive AI infrastructure, while visible failure could reshape beliefs about advanced-fuel fusion timelines. The key risk is hub-coupled: D-He3 is not merely one variable, but the central fuel, engineering, and narrative hub. This pathway may fail commercially while still having high paradigm impact.
