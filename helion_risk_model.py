#!/usr/bin/env python3
"""Configurable Helion-style fusion pathway risk model.

The model is deliberately interpretable. It uses subjective priors, weighted
geometric means, coupled milestone dependencies, nonlinear bottleneck penalties,
Monte Carlo uncertainty, sensitivity analysis, melting-point stress tests, and
Paradigm Impact Factor reporting.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "helion_mpl_cache")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import yaml


EPS = 1e-6


def clamp(value: float, low: float = EPS, high: float = 1.0 - EPS) -> float:
    return min(max(float(value), low), high)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def logit(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.clip(x, EPS, 1.0 - EPS)
    return np.log(x_arr / (1.0 - x_arr))


def weighted_geomean_frame(values: pd.DataFrame, weights: Mapping[str, float]) -> np.ndarray:
    columns = list(weights)
    weight_array = np.array([weights[column] for column in columns], dtype=float)
    weight_array = weight_array / weight_array.sum()
    clipped = values[columns].clip(EPS, 1.0 - EPS)
    return np.exp(np.log(clipped).to_numpy() @ weight_array)


def weighted_geomean_row(values: Mapping[str, float], weights: Mapping[str, float]) -> float:
    total_weight = sum(float(weight) for weight in weights.values())
    log_sum = 0.0
    for key, weight in weights.items():
        log_sum += (float(weight) / total_weight) * math.log(clamp(values[key]))
    return math.exp(log_sum)


def weighted_mean(components: Mapping[str, Mapping[str, float]]) -> float:
    weight_sum = sum(float(component["weight"]) for component in components.values())
    return sum(
        float(component["score"]) * float(component["weight"])
        for component in components.values()
    ) / weight_sum


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    required_sections = ["model", "variables", "clusters", "milestones", "scenarios", "pif"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing config section: {section}")

    variables = config["variables"]
    for name, prior in variables.items():
        mean = float(prior["mean"])
        if not 0.0 < mean < 1.0:
            raise ValueError(f"Variable {name} mean must be inside (0, 1).")
        concentration = float(
            prior.get("concentration", config["model"].get("default_concentration", 28))
        )
        if concentration <= 0.0:
            raise ValueError(f"Variable {name} concentration must be positive.")

    for cluster_name, cluster in config["clusters"].items():
        for variable in cluster["variables"]:
            if variable not in variables:
                raise ValueError(f"Cluster {cluster_name} references unknown variable {variable}.")
        for variable in cluster.get("weights", {}):
            if variable not in cluster["variables"]:
                raise ValueError(
                    f"Cluster {cluster_name} gives a weight for non-member {variable}."
                )

    seen_milestones: set[str] = set()
    for milestone_name, milestone in config["milestones"].items():
        for variable in milestone["weights"]:
            if variable not in variables:
                raise ValueError(
                    f"Milestone {milestone_name} references unknown variable {variable}."
                )
        for dependency in milestone.get("dependency_weights", {}):
            if dependency not in seen_milestones:
                raise ValueError(
                    f"Milestone {milestone_name} depends on {dependency}, "
                    "which must appear earlier in milestone order."
                )
        seen_milestones.add(milestone_name)

    for scenario_name, scenario in config["scenarios"].items():
        for cluster_name in scenario.get("cluster_multipliers", {}):
            if cluster_name not in config["clusters"]:
                raise ValueError(
                    f"Scenario {scenario_name} references unknown cluster {cluster_name}."
                )
        for variable in scenario.get("variable_multipliers", {}):
            if variable not in variables:
                raise ValueError(
                    f"Scenario {scenario_name} references unknown variable {variable}."
                )
        for variable in scenario.get("variable_deltas", {}):
            if variable not in variables:
                raise ValueError(
                    f"Scenario {scenario_name} references unknown variable {variable}."
                )

    target = config["model"]["target_milestone"]
    if target not in config["milestones"]:
        raise ValueError(f"Unknown target_milestone: {target}")
    pif_target = config["pif"]["success_probability_milestone"]
    if pif_target not in config["milestones"]:
        raise ValueError(f"Unknown PIF success_probability_milestone: {pif_target}")
    for variable in config["pif"].get("visibility_variables", {}):
        if variable not in variables:
            raise ValueError(f"PIF visibility references unknown variable {variable}.")


def scenario_config(config: Mapping[str, Any], scenario_name: str) -> dict[str, Any]:
    if scenario_name not in config["scenarios"]:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    adjusted = copy.deepcopy(config)
    scenario = adjusted["scenarios"][scenario_name]
    variables = adjusted["variables"]

    for cluster_name, multiplier in scenario.get("cluster_multipliers", {}).items():
        cluster = adjusted["clusters"][cluster_name]
        for variable in cluster["variables"]:
            variables[variable]["mean"] = clamp(variables[variable]["mean"] * multiplier)

    for variable, multiplier in scenario.get("variable_multipliers", {}).items():
        variables[variable]["mean"] = clamp(variables[variable]["mean"] * multiplier)

    for variable, delta in scenario.get("variable_deltas", {}).items():
        variables[variable]["mean"] = clamp(variables[variable]["mean"] + delta)

    return adjusted


def apply_deterioration(
    config: Mapping[str, Any], variables_to_stress: list[str], deterioration: float
) -> dict[str, Any]:
    adjusted = copy.deepcopy(config)
    multiplier = 1.0 - deterioration
    for variable in variables_to_stress:
        adjusted["variables"][variable]["mean"] = clamp(
            adjusted["variables"][variable]["mean"] * multiplier
        )
    return adjusted


def cluster_weights(config: Mapping[str, Any], cluster_name: str) -> dict[str, float]:
    cluster = config["clusters"][cluster_name]
    weights = cluster.get("weights", {})
    return {variable: float(weights.get(variable, 1.0)) for variable in cluster["variables"]}


def point_variable_frame(config: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            variable: [float(prior["mean"])]
            for variable, prior in config["variables"].items()
        }
    )


def sample_variable_frame(config: Mapping[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    n_samples = int(config["model"]["n_samples"])
    default_concentration = float(config["model"].get("default_concentration", 28))
    samples: dict[str, np.ndarray] = {}
    for variable, prior in config["variables"].items():
        mean = clamp(float(prior["mean"]))
        concentration = float(prior.get("concentration", default_concentration))
        alpha = mean * concentration
        beta = (1.0 - mean) * concentration
        samples[variable] = rng.beta(alpha, beta, size=n_samples)
    return pd.DataFrame(samples)


def compute_milestones(config: Mapping[str, Any], variable_values: pd.DataFrame) -> pd.DataFrame:
    results = pd.DataFrame(index=variable_values.index)

    # D-He3 is a coupled hub, not a normal independent component. If its
    # reaction rate, He3 supply, D-D/T side effects, neutron burden, or direct
    # recovery relevance weaken, several technical and narrative claims weaken
    # together. Modeling it as one hub prevents the model from treating those
    # failures as independent coin flips.
    hub = weighted_geomean_frame(variable_values, cluster_weights(config, "dhe3_hub"))

    for milestone_name, milestone in config["milestones"].items():
        weights = {key: float(value) for key, value in milestone["weights"].items()}
        score = weighted_geomean_frame(variable_values, weights)
        bottleneck = variable_values[list(weights)].min(axis=1).to_numpy()

        linear = (
            float(milestone["intercept"])
            + float(milestone.get("score_weight", 1.0)) * logit(score)
            + float(milestone.get("bottleneck_weight", 0.0)) * logit(bottleneck)
            + float(milestone.get("hub_weight", 0.0)) * logit(hub)
        )

        for dependency, dependency_weight in milestone.get("dependency_weights", {}).items():
            linear += float(dependency_weight) * logit(results[dependency].to_numpy())

        probability = sigmoid(linear)
        threshold = float(milestone.get("bottleneck_threshold", 0.0))
        penalty_strength = float(milestone.get("severe_bottleneck_penalty", 0.0))
        penalty_power = float(milestone.get("bottleneck_penalty_power", 2.0))
        if threshold > 0.0 and penalty_strength > 0.0:
            shortfall = np.maximum(0.0, threshold - bottleneck) / threshold
            probability = probability * np.exp(-penalty_strength * np.power(shortfall, penalty_power))

        results[milestone_name] = np.clip(probability, EPS, 1.0 - EPS)

    return results


def summarize_probabilities(
    scenario_name: str, config: Mapping[str, Any], probabilities: pd.DataFrame
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    scenario_label = config["scenarios"][scenario_name]["label"]
    for milestone_name, milestone in config["milestones"].items():
        series = probabilities[milestone_name]
        records.append(
            {
                "scenario": scenario_name,
                "scenario_label": scenario_label,
                "milestone": milestone_name,
                "milestone_label": milestone["label"],
                "mean_probability": series.mean(),
                "p05": series.quantile(0.05),
                "p50": series.quantile(0.50),
                "p95": series.quantile(0.95),
            }
        )
    return pd.DataFrame.from_records(records)


def run_scenario(
    base_config: Mapping[str, Any], scenario_name: str, seed_offset: int = 0
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    config = scenario_config(base_config, scenario_name)
    seed = int(base_config["model"]["random_seed"]) + seed_offset
    rng = np.random.default_rng(seed)
    variables = sample_variable_frame(config, rng)
    probabilities = compute_milestones(config, variables)
    return config, variables, probabilities


def point_probability(config: Mapping[str, Any], target_milestone: str | None = None) -> float:
    target = target_milestone or config["model"]["target_milestone"]
    probabilities = compute_milestones(config, point_variable_frame(config))
    return float(probabilities[target].iloc[0])


def sensitivity_analysis(config: Mapping[str, Any]) -> pd.DataFrame:
    target = config["model"]["target_milestone"]
    deterioration = float(config["model"]["sensitivity_deterioration"])
    base_probability = point_probability(config, target)
    records: list[dict[str, Any]] = []

    candidates: list[tuple[str, str, list[str], str]] = []
    for variable, prior in config["variables"].items():
        candidates.append(("variable", variable, [variable], prior.get("label", variable)))
    for cluster_name, cluster in config["clusters"].items():
        candidates.append(
            (
                "cluster",
                cluster_name,
                list(cluster["variables"]),
                cluster.get("label", cluster_name),
            )
        )

    for kind, name, variables_to_stress, label in candidates:
        stressed_config = apply_deterioration(config, variables_to_stress, deterioration)
        stressed_probability = point_probability(stressed_config, target)
        absolute_drop = base_probability - stressed_probability
        records.append(
            {
                "kind": kind,
                "name": name,
                "label": label,
                "target_milestone": target,
                "deterioration_fraction": deterioration,
                "base_probability": base_probability,
                "stressed_probability": stressed_probability,
                "absolute_drop": absolute_drop,
                "relative_drop": absolute_drop / max(base_probability, EPS),
                "variables": ", ".join(variables_to_stress),
            }
        )

    return pd.DataFrame.from_records(records).sort_values(
        ["absolute_drop", "relative_drop"], ascending=False
    )


def melting_point_analysis(config: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = config["model"]["target_milestone"]
    threshold = float(config["model"]["probability_threshold"])
    max_deterioration = float(config["model"]["melting_max_deterioration"])
    steps = int(config["model"]["melting_steps"])
    hub_stress = float(config["model"]["hub_melting_stress"])
    grid = np.linspace(0.0, max_deterioration, steps)
    base_probability = point_probability(config, target)

    candidates: list[tuple[str, str, list[str], str]] = []
    for variable, prior in config["variables"].items():
        candidates.append(("variable", variable, [variable], prior.get("label", variable)))
    for cluster_name, cluster in config["clusters"].items():
        candidates.append(
            (
                "cluster",
                cluster_name,
                list(cluster["variables"]),
                cluster.get("label", cluster_name),
            )
        )

    curve_records: list[dict[str, Any]] = []
    report_records: list[dict[str, Any]] = []
    for kind, name, variables_to_stress, label in candidates:
        probabilities = []
        for deterioration in grid:
            stressed_config = apply_deterioration(config, variables_to_stress, float(deterioration))
            probability = point_probability(stressed_config, target)
            probabilities.append(probability)
            curve_records.append(
                {
                    "kind": kind,
                    "name": name,
                    "label": label,
                    "target_milestone": target,
                    "deterioration_fraction": deterioration,
                    "probability": probability,
                }
            )

        melting_index = next(
            (idx for idx, probability in enumerate(probabilities) if probability < threshold),
            None,
        )
        if melting_index is None:
            melting_deterioration = math.nan
            probability_at_melting = math.nan
        else:
            melting_deterioration = float(grid[melting_index])
            probability_at_melting = float(probabilities[melting_index])

        stressed_at_hub_level = point_probability(
            apply_deterioration(config, variables_to_stress, hub_stress), target
        )
        report_records.append(
            {
                "kind": kind,
                "name": name,
                "label": label,
                "target_milestone": target,
                "threshold_probability": threshold,
                "base_probability": base_probability,
                "melting_point_deterioration": melting_deterioration,
                "probability_at_melting_point": probability_at_melting,
                "probability_at_configured_stress": stressed_at_hub_level,
                "configured_stress_fraction": hub_stress,
                "configured_stress_drop": base_probability - stressed_at_hub_level,
                "configured_stress_relative_drop": (base_probability - stressed_at_hub_level)
                / max(base_probability, EPS),
                "hub_melting_score": (
                    (base_probability - stressed_at_hub_level) / max(base_probability, EPS)
                    if name == "dhe3_hub"
                    else math.nan
                ),
                "variables": ", ".join(variables_to_stress),
            }
        )

    report = pd.DataFrame.from_records(report_records)
    report["melting_sort"] = report["melting_point_deterioration"].fillna(np.inf)
    report = report.sort_values(
        ["melting_sort", "configured_stress_drop"], ascending=[True, False]
    ).drop(columns=["melting_sort"])
    curves = pd.DataFrame.from_records(curve_records)
    return report, curves


def paradigm_impact_report(
    base_config: Mapping[str, Any], scenario_summaries: pd.DataFrame
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    pif = base_config["pif"]
    pif_milestone = pif["success_probability_milestone"]
    impact_if_success = weighted_mean(pif["success_components"])
    impact_if_failure = weighted_mean(pif["failure_components"])

    for scenario_name in base_config["scenarios"]:
        config = scenario_config(base_config, scenario_name)
        success_probability = float(
            scenario_summaries[
                (scenario_summaries["scenario"] == scenario_name)
                & (scenario_summaries["milestone"] == pif_milestone)
            ]["mean_probability"].iloc[0]
        )
        variable_means = {
            variable: float(prior["mean"]) for variable, prior in config["variables"].items()
        }
        visibility_score = weighted_geomean_row(variable_means, pif["visibility_variables"])
        visible_failure_probability = clamp(
            (1.0 - success_probability)
            * visibility_score
            * float(pif["visible_failure_multiplier"])
        )
        positive_pif = success_probability * impact_if_success
        negative_pif = visible_failure_probability * impact_if_failure
        records.append(
            {
                "scenario": scenario_name,
                "scenario_label": config["scenarios"][scenario_name]["label"],
                "success_milestone": pif_milestone,
                "success_probability": success_probability,
                "visible_failure_probability": visible_failure_probability,
                "impact_if_success": impact_if_success,
                "impact_if_failure": impact_if_failure,
                "positive_pif": positive_pif,
                "negative_pif": negative_pif,
                "net_pif": positive_pif - negative_pif,
                "absolute_pif": positive_pif + negative_pif,
            }
        )
    return pd.DataFrame.from_records(records)


def write_probability_distribution_plot(
    probabilities: pd.DataFrame, config: Mapping[str, Any], output_path: Path
) -> None:
    labels = [milestone["label"] for milestone in config["milestones"].values()]
    data = [probabilities[name].to_numpy() for name in config["milestones"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    parts = ax.violinplot(data, showmeans=False, showextrema=False, showmedians=True)
    colors = ["#36688d", "#7d5a50", "#579c87", "#9a6fb0", "#c9853a"]
    for idx, body in enumerate(parts["bodies"]):
        body.set_facecolor(colors[idx % len(colors)])
        body.set_edgecolor("#333333")
        body.set_alpha(0.65)
    parts["cmedians"].set_color("#111111")
    parts["cmedians"].set_linewidth(1.6)

    ax.set_title("Base-case milestone probability distributions")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels([shorten_label(label) for label in labels], rotation=25, ha="right")
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.8, alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_melting_curve_plot(curves: pd.DataFrame, config: Mapping[str, Any], output_path: Path) -> None:
    target = config["model"]["target_milestone"]
    threshold = float(config["model"]["probability_threshold"])
    subset = curves[(curves["kind"] == "cluster") & (curves["name"] == "dhe3_hub")]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        subset["deterioration_fraction"],
        subset["probability"],
        color="#b44b4b",
        linewidth=2.4,
        label="D-He3 hub stress",
    )
    ax.axhline(threshold, color="#333333", linestyle="--", linewidth=1.2, label="Threshold")
    ax.set_title("Melting curve for the D-He3 hub")
    ax.set_xlabel("Deterioration applied to D-He3 hub variables")
    ax.set_ylabel(config["milestones"][target]["label"])
    ax.set_ylim(0, max(0.25, subset["probability"].max() * 1.2))
    ax.grid(color="#d8d8d8", linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_tornado_plot(sensitivity: pd.DataFrame, output_path: Path) -> None:
    top = sensitivity.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#b44b4b" if kind == "cluster" else "#4f7cac" for kind in top["kind"]]
    ax.barh(top["label"], top["absolute_drop"], color=colors, alpha=0.85)
    ax.set_title("Sensitivity: probability loss after configured deterioration")
    ax.set_xlabel("Absolute probability drop")
    ax.grid(axis="x", color="#d8d8d8", linewidth=0.8, alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_pif_plot(pif_report: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(pif_report))
    width = 0.22
    ax.bar(x - width, pif_report["positive_pif"], width, label="Positive PIF", color="#579c87")
    ax.bar(x, -pif_report["negative_pif"], width, label="Negative PIF", color="#b44b4b")
    ax.bar(x + width, pif_report["net_pif"], width, label="Net PIF", color="#4f7cac")
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.set_title("Paradigm Impact Factor by scenario")
    ax.set_ylabel("PIF units")
    ax.set_xticks(x)
    ax.set_xticklabels(pif_report["scenario_label"], rotation=25, ha="right")
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_dependency_network(config: Mapping[str, Any], output_path: Path) -> None:
    graph = nx.DiGraph()

    for variable, prior in config["variables"].items():
        graph.add_node(variable, label=prior.get("label", variable), kind="variable")
    for cluster_name, cluster in config["clusters"].items():
        graph.add_node(cluster_name, label=cluster.get("label", cluster_name), kind="cluster")
        for variable in cluster["variables"]:
            graph.add_edge(variable, cluster_name, weight=cluster.get("weights", {}).get(variable, 1.0))
    for milestone_name, milestone in config["milestones"].items():
        graph.add_node(milestone_name, label=shorten_label(milestone["label"], max_len=34), kind="milestone")
        for variable, weight in milestone["weights"].items():
            graph.add_edge(variable, milestone_name, weight=weight)
        graph.add_edge("dhe3_hub", milestone_name, weight=milestone.get("hub_weight", 0.0))
        for dependency, weight in milestone.get("dependency_weights", {}).items():
            graph.add_edge(dependency, milestone_name, weight=weight)

    layout = nx.spring_layout(graph, seed=7, k=0.85, iterations=120)
    kind_colors = {
        "variable": "#8da0cb",
        "cluster": "#fc8d62",
        "milestone": "#66c2a5",
    }
    dhe3_members = set(config["clusters"]["dhe3_hub"]["variables"]) | {"dhe3_hub"}
    node_colors = [
        "#b44b4b" if node in dhe3_members else kind_colors[graph.nodes[node]["kind"]]
        for node in graph.nodes
    ]
    node_sizes = [
        850 if graph.nodes[node]["kind"] == "milestone" else 650 if graph.nodes[node]["kind"] == "cluster" else 360
        for node in graph.nodes
    ]

    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_edges(graph, layout, ax=ax, alpha=0.20, arrowsize=8, width=0.8)
    nx.draw_networkx_nodes(
        graph,
        layout,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        linewidths=0.6,
        edgecolors="#333333",
        alpha=0.92,
    )
    labels = {node: wrap_node_label(graph.nodes[node]["label"]) for node in graph.nodes}
    nx.draw_networkx_labels(graph, layout, labels=labels, font_size=7, ax=ax)
    ax.set_title("Dependency network with D-He3 hub highlighted")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def shorten_label(label: str, max_len: int = 28) -> str:
    return label if len(label) <= max_len else label[: max_len - 3].rstrip() + "..."


def wrap_node_label(label: str, max_words_per_line: int = 3) -> str:
    words = label.split()
    lines = [
        " ".join(words[idx : idx + max_words_per_line])
        for idx in range(0, len(words), max_words_per_line)
    ]
    return "\n".join(lines)


def write_outputs(
    config: Mapping[str, Any],
    scenario_summaries: pd.DataFrame,
    base_probabilities: pd.DataFrame,
    sensitivity: pd.DataFrame,
    melting_report: pd.DataFrame,
    melting_curves: pd.DataFrame,
    pif_report: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    scenario_summaries.to_csv(output_dir / "milestone_probabilities.csv", index=False)
    sensitivity.to_csv(output_dir / "sensitivity_rankings.csv", index=False)
    melting_report.to_csv(output_dir / "melting_point_report.csv", index=False)
    melting_curves.to_csv(output_dir / "melting_curves.csv", index=False)
    pif_report.to_csv(output_dir / "paradigm_impact_report.csv", index=False)

    write_probability_distribution_plot(
        base_probabilities, config, figures_dir / "milestone_probability_distributions.png"
    )
    write_melting_curve_plot(
        melting_curves, config, figures_dir / "melting_curve_dhe3_hub.png"
    )
    write_tornado_plot(sensitivity, figures_dir / "tornado_sensitivity.png")
    write_pif_plot(pif_report, figures_dir / "paradigm_impact_bar.png")
    write_dependency_network(config, figures_dir / "dependency_network.png")


def format_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def console_report(
    config: Mapping[str, Any],
    base_summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    melting_report: pd.DataFrame,
    pif_report: pd.DataFrame,
) -> str:
    lines: list[str] = []
    target = config["model"]["target_milestone"]
    threshold = float(config["model"]["probability_threshold"])

    lines.append("Helion-style fusion pathway research model")
    lines.append("Subjective priors only; edit config/default_config.yaml to change assumptions.")
    lines.append("")
    lines.append("Base-case milestone probabilities, with Monte Carlo 5-95% intervals:")
    for _, row in base_summary.iterrows():
        lines.append(
            f"- {row['milestone_label']}: "
            f"{format_percent(row['mean_probability'])} "
            f"({format_percent(row['p05'])}-{format_percent(row['p95'])})"
        )

    lines.append("")
    lines.append(f"Most fragile bottlenecks for {config['milestones'][target]['label']}:")
    for _, row in sensitivity.head(5).iterrows():
        lines.append(
            f"- {row['label']}: {format_percent(row['absolute_drop'])} absolute drop "
            f"after {format_percent(row['deterioration_fraction'])} deterioration"
        )

    dhe3_row = melting_report[
        (melting_report["kind"] == "cluster") & (melting_report["name"] == "dhe3_hub")
    ].iloc[0]
    melting = dhe3_row["melting_point_deterioration"]
    if math.isnan(melting):
        melting_text = f"does not cross below {format_percent(threshold)} within the configured stress grid"
    else:
        melting_text = (
            f"crosses below {format_percent(threshold)} after about "
            f"{format_percent(float(melting))} deterioration"
        )
    lines.append("")
    lines.append(
        "D-He3 hub Melting Point: "
        f"{melting_text}; configured hub melting score is "
        f"{format_percent(float(dhe3_row['hub_melting_score']))}."
    )

    base_pif = pif_report[pif_report["scenario"] == "base_case"].iloc[0]
    low_probability_high_pif = (
        base_pif["success_probability"] < 0.25 and base_pif["absolute_pif"] > 0.25
    )
    lines.append("")
    lines.append(
        "Base-case PIF: "
        f"positive {base_pif['positive_pif']:.3f}, "
        f"negative {base_pif['negative_pif']:.3f}, "
        f"net {base_pif['net_pif']:.3f}, "
        f"absolute {base_pif['absolute_pif']:.3f}. "
        f"Low probability but high PIF: {'yes' if low_probability_high_pif else 'no'}."
    )
    lines.append("")
    lines.append(
        "Interpretation: This pathway may fail commercially while still having high "
        "paradigm impact. The central risk is not just a list of hard components; "
        "it is that the D-He3 hub couples fuel-cycle credibility, side reactions, "
        "neutron burden, tritium handling, and the relevance of direct electricity "
        "recovery into one commercial-coherence threshold."
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/default_config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory from config.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override Monte Carlo sample count.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.samples is not None:
        config["model"]["n_samples"] = args.samples

    scenario_summaries: list[pd.DataFrame] = []
    base_probabilities: pd.DataFrame | None = None
    base_config: dict[str, Any] | None = None
    for idx, scenario_name in enumerate(config["scenarios"]):
        scenario_cfg, _, probabilities = run_scenario(config, scenario_name, seed_offset=idx * 1000)
        summary = summarize_probabilities(scenario_name, scenario_cfg, probabilities)
        scenario_summaries.append(summary)
        if scenario_name == "base_case":
            base_probabilities = probabilities
            base_config = scenario_cfg

    if base_probabilities is None or base_config is None:
        raise ValueError("Config must include a base_case scenario.")

    all_summaries = pd.concat(scenario_summaries, ignore_index=True)
    sensitivity = sensitivity_analysis(base_config)
    melting_report, melting_curves = melting_point_analysis(base_config)
    pif_report = paradigm_impact_report(config, all_summaries)

    output_dir = args.output_dir or Path(config["model"]["output_dir"])
    write_outputs(
        base_config,
        all_summaries,
        base_probabilities,
        sensitivity,
        melting_report,
        melting_curves,
        pif_report,
        output_dir,
    )
    base_summary = all_summaries[all_summaries["scenario"] == "base_case"]
    print(console_report(base_config, base_summary, sensitivity, melting_report, pif_report))


if __name__ == "__main__":
    main()
