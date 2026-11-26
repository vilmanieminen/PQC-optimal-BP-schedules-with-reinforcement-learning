"""Part E evaluates previously selected policies on paired test shots."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neural_scheduler import (
    compare_policies, decode_neural_shot, evaluate_baselines, evaluate_neural,
    load_neural, prepare_datasets
)
from rl_model import evaluate_q_tables, make_error_dataset
from rl_results import load_model, save_csv, save_dataset, save_json, summarize_results

POLICIES = ["mixed_full", "bb72_only", "mixed_local_only"]
BASELINES = ["flooding", "fixed_serial", "random_serial"]
MAIN_PAIRS = [
    ("mixed_full", "random_serial"),
    ("mixed_full", "fixed_serial"),
    ("mixed_full", "bb72_only"),
    ("mixed_full", "mixed_local_only")
]


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def find_d_run(results_directory, chosen_run=None):
    """Choose by file completeness and folder date, without reading test metrics."""
    if chosen_run is None:
        candidates = sorted(Path(results_directory).glob("part_d_study_*"), reverse=True)
    else:
        candidates = [Path(chosen_run)]
    for directory in candidates:
        if not (directory / "settings.json").is_file() or not (directory / "manifest.json").is_file():
            continue
        entries = read_json(directory / "manifest.json")
        names = set()
        for entry in entries:
            path = directory / entry["path"].replace("\\", "/")
            if path.is_file():
                names.add(entry["name"])
        if names.issuperset(POLICIES):
            return directory
    raise FileNotFoundError(
        "No complete Part D study found. Keep this notebook beside results/, "
        "or set chosen_d_run to the folder containing settings.json, manifest.json "
        "and the three selected_model.npz files."
    )


def load_d_run(directory):
    settings = read_json(directory / "settings.json")
    manifest = {}
    for row in read_json(directory / "manifest.json"):
        manifest[row["name"]] = row
    models = {}
    provenance = {}
    for name in POLICIES:
        entry = manifest[name]
        path = directory / entry["path"].replace("\\", "/")
        model, meta = load_neural(path)
        if meta["max_sweeps"] != settings["max_sweeps"]:
            raise ValueError(f"{name} has a different sweep cap than the Part D settings.")
        if meta["selected_epoch"] != entry["selected_epoch"]:
            raise ValueError(f"{name} checkpoint and manifest disagree on the selected epoch.")
        if meta.get("training_seed") != settings.get("training_seed"):
            raise ValueError(f"{name} checkpoint and settings disagree on the training seed.")
        if model["use_wider"] != (name != "mixed_local_only"):
            raise ValueError(f"{name} checkpoint has the wrong feature configuration.")
        for component in ["x", "z"]:
            for parameter in model[component].values():
                if not np.all(np.isfinite(parameter)):
                    raise ValueError(f"{name} contains a non-finite parameter.")
        models[name] = model
        provenance[name] = {
            "checkpoint": str(path.resolve()),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "metadata": meta
        }

    if provenance["mixed_full"]["metadata"]["training_data"] != provenance["mixed_local_only"]["metadata"]["training_data"]:
        raise ValueError("The wider-feature control should use the same training data as mixed_full.")
    common_validation = provenance["mixed_full"]["metadata"]["validation_data"]
    for name in POLICIES:
        meta = provenance[name]["metadata"]
        training_graphs = {entry["code_size"] for entry in meta["training_data"]}
        expected_graphs = {72} if name == "bb72_only" else {72, 90}
        if training_graphs != expected_graphs or meta["validation_data"] != common_validation:
            raise ValueError(f"{name} does not match the planned graph or shared validation design.")
        for split in meta["training_data"] + meta["validation_data"]:
            if split["code_size"] == 144 or round(split["error_probability"], 8) in {0.04, 0.08}:
                raise ValueError("BB144 and rates .04/.08 must stay outside D training and validation.")
    return models, settings, provenance


def load_specialist(directory, max_sweeps):
    """Optional Part C reference trained specifically on BB144."""
    for entry in read_json(directory / "manifest.json"):
        if entry["code_size"] == 144 and entry["training_kind"] == "mixed":
            path = directory / entry["model_path"].replace("\\", "/")
            model, meta = load_model(path)
            if meta["max_sweeps"] != max_sweeps:
                raise ValueError("The Part C specialist must have the same sweep cap as Part D.")
            return model, {
                "checkpoint": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest(),
                "metadata": meta
            }
    raise ValueError("The selected Part C run has no mixed-rate BB144 checkpoint.")


def exposure(metadata, code_size, probability):
    """Define familiar settings by the checkpoint's original development data."""
    training = metadata["training_data"]
    validation = metadata["validation_data"]
    splits = training + validation
    graph_seen = any(row["code_size"] == code_size for row in splits)
    rates = sorted({round(row["error_probability"], 8) for row in splits})
    rate = round(probability, 8)
    if rate in rates:
        rate_status = "familiar"
    elif rates[0] < rate < rates[-1]:
        rate_status = "interpolation"
    else:
        rate_status = "extrapolation"
    group = "familiar_graph" if graph_seen else "unseen_graph"
    group += "_familiar_rate" if rate_status == "familiar" else "_omitted_rate"
    return {"graph_seen": graph_seen, "rate_status": rate_status, "transfer_group": group}


def graph_cycle_counts(H):
    """Count the length-4 Tanner cycles containing each candidate qubit."""
    shared_checks = H.T @ H
    np.fill_diagonal(shared_checks, 0)
    return np.sum(shared_checks * (shared_checks - 1) // 2, axis=1)


def first_difference(first, second):
    for index, (step_a, step_b) in enumerate(zip(first, second), start=1):
        if step_a["qubit"] != step_b["qubit"]:
            return index, step_a, step_b
    return None


def save_disagreement_traces(directory, outcomes, prepared, models, cap):
    """Trace the first differing logical outcome in each direction."""
    examples = []
    _, graphs = prepared
    cycles = {}
    for component in ["x", "z"]:
        cycles[component] = graph_cycle_counts(graphs[component]["H"])

    for other in ["bb72_only", "mixed_local_only"]:
        main = "mixed_full"
        chosen = set()
        for first, second in zip(outcomes[main], outcomes[other]):
            if first["success"] == second["success"]:
                continue
            winner = main if first["success"] else other
            if winner in chosen:
                continue
            chosen.add(winner)
            shot = first["shot"]
            trace_a = decode_neural_shot(prepared, shot, models[main], cap, record_trace=True)
            trace_b = decode_neural_shot(prepared, shot, models[other], cap, record_trace=True)
            detail = {main: trace_a, other: trace_b}
            filename = f"trace_{other}_{winner}_wins.json"
            save_json(detail, directory / filename)
            for component in ["x", "z"]:
                difference = first_difference(trace_a["trace_" + component], trace_b["trace_" + component])
                row = {
                    "shot": shot, "control": other, "logical_winner": winner, "component": component,
                    "main_component_success": trace_a["success_" + component],
                    "control_component_success": trace_b["success_" + component],
                    "trace_file": filename, "first_different_action": None
                }
                if difference is not None:
                    position, step_a, step_b = difference
                    row["first_different_action"] = position
                    for prefix, step in [("main", step_a), ("control", step_b)]:
                        row[prefix + "_four_cycles"] = int(cycles[component][step["qubit"]])
                        for key in ["qubit", "adjacent_mismatch", "belief_magnitude",
                                    "wider_mismatch", "before", "after"]:
                            row[prefix + "_" + key] = step[key]
                examples.append(row)
            if len(chosen) == 2:
                break
    return examples


def evaluate_setting(code_size, probability, shots, error_seed, schedule_seed,
                     cap, models, provenance, directory, specialist=None):
    """Generate one dataset and evaluate each method on its exact shot IDs."""
    dataset = make_error_dataset(code_size, probability, shots, error_seed)
    save_dataset(dataset, directory / "test_data.npz")
    prepared = prepare_datasets([dataset])[0]
    outcomes = {}
    all_results = evaluate_baselines(dataset, max_sweeps=cap, schedule_seed=schedule_seed)
    for name in BASELINES:
        outcomes[name] = [row for row in all_results if row["schedule"] == name]

    for name, model in models.items():
        rows = evaluate_neural(prepared, model, max_sweeps=cap)
        for row in rows:
            row["schedule"] = name
        outcomes[name] = rows
        all_results.extend(rows)

    pairs = list(MAIN_PAIRS)
    if specialist is not None and code_size == 144:
        rows = evaluate_q_tables(dataset, specialist, max_sweeps=cap,
                                 include_baselines=False, show_progress=False)
        for row in rows:
            row["schedule"] = "c_bb144_specialist"
        outcomes["c_bb144_specialist"] = rows
        all_results.extend(rows)
        pairs.append(("mixed_full", "c_bb144_specialist"))

    main_exposure = exposure(provenance["mixed_full"]["metadata"], code_size, probability)
    common = {"code_size": code_size, "error_probability": probability,
              "transfer_group": main_exposure["transfer_group"],
              "rate_status": main_exposure["rate_status"]}
    summary = summarize_results(all_results)
    for row in summary:
        row.update(common)
        name = row["schedule"]
        if name in provenance:
            row["policy_graph_seen"] = exposure(provenance[name]["metadata"], code_size, probability)["graph_seen"]
        elif name == "c_bb144_specialist":
            row["policy_graph_seen"] = True

    paired = []
    for first, second in pairs:
        row = compare_policies(outcomes[first], outcomes[second], first, second)
        row.update(common)
        paired.append(row)

    examples = save_disagreement_traces(directory, outcomes, prepared, models, cap)
    for row in examples:
        row.update(common)
    save_csv(all_results, directory / "results.csv")
    save_csv(summary, directory / "summary.csv")
    save_csv(paired, directory / "paired.csv")
    save_csv(examples, directory / "trace_index.csv")
    return summary, paired, examples


def summarize_transfer_groups(pairs):
    """Summarize wins and equal-weight per-setting LER differences by condition."""
    groups = {}
    for row in pairs:
        key = (row["second_policy"], row["transfer_group"])
        if key not in groups:
            groups[key] = []
        groups[key].append(row["ler_difference_first_minus_second"])

    summary = []
    for (control, group), differences in groups.items():
        summary.append({
            "second_policy": control, "transfer_group": group, "settings": len(differences),
            "main_lower_ler": sum(value < 0 for value in differences),
            "equal_ler": sum(value == 0 for value in differences),
            "main_higher_ler": sum(value > 0 for value in differences),
            "mean_ler_difference": float(np.mean(differences))
        })
    return summary


def plot_transfer(summary, pairs, colors):
    """Keep the same schedule color across all rate and metric panels."""
    names = BASELINES + POLICIES + ["max_adjacent_mismatch", "c_bb144_specialist"]
    # Earlier E notebooks passed seven colors, with their seventh for the specialist.
    if len(colors) == 7:
        if any(row["schedule"] == "max_adjacent_mismatch" for row in summary):
            colors = list(colors) + ["#475569"]
        else:
            colors = list(colors[:6]) + ["#485569", colors[6]]
    if len(colors) < len(names):
        raise ValueError("Provide seven colors. Include an eighth when plotting both optional controls.")
    codes = sorted({row["code_size"] for row in summary})
    metrics = ["failure_rate", "convergence_rate", "mean_total_sweeps"]
    titles = ["LER per shot", "Syndrome convergence", "Mean X + Z component sweeps"]
    figure, axes = plt.subplots(len(codes), 3, figsize=(14, 3.5 * len(codes)),
                                squeeze=False, constrained_layout=True)
    for index, code_size in enumerate(codes):
        for name, color in zip(names, colors):
            points = [r for r in summary if r["code_size"] == code_size and r["schedule"] == name]
            if not points:
                continue
            points.sort(key=lambda row: row["error_probability"])
            rates = [row["error_probability"] for row in points]
            for column, metric in enumerate(metrics):
                axis = axes[index, column]
                values = [row[metric] for row in points]
                axis.plot(rates, values, "o-", color=color, label=name.replace("_", " "))
                if name == "mixed_full":
                    for row in points:
                        status = row["rate_status"]
                        if status != "familiar":
                            marker = "o" if status == "interpolation" else "^"
                            axis.scatter(row["error_probability"], row[metric], marker=marker,
                                         s=105, facecolors="none", edgecolors="black", zorder=5)
        for column, axis in enumerate(axes[index]):
            unseen = any(r["code_size"] == code_size and r["schedule"] == "mixed_full"
                         and r.get("policy_graph_seen") is False for r in summary)
            graph_title = " (unseen graph)" if unseen else ""
            axis.set_title(f"BB{code_size}{graph_title} | {titles[column]}")
            axis.set_xlabel("Physical error probability")
            axis.grid(alpha=0.2)
            if column < 2:
                axis.set_ylim(-0.02, 1.02)
        axes[index, 0].legend(fontsize=8)
    figure.suptitle("Part E | Open markers indicate omitted rates for mixed full (▲ extrapolation)")

    paired_figure, paired_axes = plt.subplots(1, len(codes), figsize=(14, 4),
                                              squeeze=False, sharey=True, constrained_layout=True)
    for index, code_size in enumerate(codes):
        axis = paired_axes[0, index]
        for control in ["random_serial", "fixed_serial", "bb72_only", "mixed_local_only", "max_adjacent_mismatch", "c_bb144_specialist"]:
            rows = [r for r in pairs if r["code_size"] == code_size and r["second_policy"] == control]
            if not rows:
                continue
            rows.sort(key=lambda row: row["error_probability"])
            axis.plot([r["error_probability"] for r in rows],
                      [100 * r["ler_difference_first_minus_second"] for r in rows],
                      "o-", color=colors[names.index(control)], label=control.replace("_", " "))
        axis.axhline(0, color="0.4", linewidth=1, linestyle="--")
        axis.set(title=f"BB{code_size}", xlabel="Physical error probability")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    paired_axes[0, 0].set_ylabel("Mixed full minus comparator LER (percentage points)")
    paired_figure.suptitle("Paired comparison | Below zero favors mixed full")
    return figure, paired_figure
