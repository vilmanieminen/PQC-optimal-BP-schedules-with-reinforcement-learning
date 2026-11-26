"""Plotting and saving helpers, kept separate from the learning algorithm."""
from pathlib import Path
import csv
import json
import hashlib
import platform
import numpy as np
import matplotlib.pyplot as plt
from functions import wilson_interval


def summarize_results(results):
    schedules = []
    for result in results:
        if result["schedule"] not in schedules:
            schedules.append(result["schedule"])
    summary = []
    for schedule in schedules:
        shots = 0
        failures = 0
        nonconverged = 0
        logical_failures = 0
        total_sweeps = 0
        total_updates = 0
        rewards = []
        for result in results:
            if result["schedule"] == schedule:
                shots += 1
                if not result["success"]:
                    failures += 1
                if not result["converged"]:
                    nonconverged += 1
                elif not result["success"]:
                    logical_failures += 1
                total_sweeps += result["total_component_sweeps"]
                total_updates += result["variable_updates"]
                if "reward" in result:
                    rewards.append(result["reward"])
        if failures != nonconverged + logical_failures:
            raise ValueError("Failure categories are inconsistent.")
        converged = shots - nonconverged
        failure_low, failure_high = wilson_interval(failures, shots)
        convergence_low, convergence_high = wilson_interval(converged, shots)
        summary.append({
            "schedule": schedule,
            "shots": shots,
            "failures": failures,
            "nonconverged_shots": nonconverged,
            "converged_logical_failures": logical_failures,
            "failure_rate": failures / shots,
            "failure_ci_low": float(failure_low),
            "failure_ci_high": float(failure_high),
            "convergence_rate": converged / shots,
            "convergence_ci_low": float(convergence_low),
            "convergence_ci_high": float(convergence_high),
            "mean_total_sweeps": total_sweeps / shots,
            "mean_variable_updates": total_updates / shots
        })
        if len(rewards) == shots:
            summary[-1]["mean_reward"] = float(np.mean(rewards))
    return summary


def compare_paired_results(results):
    learned_results = {}
    for result in results:
        if result["schedule"] == "q_learning":
            learned_results[result["shot"]] = result
    comparisons = []
    for schedule in ["flooding", "fixed_serial", "random_serial"]:
        shots = 0
        q_only_successes = 0
        baseline_only_successes = 0
        for result in results:
            if result["schedule"] == schedule:
                shots += 1
                learned = learned_results[result["shot"]]
                if learned["success"] and not result["success"]:
                    q_only_successes += 1
                if result["success"] and not learned["success"]:
                    baseline_only_successes += 1
        if shots > 0:
            difference = (baseline_only_successes - q_only_successes) / shots
            comparisons.append({
                "baseline": schedule,
                "q_only_successes": q_only_successes,
                "baseline_only_successes": baseline_only_successes,
                "ler_difference_q_minus_baseline": difference
            })
    return comparisons


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
    temporary.replace(path)


def save_csv(rows, path):
    if len(rows) == 0:
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_model(model, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(
            file,
            H_X=model["H_X"],
            H_Z=model["H_Z"],
            Q_x=model["Q_x"],
            Q_z=model["Q_z"],
            metadata_json=json.dumps(metadata)
        )
    temporary.replace(path)


def load_model(path):
    with np.load(path, allow_pickle=False) as saved:
        model = {}
        for name in ["H_X", "H_Z", "Q_x", "Q_z"]:
            model[name] = saved[name].copy()
        metadata = json.loads(str(saved["metadata_json"].item()))
    return model, metadata


def save_dataset(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(
            file,
            H_X=dataset["H_X"],
            H_Z=dataset["H_Z"],
            errors_x=dataset["errors_x"],
            errors_z=dataset["errors_z"],
            syndromes_x=dataset["syndromes_x"],
            syndromes_z=dataset["syndromes_z"],
            settings_json=json.dumps(dataset["settings"])
        )
    temporary.replace(path)


def load_dataset(path):
    dataset = {}
    with np.load(path, allow_pickle=False) as saved:
        for name in ["H_X", "H_Z", "errors_x", "errors_z", "syndromes_x", "syndromes_z"]:
            dataset[name] = saved[name].copy()
        dataset["settings"] = json.loads(str(saved["settings_json"].item()))
    return dataset


def save_sources(directory, extra_files=()):
    """Keep the exact source and software versions with each experiment."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    filenames = ["decoder.py", "functions.py", "rl_model.py", "rl_results.py"]
    filenames.extend(extra_files)
    for name in filenames:
        source = Path(__file__).with_name(name)
        content = source.read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        temporary = directory / (name + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(directory / name)
    metadata = {
        "source_sha256": hashes,
        "python": platform.python_version(),
        "numpy": np.__version__
    }
    save_json(metadata, directory / "software.json")


def save_figure(figure, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    figure.savefig(temporary, format="png", dpi=180, bbox_inches="tight")
    temporary.replace(path)


def plot_training(history, selected_epoch, colors=None):
    epochs = []
    training_ler = []
    validation_ler = []
    for row in history:
        epochs.append(row["epoch"])
        training_ler.append(row["training_ler"])
        validation_ler.append(row["validation_ler"])
    figure, axis = plt.subplots(figsize=(7, 4))
    if colors is None:
        colors = ["tab:blue", "tab:orange"]
    if len(colors) < 2:
        raise ValueError("Provide training and validation colors.")
    axis.plot(epochs, training_ler, "o-", color=colors[0], label="Training: exploratory")
    axis.plot(epochs, validation_ler, "o-", color=colors[1], label="Validation: greedy")
    axis.axvline(selected_epoch, color="gray", linestyle=":", label="Selected epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("LER per shot")
    axis.set_title("Training and validation use different data and policies")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    return figure


def plot_comparison(summary, title, colors=None):
    labels = []
    failure_rates = []
    failure_lower = []
    failure_upper = []
    convergence_rates = []
    convergence_lower = []
    convergence_upper = []
    work = []
    for row in summary:
        labels.append(row["schedule"].replace("_", " "))
        failure_rates.append(row["failure_rate"])
        failure_lower.append(max(0, row["failure_rate"] - row["failure_ci_low"]))
        failure_upper.append(max(0, row["failure_ci_high"] - row["failure_rate"]))
        convergence_rates.append(row["convergence_rate"])
        convergence_lower.append(max(0, row["convergence_rate"] - row["convergence_ci_low"]))
        convergence_upper.append(max(0, row["convergence_ci_high"] - row["convergence_rate"]))
        work.append(row["mean_total_sweeps"])
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(labels, failure_rates, color=colors, yerr=[failure_lower, failure_upper], capsize=3)
    axes[0].set_title("LER per shot: 95% Wilson intervals")
    axes[0].set_ylim(0, 1.05)
    axes[1].bar(labels, convergence_rates, color=colors, yerr=[convergence_lower, convergence_upper], capsize=3)
    axes[1].set_title("Syndrome convergence: 95% intervals")
    axes[1].set_ylim(0, 1.05)
    axes[2].bar(labels, work, color=colors)
    axes[2].set_title("Mean total component sweeps")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def summarize_training_seeds(all_summary):
    """Summarize model variability without treating shared shots as independent."""
    setting_keys = []
    for row in all_summary:
        key = (row["code_size"], row["error_probability"], row["schedule"])
        if key not in setting_keys:
            setting_keys.append(key)
    output = []
    for key in setting_keys:
        rates = []
        for row in all_summary:
            row_key = (row["code_size"], row["error_probability"], row["schedule"])
            if row_key == key:
                rates.append(row["failure_rate"])
        standard_deviation = None
        if len(rates) > 1:
            standard_deviation = float(np.std(rates, ddof=1))
        output.append({
            "code_size": key[0],
            "error_probability": key[1],
            "schedule": key[2],
            "training_runs": len(rates),
            "mean_ler": float(np.mean(rates)),
            "min_ler": float(np.min(rates)),
            "max_ler": float(np.max(rates)),
            "std_ler_across_training_runs": standard_deviation
        })
    return output


def compare_training_mixtures(mixed_results, single_results):
    """Compare policies trained on the same code but with different rate mixtures."""
    if len(mixed_results) != len(single_results) or not mixed_results:
        raise ValueError("Use the same test shots for both policies.")
    mixed_only = 0
    single_only = 0
    for mixed, single in zip(mixed_results, single_results):
        if mixed["shot"] != single["shot"]:
            raise ValueError("Test shot identifiers must agree.")
        if mixed["success"] and not single["success"]:
            mixed_only += 1
        if single["success"] and not mixed["success"]:
            single_only += 1
    shots = len(mixed_results)
    return {
        "shots": shots,
        "mixed_only_successes": mixed_only,
        "single_only_successes": single_only,
        "ler_difference_mixed_minus_single": (single_only - mixed_only) / shots
    }


def plot_rate_curves(summary, labels=None, title=None, colors=None):
    """One row per code, with one curve per schedule or training mixture."""
    codes = []
    for row in summary:
        if row["code_size"] not in codes:
            codes.append(row["code_size"])
    figure, axes = plt.subplots(len(codes), 3, figsize=(13, 3.6 * len(codes)),
                               squeeze=False, layout="constrained")
    metrics = ["failure_rate", "convergence_rate", "mean_total_sweeps"]
    titles = ["LER per shot", "Syndrome convergence", "Mean X + Z component sweeps"]
    if labels is None:
        labels = ["flooding", "fixed_serial", "random_serial", "q_mixed", "q_single"]
    if colors is None:
        colors = [f"C{i % 10}" for i in range(len(labels))]
    if len(colors) < len(labels):
        raise ValueError(f"Provide at least {len(labels)} schedule colors.")
    for index, code_size in enumerate(codes):
        for label, color in zip(labels, colors):
            points = []
            for row in summary:
                if row["code_size"] == code_size and row["schedule"] == label:
                    points.append(row)
            if not points:
                continue
            points.sort(key=lambda row: row["error_probability"])
            rates = []
            for point in points:
                rates.append(point["error_probability"])
            for column, metric in enumerate(metrics):
                values = []
                for point in points:
                    values.append(point[metric])
                axis = axes[index, column]
                axis.plot(rates, values, "o-", color=color, label=label.replace("_", " "))
                if label == "q_mixed":
                    for point in points:
                        if point["rate_exposure"] == "unseen_rate":
                            axis.scatter(point["error_probability"], point[metric],
                                         s=100, facecolors="none", edgecolors="black",
                                         linewidths=0.9, zorder=5)
        for column, axis in enumerate(axes[index]):
            axis.set_title(f"BB{code_size}  |  {titles[column]}")
            axis.set_xlabel("Physical error probability")
            axis.grid(alpha=0.25)
            if column < 2:
                axis.set_ylim(-0.02, 1.02)
        axes[index, 0].legend(fontsize=8)
    if title is None:
        title = "Part C  |  Circles mark rates withheld from mixed-policy development"
    figure.suptitle(title)
    return figure
