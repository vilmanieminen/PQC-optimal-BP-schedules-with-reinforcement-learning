"""Read and plot the saved A–E experiment outputs without running a decoder."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


BASELINES = ["flooding", "fixed_serial", "random_serial"]
NEURAL = ["mixed_full", "bb72_only", "mixed_local_only"]
LABELS = {
    "flooding": "Flooding", "fixed_serial": "Fixed serial", "random_serial": "Random serial",
    "q_mixed": "Mixed-rate Q-table", "q_single": "Single-rate Q-table",
    "mixed_full": "Mixed graphs, full features", "bb72_only": "BB72 only",
    "mixed_local_only": "Mixed graphs, local features", "max_adjacent_mismatch": "Adjacent mismatch"
}


def read_csv(path):
    """Preserve empty fields and convert numbers and booleans for plotting."""
    if path is None or not path.is_file():
        return []
    def value(text):
        if text in ("True", "False"):
            return text == "True"
        if text is None or text == "":
            return None
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return text
    with path.open(encoding="utf-8", newline="") as file:
        return [{key: value(text) for key, text in row.items()} for row in csv.DictReader(file)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latest_directory(parent, pattern, required_file):
    matches = [folder for folder in parent.glob(pattern) if (folder / required_file).is_file()]
    return max(matches, key=lambda folder: (folder / required_file).stat().st_mtime, default=None)


def locate_runs(results, mode, overrides):
    """Pick compatible recent runs by filename, with exact path overrides."""
    patterns = {
        "A": (f"part_a_{mode}_*", "summary.csv"),
        "B": (f"part_b_{mode}_*", "overview.csv"),
        "C": (f"part_c_mixed_{mode}_*", "manifest.json"),
        "D": (f"part_d_batch_{mode}_*", "batch_manifest.json"),
        "E": (f"part_e_{mode}_*", "all_summary.csv")
    }
    found = {}
    for part, (pattern, required) in patterns.items():
        if overrides.get(part):
            path = Path(overrides[part]).expanduser()
            if not (path / required).is_file():
                raise FileNotFoundError(f"Part {part} needs {required} in {path}")
        else:
            path = latest_directory(results, pattern, required)
        found[part] = path
    if found["E"] and not overrides.get("D"):
        # Keep the training plots tied to the checkpoint batch used in E.
        recorded = Path(read_json(found["E"] / "settings.json")["d_batch"])
        relocated = results / recorded.name
        for path in [recorded, relocated]:
            if (path / "batch_manifest.json").is_file():
                found["D"] = path
                break
    found["C_test"] = None
    if found["C"]:
        if overrides.get("C_test"):
            found["C_test"] = Path(overrides["C_test"]).expanduser()
            if not (found["C_test"] / "all_summary.csv").is_file():
                raise FileNotFoundError(f"No all_summary.csv in {found['C_test']}")
            if found["C_test"].resolve().parent != found["C"].resolve():
                raise ValueError("C_test must be inside the selected C training run.")
        else:
            found["C_test"] = latest_directory(found["C"], "test_*", "all_summary.csv")
    return found


def audit_runs(runs):
    """Report saved coverage. Counts refer to distinct code and probability settings."""
    definitions = {
        "A": ("summary.csv", "settings.json", "code_sizes", "rates"),
        "C": ("all_summary.csv", "config.json", "code_sizes", "test_probabilities"),
        "D": ("test/all_summary.csv", None, None, None),
        "E": ("all_summary.csv", "settings.json", "codes", "rates")
    }
    for part in "ABCDE":
        run = runs[part]
        if not run:
            print(f"{part}  No matching results.")
            continue
        if part == "B":
            rows = read_csv(run / "overview.csv")
            config = read_json(run / "settings.json")
            print(f"Part B: {len(rows)}/{len(config['code_sizes'])} code(s); {run}")
            continue
        summary_path, config_path, code_key, rate_key = definitions[part]
        data_dir = runs["C_test"] if part == "C" else run
        rows = read_csv(data_dir / summary_path) if data_dir else []
        actual = {(row["code_size"], row["error_probability"]) for row in rows}
        expected = None
        if config_path:
            config = read_json(run / config_path)
            expected = {(code, rate) for code in config[code_key] for rate in config[rate_key]}
        elif rows:
            manifest = read_json(run / "batch_manifest.json")
            config = read_json(run / manifest["seed_runs"][0]["folder"] / "settings.json")
            expected = {(code, rate) for code in config["code_sizes"] for rate in config["probabilities"]}
        coverage = f"{len(actual & expected)}/{len(expected)}" if expected else str(len(actual))
        print(f"{part}  {coverage} setting(s); {data_dir or run}")
        if expected and len(actual & expected) != len(expected):
            print("   Partial results. Plots will contain only settings already saved.")
        if part in ["D", "E"] and rows:
            learned = [row for row in rows if row["schedule"] in NEURAL]
            logged = sum(row.get("mean_reward") is not None for row in learned)
            print(f"   Frozen reward present in {logged}/{len(learned)} learned policy/seed settings.")
    if runs["D"] and runs["E"]:
        recorded = Path(read_json(runs["E"] / "settings.json")["d_batch"])
        if recorded.name != runs["D"].name:
            print("D and E use different D batches. Compare each against its own baselines.")


def make_panels(count, width=4.6, height=3.45):
    columns = min(count, 3)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows),
                                squeeze=False, layout="constrained")
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, list(axes.flat[:count])


def save_plot(figure, directory, name, formats=("png", "svg")):
    if figure is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        path = directory / f"{name}.{extension}"
        temporary = directory / f"{name}.tmp.{extension}"
        figure.savefig(temporary, dpi=240)
        temporary.replace(path)
    plt.show()
    plt.close(figure)


def select_codes(rows, codes):
    return sorted({row["code_size"] for row in rows if row["code_size"] in codes})


def rate_curves(rows, codes, schedules, palette, metric, ylabel, title, rate_limits,
                show_shot_intervals=False, mark_transfer=False):
    """Plot means and optionally single-policy Wilson bars or fitted-seed ranges."""
    rows = [row for row in rows if row.get(metric) is not None and
            row["schedule"] in schedules and rate_limits[0] <= row["error_probability"] <= rate_limits[1]]
    visible_codes = select_codes(rows, codes)
    if not visible_codes:
        return None
    figure, axes = make_panels(len(visible_codes))
    ci_prefix = {"failure_rate": "failure", "convergence_rate": "convergence"}.get(metric)
    for code, axis in zip(visible_codes, axes):
        for schedule in schedules:
            by_rate = defaultdict(list)
            for row in rows:
                if row["code_size"] == code and row["schedule"] == schedule:
                    by_rate[row["error_probability"]].append(row)
            if not by_rate:
                continue
            rates = sorted(by_rate)
            means = [np.mean([point[metric] for point in by_rate[p]]) for p in rates]
            color = palette[schedule]
            axis.plot(rates, means, "o-", color=color, markersize=4, label=LABELS[schedule])
            if any(len(points) > 1 for points in by_rate.values()):
                low = [min(point[metric] for point in by_rate[p]) for p in rates]
                high = [max(point[metric] for point in by_rate[p]) for p in rates]
                axis.fill_between(rates, low, high, color=color, alpha=0.15)
            elif show_shot_intervals and ci_prefix:
                low = [max(0, y - by_rate[p][0][ci_prefix + "_ci_low"]) for p, y in zip(rates, means)]
                high = [max(0, by_rate[p][0][ci_prefix + "_ci_high"] - y) for p, y in zip(rates, means)]
                axis.errorbar(rates, means, yerr=[low, high], fmt="none", capsize=2,
                              ecolor=color, alpha=0.55)
            if mark_transfer and schedule in ["mixed_full", "q_mixed"]:
                for p, y in zip(rates, means):
                    point = by_rate[p][0]
                    if point.get("rate_status") == "extrapolation":
                        axis.scatter(p, y, marker="^", s=49, facecolor="white", edgecolor=color, zorder=4)
                    elif point.get("rate_status") == "interpolation" or point.get("rate_exposure") == "unseen_rate":
                        axis.scatter(p, y, s=49, facecolor="white", edgecolor=color, zorder=4)
        unseen = mark_transfer and any(row.get("policy_graph_seen") is False
                                       for row in rows if row["code_size"] == code and
                                       row["schedule"] == "mixed_full")
        suffix = "  held out" if unseen else ""
        axis.set(title=f"BB{code}{suffix}", xlabel="Physical error probability", ylabel=ylabel)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        if ci_prefix:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.set_ylim(-0.025, 1.025)
        axis.grid(alpha=0.22)
        axis.legend(loc="best", fontsize=8)
    figure.suptitle(title)
    return figure


def failure_types(rows, probability, palette):
    points = [row for row in rows if row["error_probability"] == probability]
    codes = sorted({row["code_size"] for row in points})
    if not codes:
        return None
    figure, axes = make_panels(len(codes))
    for code, axis in zip(codes, axes):
        for index, schedule in enumerate(BASELINES):
            matches = [row for row in points if row["schedule"] == schedule and row["code_size"] == code]
            if not matches:
                continue
            row = matches[0]
            nonconverged = row["nonconverged_shots"] / row["shots"]
            logical = row["converged_logical_failures"] / row["shots"]
            axis.bar(index, nonconverged, color=palette[schedule], label=None)
            axis.bar(index, logical, bottom=nonconverged, color="white", hatch="///",
                     edgecolor=palette[schedule], label=None)
        axis.set(title=f"BB{code}", ylabel="Fraction of shots", ylim=(0, 1))
        axis.set_xticks(range(len(BASELINES)), [LABELS[name] for name in BASELINES], rotation=12)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.suptitle(f"Part A: Failed decoding at p={probability:.0%}\nSolid: syndrome mismatch   Hatched: converged logical failure")
    return figure


def seed_sensitivity(rows, colors):
    if not rows:
        return None
    rows = sorted(rows, key=lambda row: row["code_size"])
    figure, axis = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    bottom = np.zeros(len(rows))
    for field, color, label in zip(["all_failed_shots", "mixed_shots", "all_succeeded_shots"],
                                  colors, ["No seed succeeded", "Outcome depends on seed", "All seeds succeeded"]):
        values = [row[field] / row["shots"] for row in rows]
        axis.bar([f"BB{row['code_size']}" for row in rows], values, bottom=bottom, color=color, label=label)
        bottom += values
    axis.set(ylabel="Fraction of fixed shots", ylim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    rates = {row["error_probability"] for row in rows}
    setting = f" at p={next(iter(rates)):.0%}" if len(rates) == 1 else ""
    figure.suptitle("Part B: How often random order changes a shot outcome" + setting)
    return figure


def seed_detail(results_dir, code, palette, state_colors):
    matches = sorted(results_dir.glob(f"bb{code}_p*/seed_summary.csv"))
    if not matches:
        return None
    folder = matches[0].parent
    rows = read_csv(matches[0])
    by_shot = read_csv(folder / "shot_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained")
    positions = np.arange(len(rows))
    rates = np.array([row["failure_rate"] for row in rows])
    bounds = [[row["failure_ci_low"] for row in rows], [row["failure_ci_high"] for row in rows]]
    color = palette["random_serial"]
    axes[0].errorbar(positions, rates, yerr=np.maximum(0, [rates - bounds[0], bounds[1] - rates]),
                     fmt="o", capsize=3, color=color)
    axes[0].set(ylim=(0, 1), xlabel="Schedule seed", ylabel="LER per shot")
    axes[0].set_xticks(positions, [row["schedule_seed"] for row in rows], rotation=40)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    success_counts = [row["successful_seeds"] for row in by_shot]
    counts = np.bincount(success_counts, minlength=len(rows) + 1)
    colors = [state_colors[0]] + [state_colors[1]] * (len(rows) - 1) + [state_colors[2]]
    axes[1].bar(range(len(counts)), counts, color=colors)
    axes[1].set(xticks=range(len(counts)), xlabel="Number of seeds that succeeded", ylabel="Fixed shots")
    figure.suptitle(f"Part B: Schedule sensitivity on BB{code}")
    return figure


def paired_bounds(first_only, second_only, shots):
    """Conservative approximate 95% paired bounds from the discordant counts."""
    z = NormalDist().inv_cdf(1 - 0.05 / 4)
    def wilson(count):
        p = count / shots
        scale = 1 + z * z / shots
        center = (p + z * z / (2 * shots)) / scale
        half = z * np.sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots)) / scale
        return max(0, center - half), min(1, center + half)
    low_first, high_first = wilson(first_only)
    low_second, high_second = wilson(second_only)
    return low_second - high_first, high_second - low_first


def paired_curves(pairs, codes, comparator, color, title, rate_limits, show_intervals):
    pairs = [row for row in pairs if row["second_policy"] == comparator and
             rate_limits[0] <= row["error_probability"] <= rate_limits[1]]
    visible_codes = select_codes(pairs, codes)
    if not visible_codes:
        return None
    figure, axes = make_panels(len(visible_codes), height=3.2)
    for code, axis in zip(visible_codes, axes):
        groups = defaultdict(list)
        for row in pairs:
            if row["code_size"] == code:
                groups[row.get("training_seed")].append(row)
        for index, (seed, rows) in enumerate(sorted(groups.items(), key=lambda group: group[0] or 0)):
            rows.sort(key=lambda row: row["error_probability"])
            p = [row["error_probability"] for row in rows]
            difference = np.array([row["ler_difference_first_minus_second"] for row in rows])
            line = "-" if index == 0 else "--"
            axis.plot(p, 100 * difference, marker="o", markersize=4, linestyle=line,
                      color=color, label=f"Fit {seed}" if seed is not None else "Matched test shots")
            if show_intervals:
                bounds = [paired_bounds(row["first_only_successes"], row["second_only_successes"],
                                        row["shots"]) for row in rows]
                axis.fill_between(p, [100 * bound[0] for bound in bounds],
                                  [100 * bound[1] for bound in bounds], alpha=0.11, color=color)
        axis.axhline(0, color="0.5", linewidth=1)
        axis.set(title=f"BB{code}", xlabel="Physical error probability", ylabel="LER difference (pp)")
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle(title + "\nBelow zero favors the first policy")
    return figure


def q_pairs(c_test, summary):
    shots = {(row["code_size"], row["error_probability"]): row["shots"] for row in summary}
    pairs = []
    for row in read_csv(c_test / "all_paired.csv"):
        if row["training_kind"] == "mixed":
            pairs.append({
                **row, "second_policy": row["baseline"], "first_only_successes": row["q_only_successes"],
                "second_only_successes": row["baseline_only_successes"],
                "ler_difference_first_minus_second": row["ler_difference_q_minus_baseline"],
                "shots": shots[(row["code_size"], row["error_probability"])]
            })
    for row in read_csv(c_test / "bb72_mixed_vs_single.csv"):
        pairs.append({
            **row, "second_policy": "q_single", "first_only_successes": row["mixed_only_successes"],
            "second_only_successes": row["single_only_successes"],
            "ler_difference_first_minus_second": row["ler_difference_mixed_minus_single"]
        })
    return pairs


def q_histories(run, codes):
    histories = {}
    for model in read_json(run / "manifest.json"):
        code = model["code_size"]
        if code not in codes:
            continue
        folder = (run / model["model_path"].replace("\\", "/")).parent
        history = folder / "history.json"
        if history.is_file():
            name = f"BB{code}  {model['training_kind']}"
            histories[name] = [(None, model["selected_epoch"], read_json(history))]
    return histories


def neural_histories(batch):
    histories = {}
    for run in read_json(batch / "batch_manifest.json")["seed_runs"]:
        folder = batch / run["folder"]
        for policy in read_json(folder / "manifest.json"):
            model_path = folder / policy["path"].replace("\\", "/")
            history = read_csv(model_path.parent / "history.csv")
            name = LABELS[policy["name"]]
            histories.setdefault(name, []).append((run["seed"], policy["selected_epoch"], history))
    return histories


def learning_curves(histories, metric, colors, title):
    if metric == "reward":
        fields = [("mean_training_reward", "Exploratory training"), ("mean_validation_reward", "Greedy validation")]
        ylabel = "Mean episode reward per shot"
    else:
        fields = [("training_ler", "Exploratory training"), ("validation_ler", "Greedy validation")]
        ylabel = "LER per shot"
    if not histories or not any(row.get(field) is not None for models in histories.values()
                                for _, _, history in models for row in history for field, _ in fields):
        return None
    figure, axes = make_panels(len(histories))
    for (name, models), axis in zip(histories.items(), axes):
        epoch_numbers = set()
        drew_line = False
        for index, (seed, selected_epoch, history) in enumerate(models):
            style = "-" if index == 0 else "--"
            seed_label = f", fit {seed}" if seed is not None else ""
            epoch_numbers.update(row["epoch"] for row in history)
            for (key, split), color in zip(fields, colors):
                rows = [row for row in history if row.get(key) is not None]
                if not rows:
                    continue
                drew_line = True
                axis.plot([row["epoch"] for row in rows], [row[key] for row in rows],
                          marker="o", linestyle=style, color=color, label=split + seed_label)
                selected_row = next((row for row in rows if row["epoch"] == selected_epoch), None)
                if selected_row and split == "Greedy validation":
                    axis.scatter(selected_epoch, selected_row[key], s=85, marker="D",
                                 facecolor="white", edgecolor=color, zorder=4)
        axis.set(title=name, xlabel="Epoch", ylabel=ylabel)
        axis.set_xticks(sorted(epoch_numbers))
        if metric != "reward":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        if drew_line:
            axis.legend(fontsize=7)
        else:
            axis.text(0.5, 0.5, "Reward was not logged", ha="center", transform=axis.transAxes)
        axis.grid(alpha=0.23)
    figure.suptitle(title + "\nDiamond marks the validation-selected epoch when available")
    return figure


def q_test_rewards(c_test, summary):
    """Older C summaries omit the mean. Its per-shot files still contain rewards."""
    for row in summary:
        kind = {"q_mixed": "mixed", "q_single": "single"}.get(row["schedule"])
        if kind is None or row.get("mean_reward") is not None:
            continue
        rate_id = round(100 * row["error_probability"])
        folder = c_test / f"bb{row['code_size']}_p{rate_id:02d}"
        shots = read_csv(folder / f"q_{kind}_shots.csv")
        rewards = [shot["reward"] for shot in shots if shot.get("reward") is not None]
        if len(rewards) == row["shots"]:
            row["mean_reward"] = np.mean(rewards)


def transfer_conditions(rows, comparators, palette):
    rows = [row for row in rows if row["comparator"] in comparators]
    if not rows:
        return None
    figure, axes = make_panels(len(comparators), width=4.9, height=4)
    seeds = sorted({row["training_seed"] for row in rows})
    rate_types = ["familiar", "interpolation", "extrapolation"]
    groups = [(graph, rate) for graph in ["Seen graph", "Held-out graph"] for rate in rate_types]
    for comparator, axis in zip(comparators, axes):
        for index, seed in enumerate(seeds):
            data = {}
            for row in rows:
                if row["training_seed"] == seed and row["comparator"] == comparator:
                    graph = "Held-out graph" if row["transfer_group"].startswith("unseen") else "Seen graph"
                    data[(graph, row["rate_status"])] = row["mean_ler_difference"]
            offset = 0.2 * (index - (len(seeds) - 1) / 2)
            axis.scatter([i + offset for i, key in enumerate(groups) if key in data],
                         [100 * data[key] for key in groups if key in data],
                         color=palette[comparator], marker="o" if index == 0 else "D",
                         facecolors=palette[comparator] if index == 0 else "none",
                         label=f"Fit {seed}")
        axis.axhline(0, color="0.5", linewidth=1)
        axis.axvline(2.5, color="0.8", linewidth=1)
        axis.set_xticks(range(len(groups)), [rate for _, rate in groups], rotation=35)
        axis.set(title=f"vs {LABELS[comparator]}", ylabel="Mean LER difference (pp)")
        axis.text(1 / 4, 1.01, "Seen graph", transform=axis.transAxes, ha="center", fontsize=8)
        axis.text(3 / 4, 1.01, "Held-out graph", transform=axis.transAxes, ha="center", fontsize=8)
        axis.legend(fontsize=7)
        axis.grid(alpha=0.2, axis="y")
    figure.suptitle("Part E: Same test shots within each setting\nConditions average settings equally within each fit")
    return figure


def trace_example(e_run, palette, code=None, probability=None):
    rows = read_csv(e_run / "trace_index.csv")
    rows = [row for row in rows if row["first_different_action"] is not None and
            (code is None or row["code_size"] == code) and
            (probability is None or row["error_probability"] == probability)]
    if not rows:
        return None
    # Prefer a component with different outcomes, then use a fixed ordering.
    rows.sort(key=lambda row: (row["main_component_success"] == row["control_component_success"],
                               row["code_size"], row["error_probability"], row["shot"],
                               row["control"], row["component"]))
    row = rows[0]
    code = row["code_size"]
    p = row["error_probability"]
    component = row["component"]
    folder = e_run / f"bb{code}_p{round(p * 100):02d}"
    traces = read_json(folder / row["trace_file"])
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    for policy in ["mixed_full", row["control"]]:
        steps = traces[policy]["trace_" + component]
        if steps:
            axes[0].step(range(len(steps) + 1), [steps[0]["before"]] + [step["after"] for step in steps],
                         where="post", color=palette[policy], label=LABELS[policy])
    axes[0].axvline(row["first_different_action"], color="0.5", linestyle=":")
    axes[0].set(xlabel=f"{component.upper()} component variable updates", ylabel="Unsatisfied checks")
    axes[0].legend(fontsize=8)
    focus = ["adjacent_mismatch", "wider_mismatch", "belief_magnitude"]
    labels = ["Adjacent mismatch", "Wider input", "Scaled belief magnitude"]
    positions = np.arange(len(focus))
    axes[1].bar(positions - 0.16, [row["main_" + name] for name in focus], width=0.30,
                color=palette["mixed_full"])
    axes[1].bar(positions + 0.16, [row["control_" + name] for name in focus], width=0.30,
                color=palette[row["control"]])
    axes[1].set_xticks(positions, labels, rotation=19)
    axes[1].set(title="Chosen action at first divergence", ylim=(0, 1.05))
    figure.suptitle(f"Part E: One discordant shot  BB{code}, p={p:.0%}, shot {row['shot']}\n"
                    f"Full {'succeeded' if traces['mixed_full']['success'] else 'failed'}; "
                    f"control {'succeeded' if traces[row['control']]['success'] else 'failed'}")
    return figure


def graph_features(e_run, codes, colors):
    """Inspect the same saved Tanner graphs used by the transfer experiment."""
    values = []
    for code in codes:
        datasets = sorted(e_run.glob(f"bb{code}_p*/test_data.npz"))
        if not datasets:
            continue
        with np.load(datasets[0], allow_pickle=False) as data:
            for component, matrix in [("X", "H_Z"), ("Z", "H_X")]:
                H = data[matrix].astype(int)
                shared_checks = H.T @ H
                np.fill_diagonal(shared_checks, 0)
                cycle_counts = (shared_checks * (shared_checks - 1) // 2).sum(axis=1)
                neighboring_qubits = shared_checks > 0
                reachable_checks = neighboring_qubits.astype(int) @ H.T > 0
                wider_counts = (reachable_checks & (H.T == 0)).sum(axis=1)
                values.append((code, component, cycle_counts, wider_counts))
    if not values:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained")
    visible_codes = sorted({item[0] for item in values})
    for index, component in enumerate(["X", "Z"]):
        component_rows = {row[0]: row for row in values if row[1] == component}
        for metric, axis in enumerate(axes, start=2):
            samples = [component_rows[code][metric] for code in visible_codes]
            means = np.array([sample.mean() for sample in samples])
            low = [sample.min() for sample in samples]
            high = [sample.max() for sample in samples]
            x = np.arange(len(visible_codes)) + 0.18 * (index - 0.5)
            axis.errorbar(x, means, yerr=[means - low, high - means], fmt="o",
                          capsize=4, label=f"{component} decoding graph", color=colors[index])
            axis.set_xticks(range(len(visible_codes)), [f"BB{code}" for code in visible_codes])
            axis.set_ylim(bottom=-0.1)
            axis.grid(alpha=0.24, axis="y")
            axis.legend(fontsize=8)
    axes[0].set_ylabel("Length-four cycles per variable")
    axes[1].set_ylabel("Wider checks per variable")
    figure.suptitle("Part E: Graph features across BB codes\nPoints are means; bars span the variables")
    return figure


def replay_neural_rewards(d_run, e_run, part, code, rate):
    """Replay one previously saved test setting. Requires the reward-logging modules."""
    from neural_scheduler import evaluate_neural, prepare_datasets
    from rl_results import load_dataset, summarize_results
    from sweep_tools import load_batch

    if part == "E":
        if Path(read_json(e_run / "settings.json")["d_batch"]).name != d_run.name:
            raise ValueError("Select the original D batch used in this E run.")
        directory = e_run
    else:
        directory = d_run / "test"
    folder = directory / f"bb{code}_p{round(rate * 100):02d}"
    dataset = load_dataset(folder / "test_data.npz")
    if dataset["settings"]["error_probability"] != rate:
        raise ValueError("The requested rate does not match the saved test dataset.")
    prepared = prepare_datasets([dataset])[0]
    groups, settings, provenance = load_batch(d_run)
    if part == "E":
        stored = read_json(e_run / "settings.json")["checkpoint_provenance"]
        for seed in groups:
            for name in groups[seed]:
                if provenance[seed][name]["sha256"] != stored[str(seed)][name]["sha256"]:
                    raise ValueError("The selected checkpoint does not match E's saved hash.")
    saved = read_csv(folder / "results.csv")
    original = {(row["training_seed"], row["schedule"], row["shot"]): row for row in saved}
    outcomes = []
    for seed, models in groups.items():
        for name, model in models.items():
            results = evaluate_neural(prepared, model, settings[seed]["max_sweeps"])
            for row in results:
                reference = original.get((seed, name, row["shot"]))
                fields = ["success_x", "success_z", "converged_x", "converged_z", "sweeps_x", "sweeps_z"]
                if reference is None or any(row[key] != reference[key] for key in fields):
                    raise ValueError("Replayed component outcomes differ from the saved test results.")
            summary = summarize_results(results)[0]
            if "mean_reward" not in summary:
                raise ValueError("Install the reward-logging module updates and restart the kernel.")
            summary.update(schedule=name, training_seed=seed, code_size=code, error_probability=rate)
            outcomes.append(summary)
    return outcomes


def replay_q_validation(c_run, code, histories):
    """Recover validation reward using saved epoch checkpoints and exact validation shots."""
    from rl_model import evaluate_q_tables
    from rl_results import load_dataset, load_model

    files = sorted((c_run / f"bb{code}").glob("validation_p*.npz"))
    if not files:
        raise FileNotFoundError(f"No saved validation datasets for BB{code}.")
    datasets = [load_dataset(path) for path in files]
    for model in read_json(c_run / "manifest.json"):
        if model["code_size"] != code:
            continue
        name = f"BB{code}  {model['training_kind']}"
        folder = (c_run / model["model_path"].replace("\\", "/")).parent
        for _, _, rows in histories[name]:
            for row in rows:
                if row.get("mean_validation_reward") is not None:
                    continue
                checkpoint = folder / "checkpoints" / f"epoch_{row['epoch']}.npz"
                policy, metadata = load_model(checkpoint)
                settings = metadata["settings"]
                mean_rewards = []
                for dataset in datasets:
                    results = evaluate_q_tables(
                        dataset, policy, settings["max_sweeps"], include_baselines=False,
                        show_progress=False, step_cost=settings.get("step_cost", 0.01),
                        terminal_bonus=settings.get("terminal_bonus", 1.0)
                    )
                    mean_rewards.append(float(np.mean([row["reward"] for row in results])))
                row["mean_validation_reward"] = float(np.mean(mean_rewards))
    return histories
