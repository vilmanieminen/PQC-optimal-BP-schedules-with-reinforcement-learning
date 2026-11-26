
import time
import numpy as np
import matplotlib.pyplot as plt




def wilson_interval(count, total):
    z = 1.96
    fraction = count / total
    denominator = 1 + z**2 / total
    centre = (fraction + z**2 / (2 * total)) / denominator
    radius = z * np.sqrt(
        fraction * (1 - fraction) / total + z**2 / (4 * total**2)
    ) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


def summarize_results(results, code_size, error_probability):
    summary = []

    for schedule in ['flooding', 'fixed_serial', 'random_serial']:
        shots = 0
        failures = 0
        converged_shots = 0
        converged_logical_failures = 0
        total_sweeps = 0

        for result in results:
            if result['schedule'] == schedule:
                shots += 1
                total_sweeps += result['sweeps']
                if not result['success']:
                    failures += 1
                if result['converged']:
                    converged_shots += 1
                    if not result['success']:
                        converged_logical_failures += 1

        failure_low, failure_high = wilson_interval(failures, shots)
        convergence_low, convergence_high = wilson_interval(converged_shots, shots)

        summary.append({
            'code_size': code_size,
            'error_probability': error_probability,
            'schedule': schedule,
            'shots': shots,
            'failures': failures,
            'nonconverged_shots': shots - converged_shots,
            'converged_logical_failures': converged_logical_failures,
            'failure_rate': failures / shots,
            'failure_ci_low': failure_low,
            'failure_ci_high': failure_high,
            'convergence_rate': converged_shots / shots,
            'convergence_ci_low': convergence_low,
            'convergence_ci_high': convergence_high,
            'mean_sweeps': total_sweeps / shots
        })

    return summary



# def plot_part_a(all_summary, code_sizes):
#     schedules = ['flooding', 'fixed_serial', 'random_serial']
#     labels = ['Flooding', 'Fixed serial', 'Random serial']
#     colours = ['tab:blue', 'tab:orange', 'tab:green']

#     figure, axes = plt.subplots(
#         len(code_sizes), 3,
#         figsize=(15, 4 * len(code_sizes)),
#         squeeze=False
#     )

#     for row_index, code_size in enumerate(code_sizes):
#         for schedule, label, colour in zip(schedules, labels, colours):
#             selected = []
#             for row in all_summary:
#                 if row['code_size'] == code_size and row['schedule'] == schedule:
#                     selected.append(row)
#             selected.sort(key=lambda row: row['error_probability'])

#             probabilities = []
#             failures = []
#             convergence = []
#             sweeps = []
#             failure_lower = []
#             failure_upper = []
#             convergence_lower = []
#             convergence_upper = []

#             for row in selected:
#                 probabilities.append(row['error_probability'])
#                 failures.append(row['failure_rate'])
#                 convergence.append(row['convergence_rate'])
#                 sweeps.append(row['mean_sweeps'])
#                 failure_lower.append(max(0, row['failure_rate'] - row['failure_ci_low']))
#                 failure_upper.append(max(0, row['failure_ci_high'] - row['failure_rate']))
#                 convergence_lower.append(max(0, row['convergence_rate'] - row['convergence_ci_low']))
#                 convergence_upper.append(max(0, row['convergence_ci_high'] - row['convergence_rate']))

#             axes[row_index, 0].errorbar(
#                 probabilities, failures,
#                 yerr=[failure_lower, failure_upper],
#                 fmt='o-', capsize=3, color=colour, label=label
#             )
#             axes[row_index, 1].errorbar(
#                 probabilities, convergence,
#                 yerr=[convergence_lower, convergence_upper],
#                 fmt='o-', capsize=3, color=colour, label=label
#             )
#             axes[row_index, 2].plot(
#                 probabilities, sweeps, 'o-', color=colour, label=label
#             )

#         titles = ['Decoder failure rate', 'Syndrome convergence rate', 'Mean sweeps']
#         for column, title in enumerate(titles):
#             axis = axes[row_index, column]
#             axis.set_title(f'BB{code_size}: {title}')
#             axis.set_xlabel('X-error probability')
#             axis.grid(alpha=0.25)
#             axis.legend(fontsize=8)
#         axes[row_index, 0].set_ylim(-0.03, 1.03)
#         axes[row_index, 1].set_ylim(-0.03, 1.03)
#         axes[row_index, 2].set_ylim(bottom=0)

#     figure.suptitle('Part A: independent X errors and perfect syndromes')
#     figure.tight_layout(rect=(0, 0, 1, 0.97))

#     return figure



def plot_part_a(all_summary, code_sizes, noise_model="x", colors=None):
    schedules = ['flooding', 'fixed_serial', 'random_serial']
    labels = ['Flooding', 'Fixed serial', 'Random serial']
    if colors is None:
        colors = ["tab:blue", "tab:orange", "tab:green"]
    if len(colors) < 3:
        raise ValueError("Provide three schedule colors.")

    figure, axes = plt.subplots(
        len(code_sizes), 3,
        figsize=(15, 4 * len(code_sizes)),
        squeeze=False
    )

    for row_index, code_size in enumerate(code_sizes):
        for schedule, label, colour in zip(schedules, labels, colors):
            selected = []
            for row in all_summary:
                if row['code_size'] == code_size and row['schedule'] == schedule:
                    selected.append(row)
            selected.sort(key=lambda row: row['error_probability'])

            probabilities = []
            failures = []
            convergence = []
            sweeps = []
            failure_lower = []
            failure_upper = []
            convergence_lower = []
            convergence_upper = []

            for row in selected:
                probabilities.append(row['error_probability'])
                failures.append(row['failure_rate'])
                convergence.append(row['convergence_rate'])
                sweeps.append(row["mean_total_sweeps"])
                failure_lower.append(max(0, row['failure_rate'] - row['failure_ci_low']))
                failure_upper.append(max(0, row['failure_ci_high'] - row['failure_rate']))
                convergence_lower.append(max(0, row['convergence_rate'] - row['convergence_ci_low']))
                convergence_upper.append(max(0, row['convergence_ci_high'] - row['convergence_rate']))

            axes[row_index, 0].errorbar(
                probabilities, failures,
                yerr=[failure_lower, failure_upper],
                fmt='o-', capsize=3, color=colour, label=label
            )
            axes[row_index, 1].errorbar(
                probabilities, convergence,
                yerr=[convergence_lower, convergence_upper],
                fmt='o-', capsize=3, color=colour, label=label
            )
            axes[row_index, 2].plot(
                probabilities, sweeps, 'o-', color=colour, label=label
            )

        #titles = ['Decoder failure rate', 'Syndrome convergence rate', 'Mean sweeps']
        
        titles = ["LER per shot", "Syndrome convergence rate", "Mean total component sweeps"]
        
        for column, title in enumerate(titles):
            axis = axes[row_index, column]
            axis.set_title(f'BB{code_size}: {title}')
            if noise_model == "depolarizing":
                axis.set_xlabel("Total depolarizing error probability")
            else:
                axis.set_xlabel("X-error probability")
            #axis.set_xlabel('X-error probability')
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
        axes[row_index, 0].set_ylim(-0.03, 1.03)
        axes[row_index, 1].set_ylim(-0.03, 1.03)
        axes[row_index, 2].set_ylim(bottom=0)

    #figure.suptitle('Part A: independent X errors and perfect syndromes')
    figure.suptitle( f"Part A: {noise_model} data noise and perfect syndromes")
    figure.tight_layout(rect=(0, 0, 1, 0.97))

    return figure




def load_part_a_setting(directory, code_size, probability):
    """Load the NPZ and JSON produced by the notebook's Part A saving cell."""
    import json
    from pathlib import Path

    directory = Path(directory)
    name = f'bb{code_size}_p_{probability}'
    with (directory / f'{name}.json').open(encoding='utf-8') as file:
        setting = json.load(file)
    with np.load(directory / f'{name}.npz', allow_pickle=False) as arrays:
        for key in ['H_X', 'H_Z', 'errors_x', 'errors_z', 'syndromes_x', 'syndromes_z']:
            setting[key] = arrays[key].copy()
    if setting['settings']['code_size'] != code_size or setting['settings']['error_probability'] != probability:
        raise ValueError('The saved settings do not match the requested setting.')
    return setting




# PART B


def summarize_part_b(success, converged, sweeps, seeds):
    """Summarize rows (seeds), columns (shots), and seed pairs."""
    number_of_seeds, shots = success.shape
    seed_summary = []
    shot_summary = []
    pair_summary = []

    for index, seed in enumerate(seeds):
        failures = int(np.sum(~success[index]))
        nonconverged = int(np.sum(~converged[index]))
        logical_failures = int(np.sum(converged[index] & ~success[index]))
        low, high = wilson_interval(failures, shots)
        seed_summary.append({
            'schedule_seed': seed, 'shots': shots, 'failures': failures,
            'failure_rate': failures / shots,
            'failure_ci_low': low, 'failure_ci_high': high,
            'nonconverged_shots': nonconverged,
            'converged_logical_failures': logical_failures,
            'convergence_rate': float(np.mean(converged[index])),
            'mean_total_sweeps': float(np.mean(sweeps[index]))
        })

    for shot in range(shots):
        successes = int(np.sum(success[:, shot]))
        if successes == number_of_seeds:
            category = 'all_succeeded'
        elif successes == 0:
            category = 'all_failed'
        else:
            category = 'mixed'
        shot_summary.append({
            'shot': shot, 'successful_seeds': successes,
            'success_fraction': successes / number_of_seeds,
            'category': category,
            'mean_total_sweeps': float(np.mean(sweeps[:, shot]))
        })

    for first in range(number_of_seeds):
        for second in range(first + 1, number_of_seeds):
            first_only = int(np.sum(success[first] & ~success[second]))
            second_only = int(np.sum(~success[first] & success[second]))
            pair_summary.append({
                'seed_a': seeds[first], 'seed_b': seeds[second],
                'a_succeeded_b_failed': first_only,
                'a_failed_b_succeeded': second_only,
                'disagreement_fraction': (first_only + second_only) / shots,
                'ler_a_minus_ler_b': (second_only - first_only) / shots
            })

    rates = [row['failure_rate'] for row in seed_summary]
    categories = [row['category'] for row in shot_summary]
    overview = {
        'shots': shots, 'number_of_seeds': number_of_seeds,
        'mean_ler': float(np.mean(rates)),
        'min_ler': min(rates), 'max_ler': max(rates),
        'ler_range': max(rates) - min(rates),
        'ler_std_across_seeds': float(np.std(rates, ddof=1)),
        'all_succeeded_shots': categories.count('all_succeeded'),
        'all_failed_shots': categories.count('all_failed'),
        'mixed_shots': categories.count('mixed'),
        'mixed_fraction': categories.count('mixed') / shots
    }
    return seed_summary, shot_summary, pair_summary, overview


def plot_part_b(part_b, colors=None):
    """Show LER, work, seed-sensitive shots, and individual outcomes."""
    from matplotlib.colors import ListedColormap

    if colors is None:
        colors = ["tab:blue", "tab:orange", "tab:green", "#B64D49", "#39845A"]
    if len(colors) < 5:
        raise ValueError("Provide three schedule colors plus failure and success colors.")
    flooding, fixed, random_serial, failure, success = colors[:5]

    seeds = part_b['settings']['schedule_seeds']
    summary = part_b['seed_summary']
    positions = np.arange(len(seeds))
    rates = np.array([row['failure_rate'] for row in summary])
    low = np.array([row['failure_ci_low'] for row in summary])
    high = np.array([row['failure_ci_high'] for row in summary])
    work = [row['mean_total_sweeps'] for row in summary]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].errorbar(positions, rates, yerr=np.maximum(0, [rates-low, high-rates]),
                      fmt='o', capsize=3, color=random_serial, label='Random serial, 95% Wilson interval')
    axes[0, 1].plot(positions, work, 'o-', color=random_serial, label='Random serial')

    for schedule, label, colour in [('flooding', 'Part A flooding', flooding),
                                    ('fixed_serial', 'Part A fixed serial', fixed)]:
        baseline = [row for row in part_b['part_a_results'] if row['schedule'] == schedule]
        if baseline:
            failure_rate = np.mean([not row['success'] for row in baseline])
            mean_work = np.mean([row['total_component_sweeps'] for row in baseline])
            axes[0, 0].axhline(failure_rate, color=colour, linestyle='--', label=label)
            axes[0, 1].axhline(mean_work, color=colour, linestyle='--', label=label)

    for axis in axes[0]:
        axis.set_xticks(positions, seeds, rotation=45)
        axis.set_xlabel('Schedule seed')
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0, 0].set_ylabel('LER per shot')
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 1].set_ylabel('Mean total component sweeps')
    axes[0, 1].set_ylim(bottom=0)

    successes = part_b['success_matrix'].sum(axis=0)
    axes[1, 0].hist(successes, bins=np.arange(len(seeds)+2)-0.5, rwidth=0.8, color=random_serial)
    axes[1, 0].set_xlabel('Number of tested seeds that succeeded')
    axes[1, 0].set_ylabel('Number of fixed error shots')
    axes[1, 0].set_xticks(np.arange(len(seeds)+1))

    picture = axes[1, 1].imshow(part_b['success_matrix'], aspect='auto',
                                interpolation='nearest', vmin=0, vmax=1,
                                cmap=ListedColormap([failure, success]))
    axes[1, 1].set_xlabel('Shot index (original order)')
    axes[1, 1].set_ylabel('Schedule seed')
    axes[1, 1].set_yticks(positions, seeds)
    colourbar = figure.colorbar(picture, ax=axes[1, 1], ticks=[0, 1])
    colourbar.ax.set_yticklabels(['Failure', 'Success'])
    settings = part_b['settings']
    figure.suptitle(f"Part B: BB{settings['code_size']}, p={settings['error_probability']}, "
                   f"{settings['noise']} noise, {settings['number_of_shots']} fixed shots")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return figure


def load_part_b_plot_data(directory):
    """Read only the saved values needed to redraw the Part B figure."""
    import csv
    import json
    from pathlib import Path

    directory = Path(directory)
    with (directory / "metadata.json").open(encoding="utf-8") as file:
        part_b = json.load(file)
    with (directory / "seed_summary.csv").open(newline="", encoding="utf-8") as file:
        part_b["seed_summary"] = []
        for saved in csv.DictReader(file):
            row = {}
            for key in ["failure_rate", "failure_ci_low", "failure_ci_high", "mean_total_sweeps"]:
                row[key] = float(saved[key])
            part_b["seed_summary"].append(row)
    with np.load(directory / "data.npz", allow_pickle=False) as arrays:
        part_b["success_matrix"] = arrays["success_matrix"]
    return part_b


def save_part_b(part_b, figure, output_directory):
    """Save the fixed dataset, all outcomes, summaries, and plot."""
    import csv
    import json
    import hashlib
    import platform
    from pathlib import Path

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    for key in ['seed_summary', 'shot_summary', 'pair_summary', 'results']:
        rows = part_b[key]
        temporary = output_directory / f'{key}.tmp'
        with temporary.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output_directory / f'{key}.csv')

    temporary = output_directory / 'data.tmp.npz'
    np.savez_compressed(temporary,
        H_X=part_b['H_X'], H_Z=part_b['H_Z'],
        errors_x=part_b['errors_x'], errors_z=part_b['errors_z'],
        syndromes_x=part_b['syndromes_x'], syndromes_z=part_b['syndromes_z'],
        success_matrix=part_b['success_matrix'],
        convergence_matrix=part_b['convergence_matrix'],
        sweep_matrix=part_b['sweep_matrix'],
        shot_ids=np.arange(part_b['settings']['number_of_shots']),
        schedule_seeds=part_b['settings']['schedule_seeds'])
    temporary.replace(output_directory / 'data.npz')

    hashes = {}
    for name in ['decoder.py', 'functions.py']:
        path = Path(__file__).with_name(name)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        'settings': part_b['settings'], 'overview': part_b['overview'],
        'part_a_results': part_b['part_a_results'],
        'elapsed_seconds': part_b['elapsed_seconds'],
        'python': platform.python_version(), 'numpy': np.__version__,
        'source_sha256': hashes,
        'matrix_axes': 'Rows are schedule seeds; columns are original shot indices',
        'intervals': 'Marginal 95% Wilson intervals per seed; repeated seeds share errors'
    }
    temporary = output_directory / 'metadata.tmp.json'
    with temporary.open('w', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2, allow_nan=False)
    temporary.replace(output_directory / 'metadata.json')
    temporary = output_directory / 'comparison.tmp.png'
    figure.savefig(temporary, dpi=180)
    temporary.replace(output_directory / 'comparison.png')
    return output_directory




