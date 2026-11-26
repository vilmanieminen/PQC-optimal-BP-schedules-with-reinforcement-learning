"""Shared settings and paired evaluation for the expanded BB sweep."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from decoder import make_bb_code, run_single_setting
from rl_model import make_error_dataset
from rl_results import save_csv, save_dataset, save_json, save_sources, summarize_results
from neural_scheduler import compare_policies, evaluate_baselines, evaluate_neural, prepare_datasets
from transfer_study import (
    BASELINES, MAIN_PAIRS, exposure, load_d_run, read_json,
    save_disagreement_traces
)

CODES = [72, 90, 108, 144, 288]
FULL_RATES = [i / 100 for i in range(1, 21)]
TRAIN_RATES = [0.02, 0.06, 0.10]
CORE_RATES = [0.02, 0.04, 0.06, 0.08, 0.10]
HEURISTIC = "max_adjacent_mismatch"


def final_mode(mode):
    if mode not in ["smoke", "pilot", "final"]:
        raise ValueError("Choose smoke, pilot, or final.")


def gf2_rank(matrix):
    """Row elimination over the binary field."""
    rows = matrix.copy()
    rank = 0
    for column in range(rows.shape[1]):
        pivots = np.flatnonzero(rows[rank:, column])
        if not len(pivots):
            continue
        pivot = rank + pivots[0]
        rows[[rank, pivot]] = rows[[pivot, rank]]
        targets = rank + 1 + np.flatnonzero(rows[rank + 1:, column])
        rows[targets] ^= rows[rank]
        rank += 1
        if rank == len(rows):
            break
    return rank


def verify_codes():
    expected = {72: (12, 6), 90: (8, 10), 108: (8, 10), 144: (12, 12), 288: (12, 18)}
    report = []
    for n, (published_k, distance) in expected.items():
        H_X, H_Z = make_bb_code(n)
        for matrix in [H_X, H_Z]:
            if matrix.shape != (n // 2, n) or not np.isin(matrix, [0, 1]).all():
                raise ValueError(f"BB{n} matrix has an invalid shape or nonbinary entries.")
            if not np.all(matrix.sum(axis=0) == 3) or not np.all(matrix.sum(axis=1) == 6):
                raise ValueError(f"BB{n} check weights or variable degrees are wrong.")
        if np.any((H_X @ H_Z.T) % 2):
            raise ValueError(f"BB{n} violates CSS commutation.")
        rank_x = gf2_rank(H_X)
        rank_z = gf2_rank(H_Z)
        k = n - rank_x - rank_z
        if k != published_k:
            raise ValueError(f"BB{n} encodes {k} logical qubits instead of {published_k}.")
        report.append({"code_size": n, "rank_x": rank_x, "rank_z": rank_z,
                       "logical_qubits": k, "published_distance": distance,
                       "checks_per_matrix": n // 2, "check_weight": 6, "variable_degree": 3})
    return report


def resume_directory(directory, settings, extra_files=()):
    """Reject configuration drift when reusing a named sweep directory."""
    directory = Path(directory)
    path = directory / "settings.json"
    if path.is_file():
        if read_json(path) != settings:
            raise ValueError(f"Settings differ from {path}. Use a new run_tag to start a new run.")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        save_sources(directory / "source", extra_files=extra_files)
        save_json(settings, path)
    return directory


def a_setting(directory, code_size, probability, shots, cap, error_seed, schedule_seed):
    """Commit each A setting only after its data arrays are saved."""
    stem = f"bb{code_size}_p_{probability}"
    meta_path = directory / (stem + ".json")
    data_path = directory / (stem + ".npz")
    if meta_path.is_file() and data_path.is_file():
        saved = read_json(meta_path)
        if "summary" in saved:
            return saved["summary"]
    result = run_single_setting(code_size=code_size, error_probability=probability,
                                number_of_shots=shots, max_sweeps=cap, error_seed=error_seed,
                                schedule_seed=schedule_seed, noise_model="depolarizing",
                                show_progress=False)
    save_dataset(result, data_path)
    save_json({
        "settings": result["settings"], "results": result["results"], "summary": result["summary"],
        "elapsed_seconds": result["elapsed_seconds"]
    }, meta_path)
    return result["summary"]


def evaluate_a(code_size, probability, *, directory, shots, cap, error_namespace, schedule_seed):
    error_seed = error_namespace + 1000 * code_size + round(probability * 100)
    return a_setting(directory, code_size, probability, shots, cap, error_seed, schedule_seed), [], []


def find_a_run(root, mode, codes, probability, chosen=None):
    if chosen is None:
        candidates = sorted(Path(root).glob(f"part_a_{mode}_*"),
                            key=lambda path: path.stat().st_mtime, reverse=True)
    else:
        candidates = [Path(chosen)]
    for directory in candidates:
        paths = [directory / f"bb{code}_p_{probability}{suffix}"
                 for code in codes for suffix in [".json", ".npz"]]
        if all(path.is_file() for path in paths):
            return directory
    raise FileNotFoundError(f"Run A in {mode} mode through p={probability:.2f}, or set chosen_a_run.")


def find_d_batch(root, mode, chosen=None):
    candidates = [Path(chosen)] if chosen is not None else sorted(
        Path(root).glob(f"part_d_batch_{mode}_*"), reverse=True
    )
    for directory in candidates:
        path = directory / "batch_manifest.json"
        if path.is_file():
            manifest = read_json(path)
            if manifest.get("complete") and len(manifest["seed_runs"]) >= 2:
                return directory
    raise FileNotFoundError(f"Run D in {mode} mode to train both seeds, or set chosen_d_batch.")


def load_batch(batch):
    model_groups = {}
    metadata_groups = {}
    settings_groups = {}
    for reference in read_json(batch / "batch_manifest.json")["seed_runs"]:
        seed = reference["seed"]
        if seed in model_groups:
            raise ValueError("Duplicate Part D training seed.")
        models, settings, metadata = load_d_run(batch / reference["folder"])
        if settings["training_seed"] != seed:
            raise ValueError("Part D seed does not match the batch manifest.")
        model_groups[seed] = models
        settings_groups[seed] = settings
        metadata_groups[seed] = metadata
    caps = {settings["max_sweeps"] for settings in settings_groups.values()}
    schedules = {settings["schedule_seed"] for settings in settings_groups.values()}
    if len(caps) != 1 or len(schedules) != 1:
        raise ValueError("Part D runs must use the same sweep cap and baseline schedule seed.")
    return model_groups, settings_groups, metadata_groups


def mismatch_policy():
    """Implement the adjacent-mismatch rule exactly with fixed feature weights."""
    def scorer():
        return {"W1": np.array([[1], [0], [0]], dtype=np.float32),
                "b1": np.zeros(1, dtype=np.float32), "W2": np.ones((1, 1), dtype=np.float32),
                "b2": np.zeros(1, dtype=np.float32)}
    return {"x": scorer(), "z": scorer(), "use_wider": False}


def evaluate_seeded_setting(directory, code_size, probability, shots, error_seed, schedule_seed,
                            cap, model_groups, metadata_groups, record_traces=False,
                            use_heuristic=True):
    """Reuse one test dataset and baseline run across all training seeds."""
    completion = directory / "complete.json"
    if completion.is_file():
        saved = read_json(completion)
        return saved["summary"], saved["paired"], saved["traces"]

    dataset = make_error_dataset(code_size, probability, shots, error_seed)
    prepared = prepare_datasets([dataset])[0]
    save_dataset(dataset, directory / "test_data.npz")
    raw = evaluate_baselines(dataset, max_sweeps=cap, schedule_seed=schedule_seed)
    common_outcomes = {}
    for name in BASELINES:
        common_outcomes[name] = [row for row in raw if row["schedule"] == name]
    if use_heuristic:
        rows = evaluate_neural(prepared, mismatch_policy(), cap)
        for row in rows:
            row["schedule"] = HEURISTIC
        raw.extend(rows)
        common_outcomes[HEURISTIC] = rows
    shared = summarize_results(raw)
    all_pairs = []
    traces = []
    summary = []
    all_raw = []
    first_seed = next(iter(model_groups))
    main_meta = metadata_groups[first_seed]["mixed_full"]["metadata"]
    group = exposure(main_meta, code_size, probability)
    common = {"code_size": code_size, "error_probability": probability,
              "transfer_group": group["transfer_group"], "rate_status": group["rate_status"]}
    for row in shared:
        row.update(common)
        row["training_seed"] = None
        summary.append(row)
    for row in raw:
        row["training_seed"] = None
        all_raw.append(row)

    for seed, models in model_groups.items():
        outcomes = common_outcomes.copy()
        for name, model in models.items():
            rows = evaluate_neural(prepared, model, cap)
            for row in rows:
                row.update(schedule=name, training_seed=seed)
            outcome = summarize_results(rows)[0]
            outcome.update(common)
            outcome["training_seed"] = seed
            outcome["policy_graph_seen"] = exposure(
                metadata_groups[seed][name]["metadata"], code_size, probability
            )["graph_seen"]
            summary.append(outcome)
            outcomes[name] = rows
            all_raw.extend(rows)
        pairs = list(MAIN_PAIRS)
        if use_heuristic:
            pairs.append(("mixed_full", HEURISTIC))
        for first, second in pairs:
            row = compare_policies(outcomes[first], outcomes[second], first, second)
            row.update(common)
            row["training_seed"] = seed
            all_pairs.append(row)
        if record_traces and seed == first_seed:
            traces = save_disagreement_traces(directory, outcomes, prepared, models, cap)
            for row in traces:
                row.update(common)
                row["training_seed"] = seed

    save_csv(all_raw, directory / "results.csv")
    save_csv(summary, directory / "summary.csv")
    save_csv(all_pairs, directory / "paired.csv")
    save_csv(traces, directory / "trace_index.csv")
    save_json({"summary": summary, "paired": all_pairs, "traces": traces}, completion)
    return summary, all_pairs, traces


def evaluate_e(code_size, probability, *, directory, shots, seed_namespace, schedule_seed,
               cap, model_groups, provenance, trace_codes, trace_rates):
    rate_id = round(probability * 100)
    error_seed = seed_namespace + 1000 * code_size + rate_id
    folder = directory / f"bb{code_size}_p{rate_id:02d}"
    return evaluate_seeded_setting(
        folder, code_size, probability, shots, error_seed, schedule_seed,
        cap, model_groups, provenance, record_traces=code_size in trace_codes and probability in trace_rates
    )


def mean_over_seeds(rows, metrics, keys):
    """Make descriptive seed averages for plots without pooling physical shots."""
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, []).append(row)
    averaged = []
    for items in grouped.values():
        point = items[0].copy()
        point["training_seed"] = None
        point["fitted_seeds"] = 0 if items[0]["training_seed"] is None else len(items)
        if len(items) > 1:
            for field in ["failures", "nonconverged_shots", "converged_logical_failures",
                          "failure_ci_low", "failure_ci_high", "convergence_ci_low", "convergence_ci_high"]:
                point.pop(field, None)
        for metric in metrics:
            values = [row[metric] for row in items]
            point[metric] = float(np.mean(values))
            point[metric + "_min"] = float(min(values))
            point[metric + "_max"] = float(max(values))
        averaged.append(point)
    return averaged


def summarize_seeded_groups(pairs):
    """Give equally weighted setting differences within each transfer condition."""
    groups = {}
    for row in pairs:
        key = (row["training_seed"], row["second_policy"], row["transfer_group"], row["rate_status"])
        groups.setdefault(key, []).append(row["ler_difference_first_minus_second"])
    summary = []
    for (seed, comparator, group, rate_status), differences in sorted(groups.items()):
        summary.append({
            "training_seed": seed, "comparator": comparator, "transfer_group": group,
            "rate_status": rate_status, "settings": len(differences),
            "main_lower_ler": sum(value < 0 for value in differences),
            "equal_ler": sum(value == 0 for value in differences),
            "main_higher_ler": sum(value > 0 for value in differences),
            "mean_ler_difference": float(np.mean(differences))
        })
    return summary


def timed_setting(evaluator, code, probability):
    started = perf_counter()
    result = evaluator(code, probability)
    return code, probability, perf_counter() - started, result


def completed_settings(settings, evaluator, workers):
    if workers == 1:
        for code, probability in settings:
            yield timed_setting(evaluator, code, probability)
        return

    # Only top-level module functions go to spawned workers, so notebooks can
    # use the same code on Windows and Linux.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(timed_setting, evaluator, code, probability)
                   for code, probability in settings]
        try:
            for future in as_completed(futures):
                yield future.result()
        finally:
            for future in futures:
                future.cancel()


def setting_timing(directory, codes, rates, evaluator, callback=None, workers=1, first_rate=None):
    """Evaluate likely expensive points first and save progress by setting."""
    if workers < 1:
        raise ValueError("Use at least one worker.")
    all_summary = []
    all_pairs = []
    all_traces = []
    timing = []
    settings = []
    for code in codes:
        for p in rates:
            settings.append((code, p))
    priority = [(288, 0.20), (288, 0.10)]
    if first_rate in rates:
        priority.extend((code, first_rate) for code in codes if (code, first_rate) not in priority)
    first = [key for key in priority if key in settings]
    ordered = first + [key for key in settings if key not in first]
    print(f"Queued {len(ordered)} settings on {workers} worker(s).", flush=True)
    completed = completed_settings(ordered, evaluator, workers)
    for index, (code, p, seconds, (summary, pairs, traces)) in enumerate(completed, start=1):
        all_summary.extend(summary)
        all_pairs.extend(pairs)
        all_traces.extend(traces)
        timing.append({"code_size": code, "error_probability": p, "seconds_this_execution": seconds})
        save_csv(timing, directory / "timing_latest_pass.csv")
        if callback is not None:
            callback(all_summary, all_pairs, all_traces)
        print(f"{index}/{len(ordered)} | BB{code}, p={p:.2f} | {seconds:.1f} s", flush=True)
    ordered = lambda row: (row["code_size"], row["error_probability"])
    return sorted(all_summary, key=ordered), sorted(all_pairs, key=ordered), sorted(all_traces, key=ordered)
