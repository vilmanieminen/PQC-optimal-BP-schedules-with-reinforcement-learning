"""A small NumPy DQN for each binary BP component.

The X network shares weights across the Z-check graphs of different codes.
The Z network shares weights across their X-check graphs.
"""
from pathlib import Path
from functools import partial
import json

import numpy as np

from decoder import initialize_messages, check_success
from rl_model import find_neighbors, update_selected_variable, evaluate_q_tables
from rl_results import summarize_results

FEATURES = ["adjacent_mismatch", "belief_magnitude", "wider_mismatch"]


def prepare_graph(H):
    """Precompute immediate checks and checks one extra qubit hop away."""
    number_of_checks, number_of_qubits = H.shape
    checks_by_qubit = find_neighbors(H)
    qubits_by_check = []
    for check in range(number_of_checks):
        qubits_by_check.append(np.flatnonzero(H[check]).tolist())

    adjacent = np.zeros((number_of_qubits, number_of_checks), dtype=np.float32)
    wider = np.zeros_like(adjacent)
    for qubit in range(number_of_qubits):
        near_checks = checks_by_qubit[qubit]
        if near_checks:
            adjacent[qubit, near_checks] = 1 / len(near_checks)
        far_checks = set()
        for check in near_checks:
            for neighbor in qubits_by_check[check]:
                far_checks.update(checks_by_qubit[neighbor])
        far_checks.difference_update(near_checks)
        if far_checks:
            wider[qubit, sorted(far_checks)] = 1 / len(far_checks)

    return {
        "H": H, "checks_by_qubit": checks_by_qubit,
        "qubits_by_check": qubits_by_check, "adjacent": adjacent, "wider": wider
    }


def candidate_features(graph, mismatch, beliefs, use_wider):
    """Each row describes one qubit. The feature count is fixed across codes."""
    features = np.empty((len(beliefs), len(FEATURES)), dtype=np.float32)
    features[:, 0] = graph["adjacent"] @ mismatch
    magnitude = np.abs(beliefs)
    features[:, 1] = magnitude / (1 + magnitude)
    features[:, 2] = 0
    if use_wider:
        features[:, 2] = graph["wider"] @ mismatch
    return features


def make_network(width, rng):
    """Three inputs, one ReLU hidden layer and one scalar output."""
    return {
        "W1": rng.normal(0, np.sqrt(2 / len(FEATURES)), (len(FEATURES), width)).astype(np.float32),
        "b1": np.zeros(width, dtype=np.float32),
        "W2": rng.normal(0, 0.2 / np.sqrt(width), (width, 1)).astype(np.float32),
        "b2": np.zeros(1, dtype=np.float32)
    }


def copy_network(network):
    copied = {}
    for name, values in network.items():
        copied[name] = values.copy()
    return copied


def network_scores(network, features):
    hidden = np.maximum(features @ network["W1"] + network["b1"], 0)
    return (hidden @ network["W2"] + network["b2"])[..., 0]


def make_replay_buffer(capacity, max_actions):
    """Store a circular buffer of transitions. Unavailable actions are masked."""
    return {
        "features": np.zeros((capacity, len(FEATURES)), dtype=np.float32),
        "rewards": np.zeros(capacity, dtype=np.float32),
        "next_features": np.zeros((capacity, max_actions, len(FEATURES)), dtype=np.float32),
        "next_available": np.zeros((capacity, max_actions), dtype=bool),
        "size": 0, "position": 0
    }


def save_transition(replay, features, reward, next_features):
    index = replay["position"]
    capacity = len(replay["rewards"])
    if len(next_features) > replay["next_available"].shape[1]:
        raise ValueError("Replay buffer has too few action slots for this graph.")
    replay["features"][index] = features
    replay["rewards"][index] = reward
    replay["next_features"][index] = 0
    replay["next_available"][index] = False
    replay["next_features"][index, :len(next_features)] = next_features
    replay["next_available"][index, :len(next_features)] = True
    replay["size"] = min(replay["size"] + 1, capacity)
    replay["position"] = (index + 1) % capacity


def q_targets(next_scores, next_available, rewards, discount):
    """Terminal rows have no next action, so their target is just reward."""
    masked_scores = np.where(next_available, next_scores, -np.inf)
    continuation = np.max(masked_scores, axis=1)
    terminal = ~np.any(next_available, axis=1)
    continuation[terminal] = 0
    return rewards + discount * continuation


def learn_batch(network, target_network, replay, batch_size, discount, learning_rate, rng):
    """One gradient step on the mean Huber loss for sampled experiences."""
    indices = rng.integers(0, replay["size"], size=batch_size)
    current = replay["features"][indices]
    next_features = replay["next_features"][indices]
    next_scores = network_scores(target_network, next_features)
    targets = q_targets(
        next_scores, replay["next_available"][indices],
        replay["rewards"][indices], discount
    )

    hidden = np.maximum(current @ network["W1"] + network["b1"], 0)
    prediction = (hidden @ network["W2"] + network["b2"])[:, 0]
    error = prediction - targets
    # Huber's gradient is linear near zero and clipped for large errors.
    slope = np.clip(error, -1, 1)[:, None] / batch_size
    hidden_slope = (slope @ network["W2"].T) * (hidden > 0)
    network["W2"] -= learning_rate * (hidden.T @ slope)
    network["b2"] -= learning_rate * slope.sum(axis=0)
    network["W1"] -= learning_rate * (current.T @ hidden_slope)
    network["b1"] -= learning_rate * hidden_slope.sum(axis=0)

    absolute_error = np.abs(error)
    loss = np.where(absolute_error <= 1, 0.5 * error**2, absolute_error - 0.5)
    return float(np.mean(loss))


def decode_neural_component(
    graph, syndrome, component_probability, network, use_wider, max_sweeps,
    epsilon=0, rng=None, replay=None, step_cost=0.01,
    terminal_bonus=1.0, record_trace=False, terminal_success=None
):
    """Run one component episode with optional end-of-training feedback."""
    if terminal_success is not None and replay is None:
        raise ValueError("Logical reward feedback is available only for training replay.")
    H = graph["H"]
    number_of_qubits = H.shape[1]
    prior, variable_messages, check_messages = initialize_messages(H, component_probability)
    beliefs = np.full(number_of_qubits, prior)
    estimate = np.full(number_of_qubits, int(prior < 0), dtype=int)
    mismatch = ((syndrome + H @ estimate) % 2).astype(np.float32)
    trace = []
    if not np.any(mismatch):
        return estimate, True, 0, trace

    features = candidate_features(graph, mismatch, beliefs, use_wider)
    for sweep in range(1, max_sweeps + 1):
        available = np.ones(number_of_qubits, dtype=bool)
        for position in range(number_of_qubits):
            candidates = np.flatnonzero(available)
            if epsilon > 0 and rng.random() < epsilon:
                qubit = int(rng.choice(candidates))
            else:
                scores = network_scores(network, features[candidates])
                qubit = int(candidates[np.argmax(scores)])

            old_features = features[qubit].copy()
            old_bit = estimate[qubit]
            before = int(mismatch.sum())
            beliefs[qubit] = update_selected_variable(
                H=H, syndrome=syndrome, prior=prior,
                variable_messages=variable_messages, check_messages=check_messages,
                estimate=estimate, qubit=qubit, checks_by_qubit=graph["checks_by_qubit"],
                qubits_by_check=graph["qubits_by_check"]
            )
            attached_checks = graph["checks_by_qubit"][qubit]
            if estimate[qubit] != old_bit:
                mismatch[attached_checks] = 1 - mismatch[attached_checks]
                features = candidate_features(graph, mismatch, beliefs, use_wider)
            else:
                magnitude = abs(beliefs[qubit])
                features[qubit, 1] = magnitude / (1 + magnitude)

            after = int(mismatch.sum())
            available[qubit] = False
            sweep_ended = position == number_of_qubits - 1
            converged = sweep_ended and after == 0
            terminal = converged or (sweep_ended and sweep == max_sweeps)

            reward = (before - after) / max(1, len(attached_checks))
            reward -= step_cost / number_of_qubits
            bonus_earned = converged
            if converged and terminal_success is not None:
                # The action is already taken. Use ground truth only for this reward.
                bonus_earned = terminal_success(estimate=estimate)
            if bonus_earned:
                reward += terminal_bonus
            if replay is not None:
                if terminal:
                    next_features = features[:0]
                elif sweep_ended:
                    next_features = features
                else:
                    next_features = features[available]
                save_transition(replay, old_features, reward, next_features)

            if record_trace:
                trace.append({
                    "sweep": sweep, "qubit": qubit, "before": before, "after": after,
                    "adjacent_mismatch": float(old_features[0]),
                    "belief_magnitude": float(old_features[1]),
                    "wider_mismatch": float(old_features[2]), "reward": reward,
                    "terminal": bool(terminal), "terminal_bonus_earned": bool(bonus_earned)
                })
            if terminal:
                return estimate, bool(converged), sweep, trace
    raise ValueError("max_sweeps must be positive.")


def prepare_datasets(datasets):
    prepared = []
    for dataset in datasets:
        graphs = {
            "x": prepare_graph(dataset["H_Z"]),
            "z": prepare_graph(dataset["H_X"])
        }
        prepared.append((dataset, graphs))
    return prepared


def decode_neural_shot(prepared, shot, model, max_sweeps, epsilon=0,
                       rng=None, replay=None, record_trace=False, reward_mode="syndrome"):
    """Score both component estimates once they have been decoded."""
    if reward_mode not in ["syndrome", "logical"]:
        raise ValueError("Choose the syndrome or logical reward.")
    if reward_mode == "logical" and replay is None:
        raise ValueError("Use the logical bonus only while collecting training replay.")
    dataset, graphs = prepared
    probability = 2 * dataset["settings"]["error_probability"] / 3
    outcomes = {}
    for component, syndrome_key, stabilizer_key in [
        ("x", "syndromes_z", "H_X"), ("z", "syndromes_x", "H_Z")
    ]:
        buffer = None
        terminal_success = None
        if replay is not None:
            buffer = replay[component]
            if reward_mode == "logical":
                terminal_success = partial(
                    check_success, error=dataset["errors_" + component][shot],
                    stabilizers=dataset[stabilizer_key]
                )
        estimate, converged, sweeps, trace = decode_neural_component(
            graph=graphs[component], syndrome=dataset[syndrome_key][shot],
            component_probability=probability, network=model[component],
            use_wider=model["use_wider"], max_sweeps=max_sweeps,
            epsilon=epsilon, rng=rng, replay=buffer, record_trace=record_trace,
            terminal_success=terminal_success
        )
        success = check_success(dataset["errors_" + component][shot], estimate,
                                dataset[stabilizer_key])
        outcomes[component] = {
            "success": success, "converged": converged, "sweeps": sweeps, "trace": trace
        }

    x = outcomes["x"]
    z = outcomes["z"]
    total_sweeps = x["sweeps"] + z["sweeps"]
    result = {
        "shot": shot, "schedule": "neural",
        "success": bool(x["success"] and z["success"]),
        "converged": bool(x["converged"] and z["converged"]),
        "success_x": bool(x["success"]), "success_z": bool(z["success"]),
        "converged_x": x["converged"], "converged_z": z["converged"],
        "sweeps_x": x["sweeps"], "sweeps_z": z["sweeps"],
        "sweeps": max(x["sweeps"], z["sweeps"]),
        "total_component_sweeps": total_sweeps,
        "variable_updates": dataset["H_X"].shape[1] * total_sweeps
    }
    if record_trace:
        result["trace_x"] = x["trace"]
        result["trace_z"] = z["trace"]
    return result


def evaluate_neural(prepared, model, max_sweeps):
    shots = prepared[0]["settings"]["number_of_shots"]
    results = []
    for shot in range(shots):
        results.append(decode_neural_shot(prepared, shot, model, max_sweeps))
    return results


def evaluate_baselines(dataset, max_sweeps, schedule_seed):
    # The baseline-only path uses the matrices to validate the dataset.
    reference = {"H_X": dataset["H_X"], "H_Z": dataset["H_Z"]}
    return evaluate_q_tables(
        dataset=dataset, model=reference, max_sweeps=max_sweeps,
        include_baselines=True, include_learned=False, schedule_seed=schedule_seed,
        show_progress=False
    )


def train_neural(
    training_data, validation_data, use_wider, checkpoint_directory,
    epochs=2, max_sweeps=50, width=16, training_seed=5001,
    epsilon_start=0.8, epsilon_end=0.05, learning_rate=0.01, discount=0.95,
    batch_size=64, replay_capacity=6000, updates_per_shot=2, target_sync=40, reward_mode="syndrome"
):
    """Collect component experiences, then train each scorer in small batches."""
    if reward_mode not in ["syndrome", "logical"]:
        raise ValueError("Choose the syndrome or logical reward.")
    if not training_data or not validation_data:
        raise ValueError("Supply training and validation datasets.")
    if min(epochs, max_sweeps, width, batch_size, replay_capacity, updates_per_shot,
           target_sync) < 1:
        raise ValueError("Training budgets must be positive.")
    train_seeds = {data["settings"]["error_seed"] for data in training_data}
    for data in validation_data:
        if data["settings"]["error_seed"] in train_seeds:
            raise ValueError("Training and validation must use independent error seeds.")

    prepared_training = prepare_datasets(training_data)
    prepared_validation = prepare_datasets(validation_data)
    train_settings = []
    val_settings = []
    shot_ids = []
    largest_code = 0
    for index, dataset in enumerate(training_data):
        settings = dataset["settings"]
        train_settings.append(settings)
        largest_code = max(largest_code, settings["code_size"])
        for shot in range(settings["number_of_shots"]):
            shot_ids.append((index, shot))
    for dataset in validation_data:
        val_settings.append(dataset["settings"])

    rng = np.random.default_rng(training_seed)
    # Initialize and update two independent networks and replay buffers.
    model = {"x": make_network(width, rng), "z": make_network(width, rng),
             "use_wider": bool(use_wider)}
    target = {}
    replay = {}
    gradient_steps = {}
    for component in ["x", "z"]:
        target[component] = copy_network(model[component])
        replay[component] = make_replay_buffer(replay_capacity, largest_code)
        gradient_steps[component] = 0

    bonus_condition = "terminal syndrome convergence"
    if reward_mode == "logical":
        bonus_condition = "terminal component stabilizer equivalence"
    settings = {
        "training_data": train_settings, "validation_data": val_settings,
        "use_wider": bool(use_wider), "epochs": epochs, "max_sweeps": max_sweeps,
        "width": width, "training_seed": training_seed, "features": FEATURES,
        "learning_rate": learning_rate, "discount": discount, "batch_size": batch_size,
        "replay_capacity": replay_capacity, "updates_per_shot": updates_per_shot,
        "target_sync": target_sync, "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
        "optimizer": "Batched SGD with Huber loss and a lagged target network",
        "selection": "Mean BB72 validation LER across rates, then mean total sweeps",
        "stopping": "Initial check, then after a complete sweep",
        "reward_mode": reward_mode,
        "reward": "Mismatch decrease / degree - 0.01/n + 1 for " + bonus_condition,
        "ties": "Lowest available qubit index", "component_sharing": False
    }
    history = []
    best_key = (float("inf"), float("inf"))
    selected = None
    for epoch in range(1, epochs + 1):
        training_results = []
        total_loss = 0.
        number_of_batches = 0
        for position, index in enumerate(rng.permutation(len(shot_ids))):
            dataset_index, shot = shot_ids[index]
            progress = ((epoch - 1) * len(shot_ids) + position) / max(1, epochs * len(shot_ids) - 1)
            epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)
            result = decode_neural_shot(
                prepared_training[dataset_index], shot, model, max_sweeps,
                epsilon=epsilon, rng=rng, replay=replay, reward_mode=reward_mode
            )
            training_results.append(result)

            for component in ["x", "z"]:
                if replay[component]["size"] < batch_size:
                    continue
                for _ in range(updates_per_shot):
                    total_loss += learn_batch(
                        model[component], target[component], replay[component],
                        batch_size, discount, learning_rate, rng
                    )
                    number_of_batches += 1
                    gradient_steps[component] += 1
                    if gradient_steps[component] % target_sync == 0:
                        target[component] = copy_network(model[component])
            if (position + 1) % 50 == 0:
                print(f"  Epoch {epoch}: {position + 1}/{len(shot_ids)} training shots", flush=True)

        validation_ler = []
        validation_work = []
        for prepared in prepared_validation:
            summary = summarize_results(evaluate_neural(prepared, model, max_sweeps))[0]
            validation_ler.append(summary["failure_rate"])
            validation_work.append(summary["mean_total_sweeps"])
        key = (float(np.mean(validation_ler)), float(np.mean(validation_work)))
        training_summary = summarize_results(training_results)[0]
        converged_wrong_components = 0
        for row in training_results:
            for component in ["x", "z"]:
                if row["sweeps_" + component] > 0 and row["converged_" + component]:
                    if not row["success_" + component]:
                        converged_wrong_components += 1
        withheld = converged_wrong_components if reward_mode == "logical" else 0
        history.append({
            "epoch": epoch, "training_ler": training_summary["failure_rate"],
            "converged_wrong_training_components": converged_wrong_components,
            "withheld_terminal_bonuses": withheld,
            "validation_ler": key[0], "validation_mean_sweeps": key[1],
            "training_variable_updates": sum(row["variable_updates"] for row in training_results),
            "gradient_steps_x": gradient_steps["x"], "gradient_steps_z": gradient_steps["z"],
            "mean_huber_loss": total_loss / max(1, number_of_batches)
        })
        if key < best_key:
            best_key = key
            selected = {"x": copy_network(model["x"]), "z": copy_network(model["z"]),
                        "use_wider": model["use_wider"]}
            settings["selected_epoch"] = epoch
        metadata = {"settings": settings, "history": history, "epoch": epoch}
        save_neural(model, Path(checkpoint_directory) / f"epoch_{epoch:02d}.npz", metadata)
        print(f"  Epoch {epoch}: validation LER {key[0]:.3f}, sweeps {key[1]:.2f}", flush=True)
    return selected, settings, history


def save_neural(model, path, metadata):
    """Portable NumPy checkpoint with independent X and Z weights."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"metadata_json": json.dumps(metadata), "use_wider": model["use_wider"]}
    for component in ["x", "z"]:
        for name, parameter in model[component].items():
            arrays[component + "_" + name] = parameter
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary.replace(path)


def load_neural(path):
    with np.load(path, allow_pickle=False) as saved:
        model = {"x": {}, "z": {}, "use_wider": bool(saved["use_wider"].item())}
        for component in ["x", "z"]:
            for name in ["W1", "b1", "W2", "b2"]:
                model[component][name] = saved[component + "_" + name].copy()
        metadata = json.loads(saved["metadata_json"].item())
    return model, metadata


def compare_policies(first_results, second_results, first_name, second_name):
    """Count differences on the same physical shots."""
    shots = len(first_results)
    if not shots or len(second_results) != shots:
        raise ValueError("Use paired results for the same number of shots.")
    first_only = 0
    second_only = 0
    for first, second in zip(first_results, second_results):
        if first["shot"] != second["shot"]:
            raise ValueError("Policy outcomes must be ordered by matching shot IDs.")
        if first["success"] and not second["success"]:
            first_only += 1
        if second["success"] and not first["success"]:
            second_only += 1
    return {
        "first_policy": first_name, "second_policy": second_name, "shots": shots,
        "first_only_successes": first_only, "second_only_successes": second_only,
        "ler_difference_first_minus_second": (second_only - first_only) / shots
    }
