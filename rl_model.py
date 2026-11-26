"""Readable tabular scheduling. BP formulas are imported unchanged."""
import numpy as np
from decoder import make_bb_code, generate_error_components
from decoder import calculate_syndrome, initialize_messages
from decoder import update_check_message, update_variable, check_success
from decoder import decode_error_components


def make_error_dataset(code_size, error_probability, number_of_shots, error_seed):
    """Sample depolarizing errors once, before choosing any schedules."""
    if number_of_shots < 1:
        raise ValueError("Use at least one shot.")
    if not 0 < error_probability < 1:
        raise ValueError("Use an error probability between zero and one.")

    H_X, H_Z = make_bb_code(code_size)
    error_rng = np.random.default_rng(error_seed)
    errors_x = np.zeros((number_of_shots, code_size), dtype=int)
    errors_z = np.zeros((number_of_shots, code_size), dtype=int)
    syndromes_x = np.zeros((number_of_shots, H_X.shape[0]), dtype=int)
    syndromes_z = np.zeros((number_of_shots, H_Z.shape[0]), dtype=int)

    for shot in range(number_of_shots):
        error_x, error_z = generate_error_components(
            number_of_qubits=code_size,
            error_probability=error_probability,
            rng=error_rng,
            noise_model="depolarizing"
        )
        errors_x[shot] = error_x
        errors_z[shot] = error_z
        # X checks detect Z errors. Z checks detect X errors.
        syndromes_x[shot] = calculate_syndrome(H_X, error_z)
        syndromes_z[shot] = calculate_syndrome(H_Z, error_x)

    settings = {
        "code_size": code_size,
        "error_probability": error_probability,
        "number_of_shots": number_of_shots,
        "error_seed": error_seed,
        "noise": "depolarizing"
    }
    return {
        "settings": settings,
        "H_X": H_X,
        "H_Z": H_Z,
        "errors_x": errors_x,
        "errors_z": errors_z,
        "syndromes_x": syndromes_x,
        "syndromes_z": syndromes_z
    }


def find_neighbors(H):
    """List the checks attached to each variable, in row-index order."""
    neighbors = []
    for qubit in range(H.shape[1]):
        attached_checks = []
        for check in range(H.shape[0]):
            if H[check, qubit] == 1:
                attached_checks.append(check)
        neighbors.append(attached_checks)
    return neighbors


def make_q_table(H):
    neighbors = find_neighbors(H)
    largest_degree = 0
    for attached_checks in neighbors:
        degree = len(attached_checks)
        if degree > largest_degree:
            largest_degree = degree
    if largest_degree > 16:
        raise ValueError("This graph needs a larger state representation.")
    number_of_states = 2 ** largest_degree
    number_of_qubits = H.shape[1]
    return np.zeros((number_of_states, number_of_qubits), dtype=float)


def make_model(H_X, H_Z):
    model = {
        "H_X": H_X.copy(),
        "H_Z": H_Z.copy(),
        "Q_x": make_q_table(H_Z),
        "Q_z": make_q_table(H_X)
    }
    return model


def copy_model(model):
    copied_model = {}
    for name in model:
        copied_model[name] = model[name].copy()
    return copied_model


def calculate_local_states(neighbors, mismatch):
    """Convert each local mismatch pattern into an integer table index."""
    number_of_qubits = len(neighbors)
    states = np.zeros(number_of_qubits, dtype=int)
    for qubit in range(number_of_qubits):
        attached_checks = neighbors[qubit]
        for position in range(len(attached_checks)):
            check = attached_checks[position]
            mismatch_bit = int(mismatch[check])
            states[qubit] += mismatch_bit * (2 ** position)
    return states


def choose_qubit(Q, states, available, epsilon, rng):
    """Explore uniformly or select the highest available score."""
    candidates = np.flatnonzero(available)
    if len(candidates) == 0:
        raise ValueError("There are no available qubits.")
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.choice(candidates))

    # Vectorized version of looking up Q[state, qubit] for each candidate.
    scores = Q[states[candidates], candidates]
    best_position = np.argmax(scores)
    return int(candidates[best_position])


def best_next_value(Q, states, available):
    candidates = np.flatnonzero(available)
    scores = Q[states[candidates], candidates]
    return float(np.max(scores))


def update_q_value(Q, state, qubit, reward, next_value, learning_rate, discount):
    old_value = Q[state, qubit]
    target = reward + discount * next_value
    prediction_error = target - old_value
    Q[state, qubit] = old_value + learning_rate * prediction_error
    return float(prediction_error)


def update_selected_variable(H, syndrome, prior, variable_messages,
                             check_messages, estimate, qubit,
                             checks_by_qubit=None, qubits_by_check=None):
    """Refresh incoming messages, then run the same serial BP update."""
    if checks_by_qubit is None:
        attached_checks = np.flatnonzero(H[:, qubit])
    else:
        attached_checks = checks_by_qubit[qubit]
    for check in attached_checks:
        attached_qubits = None
        if qubits_by_check is not None:
            attached_qubits = qubits_by_check[check]
        check_messages[check, qubit] = update_check_message(
            H, syndrome, variable_messages, check, qubit,
            attached_qubits=attached_qubits
        )

    belief = update_variable(
        H, prior, variable_messages, check_messages, qubit,
        attached_checks=attached_checks
    )
    estimate[qubit] = int(belief < 0)
    return belief


def local_state_weights(H, neighbors):
    """Multiply by mismatch to encode all local bit patterns at once."""
    weights = np.zeros((H.shape[1], H.shape[0]), dtype=int)
    for qubit, checks in enumerate(neighbors):
        for bit, check in enumerate(checks):
            weights[qubit, check] = 2 ** bit
    return weights


def decode_with_q_learning(
    H, syndrome, component_probability, Q,
    max_sweeps=50, training=False, epsilon=0.0,
    learning_rate=0.1, discount=0.95,
    step_cost=0.01, terminal_bonus=1.0,
    rng=None, record_trace=False
):
    """One binary-component episode. The true error is not an input."""
    if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer.")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one.")
    if not 0 < learning_rate <= 1 or not 0 <= discount < 1:
        raise ValueError("Invalid learning rate or discount.")
    if step_cost < 0 or terminal_bonus < 0:
        raise ValueError("Reward settings must be nonnegative.")
    largest_degree = int(np.max(H.sum(axis=0)))
    expected_shape = (2 ** largest_degree, H.shape[1])
    if Q.shape != expected_shape or not np.all(np.isfinite(Q)):
        raise ValueError("The Q table does not match the graph.")
    if rng is None:
        rng = np.random.default_rng()
    if not training:
        epsilon = 0.0

    number_of_qubits = H.shape[1]
    neighbors = find_neighbors(H)
    qubits_by_check = []
    for check in range(H.shape[0]):
        qubits_by_check.append(np.flatnonzero(H[check]).tolist())
    weights = local_state_weights(H, neighbors)
    prior, variable_messages, check_messages = initialize_messages(H, component_probability)
    initial_bit = 0
    if prior < 0:
        initial_bit = 1
    estimate = np.full(number_of_qubits, initial_bit, dtype=int)
    # A mismatch is a disagreement between predicted and measured syndromes.
    mismatch = (syndrome + H @ estimate) % 2
    trace = []
    total_reward = 0.0
    number_of_updates = 0
    completed_sweeps = 0
    converged = not np.any(mismatch)

    if not converged:
        states = weights @ mismatch
        for sweep in range(1, max_sweeps + 1):
            available = np.ones(number_of_qubits, dtype=bool)
            for position in range(number_of_qubits):
                qubit = choose_qubit(Q, states, available, epsilon, rng)
                old_state = int(states[qubit])
                old_bit = estimate[qubit]
                mismatches_before = int(np.sum(mismatch))

                update_selected_variable(
                    H=H,
                    syndrome=syndrome,
                    prior=prior,
                    variable_messages=variable_messages,
                    check_messages=check_messages,
                    estimate=estimate,
                    qubit=qubit,
                    checks_by_qubit=neighbors,
                    qubits_by_check=qubits_by_check
                )
                # Flipping a hard decision toggles just its adjacent checks.
                if estimate[qubit] != old_bit:
                    attached_checks = neighbors[qubit]
                    mismatch[attached_checks] ^= 1
                    states = weights @ mismatch
                mismatches_after = int(np.sum(mismatch))
                available[qubit] = False
                number_of_updates += 1

                end_of_sweep = position == number_of_qubits - 1
                converged = end_of_sweep and mismatches_after == 0
                reached_limit = end_of_sweep and sweep == max_sweeps
                episode_finished = converged or reached_limit

                degree = len(neighbors[qubit])
                improvement = mismatches_before - mismatches_after
                reward = improvement / max(1, degree)
                reward -= step_cost / number_of_qubits
                if converged:
                    reward += terminal_bonus

                next_value = 0.0
                if not episode_finished and (training or record_trace):
                    next_available = available
                    if end_of_sweep:
                        next_available = np.ones(number_of_qubits, dtype=bool)
                    next_value = best_next_value(Q, states, next_available)

                prediction_error = None
                if training:
                    prediction_error = update_q_value(
                        Q=Q,
                        state=old_state,
                        qubit=qubit,
                        reward=reward,
                        next_value=next_value,
                        learning_rate=learning_rate,
                        discount=discount
                    )
                total_reward += reward
                if record_trace:
                    trace.append({
                        "sweep": sweep,
                        "position": position,
                        "qubit": qubit,
                        "state": old_state,
                        "before": mismatches_before,
                        "after": mismatches_after,
                        "reward": float(reward),
                        "next_value": next_value,
                        "terminal": bool(episode_finished),
                        "td_error": prediction_error
                    })
            completed_sweeps = sweep
            if converged:
                break

    return {
        "estimate": estimate,
        "converged": bool(converged),
        "sweeps": completed_sweeps,
        "updates": number_of_updates,
        "reward": float(total_reward),
        "trace": trace
    }


def check_dataset(model, dataset):
    for name in ["H_X", "H_Z"]:
        if not np.array_equal(model[name], dataset[name]):
            raise ValueError("This Q table belongs to a different code graph.")
    settings = dataset["settings"]
    if settings["noise"] != "depolarizing":
        raise ValueError("This walkthrough uses depolarizing noise.")
    if not 0 < settings["error_probability"] < 1:
        raise ValueError("Invalid error probability.")
    shots = settings["number_of_shots"]
    number_of_qubits = dataset["H_X"].shape[1]
    if shots < 1:
        raise ValueError("The dataset must not be empty.")
    for name in ["errors_x", "errors_z"]:
        errors = dataset[name]
        if errors.shape != (shots, number_of_qubits):
            raise ValueError("Error array shape does not match the settings.")
        if not np.all(np.isin(errors, [0, 1])):
            raise ValueError("Error arrays must contain only zero and one.")
    predicted_x_checks = dataset["errors_z"] @ dataset["H_X"].T % 2
    predicted_z_checks = dataset["errors_x"] @ dataset["H_Z"].T % 2
    if not np.array_equal(predicted_x_checks, dataset["syndromes_x"]):
        raise ValueError("X-check syndromes do not match the errors.")
    if not np.array_equal(predicted_z_checks, dataset["syndromes_z"]):
        raise ValueError("Z-check syndromes do not match the errors.")


def decode_one_shot(
    dataset, shot, model, max_sweeps=50,
    training=False, epsilon=0.0, learning_rate=0.1, discount=0.95,
    step_cost=0.01, terminal_bonus=1.0, rng=None
):
    """Decode X and Z separately; use true errors only for scoring afterward."""
    physical_probability = dataset["settings"]["error_probability"]
    component_probability = 2 * physical_probability / 3

    decoded_x = decode_with_q_learning(
        H=dataset["H_Z"],
        syndrome=dataset["syndromes_z"][shot],
        component_probability=component_probability,
        Q=model["Q_x"],
        max_sweeps=max_sweeps,
        training=training,
        epsilon=epsilon,
        learning_rate=learning_rate,
        discount=discount,
        step_cost=step_cost,
        terminal_bonus=terminal_bonus,
        rng=rng
    )
    decoded_z = decode_with_q_learning(
        H=dataset["H_X"],
        syndrome=dataset["syndromes_x"][shot],
        component_probability=component_probability,
        Q=model["Q_z"],
        max_sweeps=max_sweeps,
        training=training,
        epsilon=epsilon,
        learning_rate=learning_rate,
        discount=discount,
        step_cost=step_cost,
        terminal_bonus=terminal_bonus,
        rng=rng
    )
    success_x = check_success(dataset["errors_x"][shot], decoded_x["estimate"], dataset["H_X"])
    success_z = check_success(dataset["errors_z"][shot], decoded_z["estimate"], dataset["H_Z"])
    return {
        "success": bool(success_x and success_z),
        "converged": bool(decoded_x["converged"] and decoded_z["converged"]),
        "success_x": bool(success_x),
        "success_z": bool(success_z),
        "converged_x": decoded_x["converged"],
        "converged_z": decoded_z["converged"],
        "sweeps": max(decoded_x["sweeps"], decoded_z["sweeps"]),
        "sweeps_x": decoded_x["sweeps"],
        "sweeps_z": decoded_z["sweeps"],
        "total_component_sweeps": decoded_x["sweeps"] + decoded_z["sweeps"],
        "variable_updates": decoded_x["updates"] + decoded_z["updates"],
        "reward": decoded_x["reward"] + decoded_z["reward"]
    }


def evaluate_q_tables(dataset, model, max_sweeps=50, include_baselines=True,
                      schedule_seed=2026, show_progress=True, include_learned=True,
                      step_cost=0.01, terminal_bonus=1.0):
    """Compare frozen policies on identical errors, with no learning."""
    check_dataset(model, dataset)
    results = []
    shots = dataset["settings"]["number_of_shots"]
    for shot in range(shots):
        if include_baselines:
            for schedule in ["flooding", "fixed_serial", "random_serial"]:
                result = decode_error_components(
                    H_X=dataset["H_X"],
                    H_Z=dataset["H_Z"],
                    error_x=dataset["errors_x"][shot],
                    error_z=dataset["errors_z"][shot],
                    error_probability=dataset["settings"]["error_probability"],
                    noise_model="depolarizing",
                    schedule=schedule,
                    max_sweeps=max_sweeps,
                    schedule_seed=schedule_seed,
                    shot_id=shot
                )
                result["shot"] = shot
                result["schedule"] = schedule
                results.append(result)
        if include_learned:
            result = decode_one_shot(
                dataset=dataset,
                shot=shot,
                model=model,
                max_sweeps=max_sweeps,
                training=False, step_cost=step_cost, terminal_bonus=terminal_bonus
            )
            result["shot"] = shot
            result["schedule"] = "q_learning"
            results.append(result)
        if show_progress:
            if (shot + 1) % 25 == 0 or shot + 1 == shots:
                print("Evaluated shots:", shot + 1, "/", shots, flush=True)
    return results


def train_q_tables(
    training_data, validation_data, epochs=5, max_sweeps=50,
    learning_rate=0.1, discount=0.95,
    epsilon_start=0.8, epsilon_end=0.05,
    step_cost=0.01, terminal_bonus=1.0, training_seed=4001,
    checkpoint_directory=None, show_progress=True
):
    """Train fresh tables and select an epoch using validation, never test data."""
    from rl_results import summarize_results, save_model
    from pathlib import Path

    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if not 0 <= epsilon_end <= epsilon_start <= 1:
        raise ValueError("Require 0 <= epsilon_end <= epsilon_start <= 1.")
    # The old single-dataset call still works. Mixed runs pass lists.
    training_sets = training_data
    validation_sets = validation_data
    if isinstance(training_data, dict):
        training_sets = [training_data]
    if isinstance(validation_data, dict):
        validation_sets = [validation_data]
    if not training_sets or not validation_sets:
        raise ValueError("Supply at least one dataset for each split.")

    first_dataset = training_sets[0]
    model = make_model(first_dataset["H_X"], first_dataset["H_Z"])
    used_seeds = set()
    for datasets in [training_sets, validation_sets]:
        for dataset in datasets:
            check_dataset(model, dataset)
            seed = dataset["settings"]["error_seed"]
            if seed in used_seeds:
                raise ValueError("Use a distinct seed for each training and validation dataset.")
            used_seeds.add(seed)

    # Each entry says which dataset and which row to use for one shot.
    training_shot_ids = []
    for dataset_index, dataset in enumerate(training_sets):
        for shot in range(dataset["settings"]["number_of_shots"]):
            training_shot_ids.append((dataset_index, shot))

    rng = np.random.default_rng(training_seed)
    shots = len(training_shot_ids)
    total_training_shots = epochs * shots
    history = []
    best_model = None
    best_ler = float("inf")
    best_work = float("inf")
    best_epoch = 0

    settings = {
        "epochs": epochs,
        "max_sweeps": max_sweeps,
        "learning_rate": learning_rate,
        "discount": discount,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "step_cost": step_cost,
        "terminal_bonus": terminal_bonus,
        "training_seed": training_seed,

        "state": "Ordered neighboring residual-mismatch bits",
        "policy": "Separate Q[state, qubit] tables for X and Z",
        "tie_breaking": "Lowest available variable index",
        "stopping": "Initially and after complete sweeps",
        "reward": "Mismatch decrease / degree - step_cost/n + terminal convergence bonus",
        "selection": "Validation LER, then total component sweeps, then earlier epoch",
        "bootstrap": "Continue across sweeps; zero at convergence or cap"
    }

    for label, original, datasets in [
        ("training_data", training_data, training_sets),
        ("validation_data", validation_data, validation_sets)
    ]:
        if isinstance(original, dict):
            settings[label] = original["settings"]
        else:
            settings[label] = []
            for dataset in datasets:
                settings[label].append(dataset["settings"])

    for epoch in range(1, epochs + 1):
        training_results = []
        total_reward = 0.0
        total_epsilon = 0.0
        shot_order = rng.permutation(shots)
        for position in range(shots):
            dataset_index, shot = training_shot_ids[shot_order[position]]
            completed_training_shots = (epoch - 1) * shots + position
            progress = completed_training_shots / max(1, total_training_shots - 1)
            epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)
            result = decode_one_shot(
                dataset=training_sets[dataset_index],
                shot=shot,
                model=model,
                max_sweeps=max_sweeps,
                training=True,
                epsilon=epsilon,
                learning_rate=learning_rate,
                discount=discount,
                step_cost=step_cost,
                terminal_bonus=terminal_bonus,
                rng=rng
            )
            result["shot"] = shot
            result["schedule"] = "q_learning"
            training_results.append(result)
            total_reward += result["reward"]
            total_epsilon += epsilon
            if show_progress and (position + 1) % 100 == 0:
                print("Epoch:", epoch, "Training shots:", position + 1, "/", shots, flush=True)

        validation_by_rate = []
        validation_ler = 0.0
        validation_convergence = 0.0
        validation_work = 0.0
        validation_reward = 0.0
        for dataset in validation_sets:
            validation_results = evaluate_q_tables(
                dataset=dataset,
                model=model,
                max_sweeps=max_sweeps,
                include_baselines=False,
                show_progress=False,
                step_cost=step_cost, terminal_bonus=terminal_bonus
            )
            summary = summarize_results(validation_results)[0]
            summary["error_probability"] = dataset["settings"]["error_probability"]
            validation_by_rate.append(summary)
            validation_ler += summary["failure_rate"]
            validation_convergence += summary["convergence_rate"]
            validation_work += summary["mean_total_sweeps"]
            validation_reward += summary["mean_reward"]

        # Each validation probability gets equal weight, regardless of shot count.
        validation_ler /= len(validation_sets)
        validation_convergence /= len(validation_sets)
        validation_work /= len(validation_sets)
        training_summary = summarize_results(training_results)[0]
        history.append({
            "epoch": epoch,
            "mean_epsilon": total_epsilon / shots,
            "training_ler": training_summary["failure_rate"],
            "mean_training_reward": total_reward / shots,
            "mean_validation_reward": validation_reward / len(validation_sets),
            "validation_ler": validation_ler,
            "validation_convergence": validation_convergence,
            "validation_by_rate": validation_by_rate,
            "validation_mean_sweeps": validation_work
        })

        better_checkpoint = False
        if validation_ler < best_ler:
            better_checkpoint = True
        elif validation_ler == best_ler and validation_work < best_work:
            better_checkpoint = True
        if better_checkpoint:
            best_ler = validation_ler
            best_work = validation_work
            best_epoch = epoch
            best_model = copy_model(model)

        if checkpoint_directory is not None:
            checkpoint_path = Path(checkpoint_directory) / ("epoch_" + str(epoch) + ".npz")
            metadata = {"settings": settings, "history": history, "epoch": epoch}
            save_model(model=model, path=checkpoint_path, metadata=metadata)
        if show_progress:
            print("Epoch:", epoch, "Validation LER:", validation_ler,
                  "Mean component sweeps:", validation_work, flush=True)

    settings["selected_epoch"] = best_epoch
    return {
        "model": best_model,
        "last_model": model,
        "history": history,
        "settings": settings
    }
