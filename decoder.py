
import time
import numpy as np
import matplotlib.pyplot as plt

from functions import summarize_results

# SYNDROME

def calculate_syndrome(H, error):
    number_of_checks = H.shape[0]
    number_of_qubits = H.shape[1]

    syndrome = np.zeros(number_of_checks, dtype=int)

    for check in range(number_of_checks):
        number_of_errors = 0

        for qubit in range(number_of_qubits):
            if H[check, qubit] == 1:
                number_of_errors += error[qubit]

        # Even number of errors gives 0.
        # Odd number of errors gives 1.
        syndrome[check] = number_of_errors % 2

    return syndrome


# CREATE ERRORS

# Only independent X errors 

def generate_error(number_of_qubits, error_probability, rng):
    error = np.zeros(number_of_qubits, dtype=int)

    for qubit in range(number_of_qubits):
        random_number = rng.random()

        if random_number < error_probability:
            error[qubit] = 1

    return error


# Depolarizing noise

def generate_error_components(
    number_of_qubits,
    error_probability,
    rng,
    noise_model="x"
):
    if noise_model not in ("x", "depolarizing"):
        raise ValueError("Choose 'x' or 'depolarizing'.")

    if not 0 <= error_probability <= 1:
        raise ValueError("The error probability must be between 0 and 1.")

    error_x = np.zeros(number_of_qubits, dtype=int)
    error_z = np.zeros(number_of_qubits, dtype=int)

    if noise_model == "x":
        error_x = generate_error(
            number_of_qubits,
            error_probability,
            rng
        )

    else:
        probabilities = [
            1 - error_probability,
            error_probability / 3,
            error_probability / 3,
            error_probability / 3
        ]

        for qubit in range(number_of_qubits):
            pauli = rng.choice(
                ["I", "X", "Y", "Z"],
                p=probabilities
            )

            if pauli == "X" or pauli == "Y":
                error_x[qubit] = 1

            if pauli == "Z" or pauli == "Y":
                error_z[qubit] = 1

    return error_x, error_z


# Decode noise components

def decode_error_components(
    H_X,
    H_Z,
    error_x,
    error_z,
    error_probability,
    noise_model="x",
    schedule="flooding",
    max_sweeps=50,
    schedule_seed=2026,
    shot_id=0
):
    if noise_model not in ("x", "depolarizing"):
        raise ValueError("Choose 'x' or 'depolarizing'.")

    if not 0 < error_probability < 1:
        raise ValueError("Decoding requires 0 < error_probability < 1.")

    if noise_model == "x" and np.any(error_z):
        raise ValueError("X-only noise requires error_z to be zero.")

    component_probability = error_probability

    if noise_model == "depolarizing":
        component_probability = 2 * error_probability / 3

    # X errors are detected by H_Z.
    syndrome_z = calculate_syndrome(H_Z, error_x)

    estimate_x, converged_x, sweeps_x = decode(
        H_Z,
        syndrome_z,
        component_probability,
        schedule=schedule,
        max_sweeps=max_sweeps,
        rng=np.random.default_rng([schedule_seed, shot_id])
    )

    success_x = check_success(error_x, estimate_x, H_X)

    converged_z = True
    success_z = True
    sweeps_z = 0

    if noise_model == "depolarizing":
        # Z errors are detected by H_X.
        syndrome_x = calculate_syndrome(H_X, error_z)

        estimate_z, converged_z, sweeps_z = decode(
            H_X,
            syndrome_x,
            component_probability,
            schedule=schedule,
            max_sweeps=max_sweeps,
            rng=np.random.default_rng([schedule_seed, shot_id, 1])
        )

        success_z = check_success(error_z, estimate_z, H_Z)

    total_sweeps = int(sweeps_x + sweeps_z)

    return {
        "success": bool(success_x and success_z),
        "converged": bool(converged_x and converged_z),

        "success_x": bool(success_x),
        "success_z": bool(success_z),

        "converged_x": bool(converged_x),
        "converged_z": bool(converged_z),

        "sweeps": int(max(sweeps_x, sweeps_z)),
        "sweeps_x": int(sweeps_x),
        "sweeps_z": int(sweeps_z),

        "total_component_sweeps": total_sweeps,
        "variable_updates": int(H_Z.shape[1] * total_sweeps)
    }



# MESSAGING

def initialize_messages(H, error_probability):
    if not 0 < error_probability< 1:
        raise ValueError("The error probability must be between 0 and 1.")

    L = np.log((1 - error_probability) / error_probability)

    var_messages = np.zeros(H.shape, dtype=float) # message from qubit to check
    check_messages = np.zeros(H.shape, dtype=float) # message from check to qubit

    for check in range(H.shape[0]):
        for qubit in range(H.shape[1]):
            if H[check, qubit] == 1:
                var_messages[check, qubit] = L

    return L, var_messages, check_messages


def update_check_message(H, measured_syndrome, var_messages, check, qubit, attached_qubits=None):
    prod = 1.0

    if attached_qubits is None:
        attached_qubits = np.flatnonzero(H[check])
    for other_qubit in attached_qubits:
        if other_qubit != qubit:
            message = var_messages[check, other_qubit]
            prod *= np.tanh(message / 2)

    if measured_syndrome[check] == 1:
        prod = -prod

    # arctanh becomes infinite at exactly -1 or +1.
    if prod < -1 + 1e-12:
        prod = -1 + 1e-12
    elif prod > 1 - 1e-12:
        prod = 1 - 1e-12

    r = 2 * np.arctanh(prod)


    return r


def update_variable(
    H,
    L,
    var_messages,
    check_messages,
    qubit,
    attached_checks=None
):
    if attached_checks is None:
        attached_checks = np.flatnonzero(H[:, qubit])

    belief = L
    for check in attached_checks:
        belief += check_messages[check, qubit]

    for check in attached_checks:
        outgoing = belief - check_messages[check, qubit]
        # Keep the original clipping limits.
        if outgoing < -30:
            outgoing = -30
        elif outgoing > 30:
            outgoing = 30
        var_messages[check, qubit] = outgoing

    return belief


# DECONDING


def decode(
    H,
    measured_syndrome,
    error_probability,
    schedule="flooding",
    max_sweeps=50,
    rng=None
):
    if schedule not in ("flooding", "fixed_serial", "random_serial"):
        raise ValueError("Unknown schedule.")

    if max_sweeps < 1:
        raise ValueError("max_sweeps must be at least 1.")

    if rng is None:
        rng = np.random.default_rng()

    prior, var_messages, check_messages = initialize_messages(
        H, error_probability
    )

    number_of_checks, number_of_qubits = H.shape
    qubits_by_check = []
    for check in range(number_of_checks):
        qubits_by_check.append(np.flatnonzero(H[check]).tolist())
    checks_by_qubit = []
    for qubit in range(number_of_qubits):
        checks_by_qubit.append(np.flatnonzero(H[:, qubit]).tolist())

    estimate = np.full(
        number_of_qubits,
        int(prior < 0),
        dtype=int
    )

    # The initial estimate may already match the syndrome.
    if np.array_equal(
        (H @ estimate) % 2,
        measured_syndrome
    ):
        return estimate, True, 0

    for sweep in range(1, max_sweeps + 1):

        if schedule == "flooding":

            # First calculate every check-to-variable message.
            for check in range(number_of_checks):
                for qubit in qubits_by_check[check]:
                    check_messages[check, qubit] = update_check_message(
                        H, measured_syndrome, var_messages, check, qubit,
                        attached_qubits=qubits_by_check[check]
                    )

            # Then update every variable.
            for qubit in range(number_of_qubits):
                belief = update_variable(
                    H,
                    prior,
                    var_messages,
                    check_messages,
                    qubit,
                    attached_checks=checks_by_qubit[qubit]
                )

                estimate[qubit] = int(belief < 0)

        else:
            order = np.arange(number_of_qubits)

            if schedule == "random_serial":
                order = rng.permutation(number_of_qubits)

            for qubit in order:

                # Refresh messages entering this particular variable.
                for check in checks_by_qubit[qubit]:
                    check_messages[check, qubit] = update_check_message(
                        H, measured_syndrome, var_messages, check, qubit,
                        attached_qubits=qubits_by_check[check]
                    )

                # Its new outgoing messages are available immediately.
                belief = update_variable(
                    H,
                    prior,
                    var_messages,
                    check_messages,
                    qubit,
                    attached_checks=checks_by_qubit[qubit]
                )

                estimate[qubit] = int(belief < 0)

        # Use the same stopping point for every schedule.
        if np.array_equal(
            (H @ estimate) % 2,
            measured_syndrome
        ):
            return estimate, True, sweep

    return estimate, False, max_sweeps


# CHECKING SCHEDULE PERFORMANCE

def check_success(error, estimate, stabilizers):
    residual = (error + estimate) % 2

    # Work on a copy so the original code matrix is preserved.
    rows = stabilizers.copy()
    pivot_row = 0

    for qubit in range(rows.shape[1]):

        # Find an available stabilizer row containing this qubit.
        selected_row = None

        for row in range(pivot_row, rows.shape[0]):
            if rows[row, qubit] == 1:
                selected_row = row
                break

        if selected_row is None:
            continue

        rows[[pivot_row, selected_row]] = rows[
            [selected_row, pivot_row]
        ]

        # Remove this column's 1 from the remaining rows.
        for row in range(pivot_row + 1, rows.shape[0]):
            if rows[row, qubit] == 1:
                rows[row] = (rows[row] + rows[pivot_row]) % 2

        # Remove it from the residual too, when present.
        if residual[qubit] == 1:
            residual = (residual + rows[pivot_row]) % 2

        pivot_row += 1

        if pivot_row == rows.shape[0]:
            break

    return bool(np.all(residual == 0))


# BB CODES

def make_bb_code(number_of_qubits):
    if number_of_qubits == 72:
        ell, m = 6, 6
        a1, a2, a3 = 3, 1, 2
        b1, b2, b3 = 3, 1, 2

    elif number_of_qubits == 90:
        ell, m = 15, 3
        a1, a2, a3 = 9, 1, 2
        b1, b2, b3 = 0, 2, 7

    elif number_of_qubits == 108:
        ell, m = 9, 6
        a1, a2, a3 = 3, 1, 2
        b1, b2, b3 = 3, 1, 2

    elif number_of_qubits == 144:
        ell, m = 12, 6
        a1, a2, a3 = 3, 1, 2
        b1, b2, b3 = 3, 1, 2

    elif number_of_qubits == 288:
        ell, m = 12, 12
        a1, a2, a3 = 3, 2, 7
        b1, b2, b3 = 3, 1, 2

    else:
        raise ValueError("Choose 72, 90, 108, 144, or 288 qubits.")

    identity_ell = np.eye(ell, dtype=int)
    identity_m = np.eye(m, dtype=int)

    shift_ell = np.roll(identity_ell, 1, axis=1)
    shift_m = np.roll(identity_m, 1, axis=1)

    x = np.kron(shift_ell, identity_m)
    y = np.kron(identity_ell, shift_m)

    A = (
        np.linalg.matrix_power(x, a1)
        + np.linalg.matrix_power(y, a2)
        + np.linalg.matrix_power(y, a3)
    ) % 2

    B = (
        np.linalg.matrix_power(y, b1)
        + np.linalg.matrix_power(x, b2)
        + np.linalg.matrix_power(x, b3)
    ) % 2

    H_X = np.hstack((A, B))
    H_Z = np.hstack((B.T, A.T))

    return H_X, H_Z



# RUN

# def run_single_setting(
#     code_size,
#     error_probability,
#     number_of_shots=100,
#     max_sweeps=50,
#     error_seed=67,
#     schedule_seed=2026,
#     show_progress=True
# ):
#     if not isinstance(number_of_shots, (int, np.integer)) or number_of_shots < 1:
#         raise ValueError('number_of_shots must be a positive integer.')
#     if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps < 1:
#         raise ValueError('max_sweeps must be a positive integer.')
#     if not 0 < error_probability < 1:
#         raise ValueError('error_probability must be between 0 and 1.')

#     start = time.perf_counter()
#     H_X, H_Z = make_bb_code(code_size)
#     error_rng = np.random.default_rng(error_seed)
#     schedules = ['flooding', 'fixed_serial', 'random_serial']

#     errors = np.zeros((number_of_shots, code_size), dtype=int)
#     syndromes = np.zeros((number_of_shots, H_Z.shape[0]), dtype=int)
#     results = []

#     for shot in range(number_of_shots):
#         error = generate_error(code_size, error_probability, error_rng)
#         measured_syndrome = calculate_syndrome(H_Z, error)
#         errors[shot] = error
#         syndromes[shot] = measured_syndrome

#         for schedule in schedules:
#             schedule_rng = np.random.default_rng([schedule_seed, shot])
#             estimate, converged, sweeps = decode(
#                 H_Z,
#                 measured_syndrome,
#                 error_probability,
#                 schedule=schedule,
#                 max_sweeps=max_sweeps,
#                 rng=schedule_rng
#             )

#             success = check_success(error, estimate, H_X)
#             results.append({
#                 'shot': shot,
#                 'schedule': schedule,
#                 'success': bool(success),
#                 'converged': bool(converged),
#                 'sweeps': int(sweeps)
#             })

#         if show_progress and ((shot + 1) % 10 == 0 or shot + 1 == number_of_shots):
#             print(f'BB{code_size}, p={error_probability}: {shot + 1}/{number_of_shots} shots', flush=True)

#     return {
#         'settings': {
#             'code_size': code_size,
#             'error_probability': error_probability,
#             'number_of_shots': number_of_shots,
#             'max_sweeps': max_sweeps,
#             'error_seed': error_seed,
#             'schedule_seed': schedule_seed,
#             'noise_model': 'Independent X errors, perfect single-round syndromes',
#             'stopping': 'Initially, then after every complete sweep'
#         },
#         'H_X': H_X,
#         'H_Z': H_Z,
#         'errors': errors,
#         'syndromes': syndromes,
#         'results': results,
#         'summary': summarize_results(results, code_size, error_probability),
#         'elapsed_seconds': time.perf_counter() - start
#     }


def run_single_setting(
    code_size,
    error_probability,
    number_of_shots=100,
    max_sweeps=50,
    error_seed=67,
    schedule_seed=2026,
    show_progress=True,
    noise_model="x"
):
    if not isinstance(number_of_shots, (int, np.integer)) or number_of_shots < 1:
        raise ValueError("number_of_shots must be a positive integer.")

    if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer.")

    if not 0 < error_probability < 1:
        raise ValueError("error_probability must be between 0 and 1.")

    if noise_model not in ("x", "depolarizing"):
        raise ValueError("Choose 'x' or 'depolarizing'.")

    start = time.perf_counter()

    H_X, H_Z = make_bb_code(code_size)
    error_rng = np.random.default_rng(error_seed)

    errors_x = np.zeros((number_of_shots, code_size), dtype=int)
    errors_z = np.zeros_like(errors_x)

    syndromes_x = np.zeros(
        (number_of_shots, H_X.shape[0]),
        dtype=int
    )

    syndromes_z = np.zeros(
        (number_of_shots, H_Z.shape[0]),
        dtype=int
    )

    results = []

    for shot in range(number_of_shots):
        error_x, error_z = generate_error_components(
            code_size,
            error_probability,
            error_rng,
            noise_model
        )

        errors_x[shot] = error_x
        errors_z[shot] = error_z

        syndromes_x[shot] = calculate_syndrome(H_X, error_z)
        syndromes_z[shot] = calculate_syndrome(H_Z, error_x)

        for schedule in ["flooding", "fixed_serial", "random_serial"]:
            result = decode_error_components(
                H_X,
                H_Z,
                error_x,
                error_z,
                error_probability,
                noise_model=noise_model,
                schedule=schedule,
                max_sweeps=max_sweeps,
                schedule_seed=schedule_seed,
                shot_id=shot
            )

            result["shot"] = shot
            result["schedule"] = schedule

            results.append(result)

        if show_progress and (
            (shot + 1) % 10 == 0 or shot + 1 == number_of_shots
        ):
            print(
                f"BB{code_size}, {noise_model}, p={error_probability}: "
                f"{shot + 1}/{number_of_shots} shots",
                flush=True
            )

    summary = summarize_results(
        results,
        code_size,
        error_probability
    )

    # Add component-specific measurements to the existing summary.
    for row in summary:
        sweeps_x = 0
        sweeps_z = 0
        failures_x = 0
        failures_z = 0

        for result in results:
            if result["schedule"] == row["schedule"]:
                sweeps_x += result["sweeps_x"]
                sweeps_z += result["sweeps_z"]

                failures_x += int(not result["success_x"])
                failures_z += int(not result["success_z"])

        row["noise"] = noise_model
        row["mean_sweeps_x"] = sweeps_x / number_of_shots
        row["mean_sweeps_z"] = sweeps_z / number_of_shots

        row["mean_total_sweeps"] = (
            sweeps_x + sweeps_z
        ) / number_of_shots

        row["mean_variable_updates"] = (
            code_size * row["mean_total_sweeps"]
        )

        row["failure_rate_x"] = failures_x / number_of_shots
        row["failure_rate_z"] = failures_z / number_of_shots

    description = "Independent X errors, perfect single-round syndromes"
    component_probability = error_probability

    if noise_model == "depolarizing":
        description = (
            "Independent depolarizing data errors, "
            "perfect single-round syndromes"
        )
        component_probability = 2 * error_probability / 3

    return {
        "settings": {
            "code_size": code_size,
            "error_probability": error_probability,
            "component_error_probability": component_probability,
            "number_of_shots": number_of_shots,
            "max_sweeps": max_sweeps,
            "error_seed": error_seed,
            "schedule_seed": schedule_seed,

            "noise": noise_model,
            "noise_model": description,

            "stopping": (
                "Each component stops initially or after a complete sweep"
            ),
            "success_definition": (
                "Both residual components must be stabilizers"
            ),
            "component_decoding": "Separate binary decoders",

            "sweeps_definition": (
                "Maximum of X and Z component sweeps"
            ),
            "total_component_sweeps_definition": (
                "Sum of X and Z component sweeps"
            ),
            "random_streams": (
                "X: [schedule_seed, shot]; "
                "Z: [schedule_seed, shot, 1]"
            )
        },

        "H_X": H_X,
        "H_Z": H_Z,

        "errors": errors_x,
        "syndromes": syndromes_z,

        "errors_x": errors_x,
        "errors_z": errors_z,
        "syndromes_x": syndromes_x,
        "syndromes_z": syndromes_z,

        "results": results,
        "summary": summary,

        "elapsed_seconds": time.perf_counter() - start
    }


# PART B


def run_part_b(setting, schedule_seeds, show_progress=True):
    """Replay one Part A dataset using several random serial schedules."""
    from functions import summarize_part_b

    seeds = list(schedule_seeds)
    if len(seeds) < 2 or any(not isinstance(s, (int, np.integer)) or s < 0 for s in seeds):
        raise ValueError('Provide at least two nonnegative integer seeds.')
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Use distinct schedule seeds.')

    settings = dict(setting['settings'])
    errors_x = np.asarray(setting['errors_x'])
    errors_z = np.asarray(setting['errors_z'])
    shots = settings['number_of_shots']
    expected_shape = (shots, settings['code_size'])
    if errors_x.shape != expected_shape or errors_z.shape != expected_shape:
        raise ValueError('Saved errors and settings have inconsistent shapes.')
    for errors in (errors_x, errors_z):
        if not np.all((errors == 0) | (errors == 1)):
            raise ValueError('Error components must contain only zero and one.')

    success_matrix = np.zeros((len(seeds), shots), dtype=bool)
    convergence_matrix = np.zeros_like(success_matrix)
    sweep_matrix = np.zeros((len(seeds), shots), dtype=int)
    results = []
    start = time.perf_counter()

    for seed_index, seed in enumerate(seeds):
        for shot in range(shots):
            result = decode_error_components(
                setting['H_X'], setting['H_Z'],
                errors_x[shot], errors_z[shot],
                settings['error_probability'],
                noise_model=settings['noise'],
                schedule='random_serial',
                max_sweeps=settings['max_sweeps'],
                schedule_seed=seed, shot_id=shot
            )
            result['shot'] = shot
            result['schedule'] = 'random_serial'
            result['schedule_seed'] = seed
            results.append(result)
            success_matrix[seed_index, shot] = result['success']
            convergence_matrix[seed_index, shot] = result['converged']
            sweep_matrix[seed_index, shot] = result['total_component_sweeps']
            if show_progress and ((shot + 1) % 10 == 0 or shot + 1 == shots):
                print(f"BB{settings['code_size']}, p={settings['error_probability']}, "
                      f"seed {seed}: {shot + 1}/{shots} shots", flush=True)

    seed_summary, shot_summary, pair_summary, overview = summarize_part_b(
        success_matrix, convergence_matrix, sweep_matrix, seeds
    )
    settings['part_a_schedule_seed'] = settings.pop('schedule_seed')
    settings['schedule_seeds'] = seeds
    settings['schedule'] = 'random_serial'
    return {
        'settings': settings,
        'H_X': setting['H_X'].copy(), 'H_Z': setting['H_Z'].copy(),
        'errors_x': errors_x.copy(), 'errors_z': errors_z.copy(),
        'syndromes_x': setting['syndromes_x'].copy(),
        'syndromes_z': setting['syndromes_z'].copy(),
        'part_a_results': setting['results'],
        'success_matrix': success_matrix,
        'convergence_matrix': convergence_matrix,
        'sweep_matrix': sweep_matrix,
        'results': results,
        'seed_summary': seed_summary, 'shot_summary': shot_summary,
        'pair_summary': pair_summary, 'overview': overview,
        'elapsed_seconds': time.perf_counter() - start,
    }




