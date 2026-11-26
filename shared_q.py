"""Shared candidate scoring for the degree-three BB graphs in Parts D and E."""
from pathlib import Path
import numpy as np

from decoder import check_success, initialize_messages
from neural_scheduler import candidate_features, decode_neural_component, prepare_graph
from rl_model import update_selected_variable
from rl_results import load_dataset
from transfer_study import graph_cycle_counts


def six_cycles(graph):
    """List each simple six-cycle once using its smallest qubit and orientation."""
    variables, checks = [], []
    adjacent = graph['checks_by_qubit']
    for i, near in enumerate(adjacent):
        for a in near:
            for j in graph['qubits_by_check'][a]:
                if j <= i:
                    continue
                for b in adjacent[j]:
                    if b == a:
                        continue
                    for k in graph['qubits_by_check'][b]:
                        if k <= j:
                            continue
                        for c in adjacent[k]:
                            if c != a and c != b and c in near:
                                variables.append((i,j,k))
                                checks.append((a,b,c))
    return (np.asarray(variables,dtype=int).reshape(-1,3),
            np.asarray(checks,dtype=int).reshape(-1,3))


def prepare(path):
    data = load_dataset(path)
    graphs = {}
    for comp, key in [('x', 'H_Z'), ('z', 'H_X')]:
        graph = prepare_graph(data[key])
        if not np.all(data[key].sum(axis=0) == 3):
            raise ValueError('The four adjacent-count bins require component variable degree three.')
        graph['cycles'] = graph_cycle_counts(data[key].astype(np.int64))
        graph['cycle_variables'],graph['cycle_checks'] = six_cycles(graph)
        graphs[comp] = graph
    return data, graphs


def calibrate(training):
    """Training-only quartiles from random-order actions in two-sweep rollouts."""
    rng = np.random.default_rng(847)
    observations = []
    for data, graphs in training:
        shots = rng.choice(len(data['errors_x']), min(8, len(data['errors_x'])), replace=False)
        for shot in shots:
            for comp, key in [('x', 'syndromes_z'), ('z', 'syndromes_x')]:
                _, _, _, trace = decode_neural_component(
                    graphs[comp], data[key][shot], 2 * data['settings']['error_probability']/3,
                    None, True, 2, epsilon=1, rng=rng, record_trace=True)
                observations.extend((r['belief_magnitude'], r['wider_mismatch']) for r in trace)
    if not observations:
        raise ValueError('Calibration needs a training shot with a nonzero syndrome.')
    return np.quantile(observations, [.25, .5, .75], axis=0).T


class Table:
    def __init__(self, edges, wider):
        self.edges = np.asarray(edges)
        self.width = 4 if wider else 1
        self.q = np.zeros(16 * self.width)
        self.visits = np.zeros_like(self.q, dtype=np.int64)

    def bins(self, f):
        near = np.rint(3 * f[:, 0]).astype(int)
        belief = np.searchsorted(self.edges[0], f[:, 1], side='left')
        local = 4 * near + belief
        if self.width == 1:
            return local
        return 4 * local + np.searchsorted(self.edges[1], f[:, 2], side='left')

    def frozen_scores(self):
        # Back off to the visit-weighted Q for the same adjacent/belief bins.
        q = self.q.reshape(16, self.width)
        visits = self.visits.reshape(q.shape)
        backoff = (q * visits).sum(axis=1) / np.maximum(1, visits.sum(axis=1))
        return np.where(visits > 0, q, backoff[:, None]).ravel()


def save_tables(path, tables):
    with Path(path).with_suffix('.tmp').open('wb') as f:
        np.savez(f, edges=tables['x'].edges, **{
            comp + key: getattr(t, key) for comp,t in tables.items() for key in ('q','visits')})
    Path(path).with_suffix('.tmp').replace(path)


def load_tables(path):
    with np.load(path) as f:
        tables = {}
        for c in 'xz':
            t = Table(f['edges'], len(f[c+'q']) == 64)
            t.q, t.visits = f[c+'q'], f[c+'visits']
            tables[c] = t
        return tables


def component(graph, syndrome, p, table, cap, rng, epsilon, diagnostics):
    H = graph['H']
    n = H.shape[1]
    prior, vm, cm = initialize_messages(H, p)
    beliefs = np.full(n, prior)
    estimate = np.full(n, int(prior < 0), dtype=int)
    mismatch = ((syndrome + H @ estimate) % 2).astype(np.float32)
    remaining = int(mismatch.sum())
    if remaining == 0:
        return estimate, True, 0
    wider = table.width == 4
    scores = table.q if rng is not None else table.frozen_scores()
    features = candidate_features(graph, mismatch, beliefs, wider)
    bins = table.bins(features)
    for sweep in range(1, cap + 1):
        available = np.ones(n, dtype=bool)
        for pos in range(n):
            candidates = np.flatnonzero(available)
            values = scores[bins[candidates]]
            if rng is not None and rng.random() < epsilon:
                i = int(rng.choice(candidates))
            else:
                i = int(candidates[np.argmax(values)])
            state = bins[i]
            before = remaining
            if diagnostics is not None and pos == 0:
                repeated = int(np.array_equal(previous, mismatch)) if sweep > 1 else 0
                previous = mismatch.copy()
                active_cycles = mismatch[graph['cycle_checks']].sum(axis=1) >= 2
                active_incidence = np.bincount(graph['cycle_variables'][active_cycles].ravel(), minlength=n)
                diagnostics.append(dict(sweep=sweep, qubit=i, bin=int(state),
                    tied_best=int(np.sum(values == values.max())),
                    unvisited_candidates=int(np.sum(table.visits[bins[candidates]] == 0)),
                    candidates=n, chosen_adjacent=float(features[i,0]),
                    mean_adjacent=float(features[:,0].mean()), chosen_belief=float(features[i,1]),
                    mean_belief=float(features[:,1].mean()), chosen_wider=float(features[i,2]),
                    mean_wider=float(features[:,2].mean()), mismatch_before=before,
                    repeated_sweep_start_pattern=repeated,
                    chosen_active_six_cycles=int(active_incidence[i]),
                    mean_active_six_cycles=float(active_incidence.mean()),
                    chosen_four_cycles=int(graph['cycles'][i]),
                    mean_four_cycles=float(np.mean(graph['cycles']))))
            old_bit = estimate[i]
            beliefs[i] = update_selected_variable(H, syndrome, prior, vm, cm, estimate, i,
                                                graph['checks_by_qubit'], graph['qubits_by_check'])
            if old_bit != estimate[i]:
                checks = graph['checks_by_qubit'][i]
                mismatch[checks] = 1 - mismatch[checks]
                remaining = int(mismatch.sum())
                features = candidate_features(graph, mismatch, beliefs, wider)
                bins = table.bins(features)
            else:
                mag = abs(beliefs[i])
                features[i,1] = mag / (1 + mag)
                belief_bin = np.searchsorted(table.edges[0], features[i,1])
                local_base = (state // (4 * table.width)) * 4
                bins[i] = (local_base + belief_bin) * table.width + state % table.width
            available[i] = False
            end = pos + 1 == n
            converged = end and remaining == 0
            terminal = converged or (end and sweep == cap)
            if rng is not None:
                reward = (before - remaining) / len(graph['checks_by_qubit'][i]) - .01/n + int(converged)
                future = 0 if terminal else scores[bins if end else bins[available]].max()
                table.q[state] += .1 * (reward + .95 * future - table.q[state])
                table.visits[state] += 1
            if terminal:
                return estimate, converged, sweep


def decode(prepared, shot, tables, cap, rng=None, epsilon=0, trace=None):
    data, graphs = prepared
    p = 2 * data['settings']['error_probability']/3
    row = {'shot': int(shot)}
    for comp, syn, stab in [('x','syndromes_z','H_X'), ('z','syndromes_x','H_Z')]:
        steps = [] if trace is not None else None
        est, conv, sweeps = component(graphs[comp], data[syn][shot], p, tables[comp],
                                      cap, rng, epsilon, steps)
        success = bool(check_success(data['errors_'+comp][shot], est, data[stab]))
        row.update({f'success_{comp}': success, f'converged_{comp}': conv, f'sweeps_{comp}': sweeps})
        if trace is not None:
            trace.extend(dict(r, shot=int(shot), component=comp, component_success=success,
                              component_converged=conv) for r in steps)
    sweeps = row['sweeps_x'] + row['sweeps_z']
    return dict(row, success=row['success_x'] and row['success_z'],
                converged=row['converged_x'] and row['converged_z'],
                total_component_sweeps=sweeps, variable_updates=sweeps * data['H_X'].shape[1])
