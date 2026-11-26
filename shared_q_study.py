"""Train and evaluate the shared tables against the archived paired experiments."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shared_q import Table, calibrate, decode, load_tables, prepare, save_tables
from rl_model import check_dataset, decode_one_shot
from rl_results import load_model, save_csv, save_json, save_sources, summarize_results


D_BATCH = Path('results/part_d_batch_final_20261119_172510_810895')
E_BATCH = Path('results/part_e_final_v1')
C_BATCH = Path('results/part_c_mixed_final_20261119_165801_147734')
CONTROLS = ('mixed_full', 'mixed_local_only', 'bb72_only')
RATES = (.02, .06, .10)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def train(mode='final', d_batch=D_BATCH):
    if mode not in ('smoke', 'final'):
        raise ValueError('Choose smoke or final.')
    batch = Path(d_batch)
    run = Path('results') / ('shared_q_' + mode + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    seeds = [5001] if mode == 'smoke' else [5001, 5002]
    epochs = 1 if mode == 'smoke' else 4
    cap = 50  # same stopping budget even in the small paired check
    settings = dict(mode=mode, d_batch=batch.as_posix(), seeds=seeds, epochs=epochs, cap=cap,
                    alpha=.1, gamma=.95, epsilon=[.8,.05], step_cost=.01, terminal_bonus=1.,
                    tie_rule='first eligible index', calibration_seed=847,
                    selection='minimum BB72 validation LER, then mean total sweeps',
                    training_counts='first 2 per stratum in smoke, all archived shots in final')
    save_sources(run/'source', ['shared_q.py','shared_q_study.py','neural_scheduler.py','transfer_study.py'])
    def load_split(names, limit):
        split = []
        for path in names:
            data, graphs = prepare(path)
            if limit:
                for key in ('errors_x','errors_z','syndromes_x','syndromes_z'):
                    data[key] = data[key][:limit]
            split.append((data, graphs))
            provenance[path.name] = dict(sha256=digest(path), **data['settings'])
        return split
    provenance = {}
    paths = lambda prefix, codes: [batch/'data'/f'{prefix}_bb{n}_p{round(p*100):02d}.npz'
                                   for n in codes for p in RATES]
    limit = 2 if mode == 'smoke' else None
    mixed = load_split(paths('train', [72,90]), limit)
    single = load_split(paths('train_single', [72]), limit and 2*limit)
    valid = load_split(paths('validation', [72]), limit)
    settings['datasets'] = provenance
    save_json(settings, run/'settings.json')
    history = []
    for control in CONTROLS:
        training = single if control == 'bb72_only' else mixed
        edges = calibrate(training)
        ids = [(d,i) for d,(data,_) in enumerate(training) for i in range(len(data['errors_x']))]
        for seed in seeds:
            target = run/f'seed_{seed}'/control
            target.mkdir(parents=True)
            tables = {c:Table(edges,control != 'mixed_local_only') for c in 'xz'}
            best = (float('inf'),float('inf'))
            rng = np.random.default_rng(seed)
            for epoch in range(epochs):
                failures = 0
                for j, k in enumerate(rng.permutation(len(ids))):
                    d,i = ids[k]
                    progress = (epoch*len(ids)+j)/max(1,epochs*len(ids)-1)
                    result = decode(training[d],i,tables,cap,rng,.8-.75*progress)
                    failures += int(not result['success'])
                rows = [decode(v,i,tables,cap) for v in valid for i in range(len(v[0]['errors_x']))]
                score = (float(np.mean([not r['success'] for r in rows])),
                         float(np.mean([r['total_component_sweeps'] for r in rows])))
                if score < best:
                    save_tables(target/'selected.npz', tables)
                    save_json(dict(epoch=epoch+1,validation_ler=score[0],mean_sweeps=score[1]),
                              target/'selected.json')
                    best = score
                history.append(dict(control=control,seed=seed,epoch=epoch+1,train_ler=failures/len(ids),
                                    validation_ler=score[0],validation_sweeps=score[1]))
                save_csv(history,run/'history.csv')
                print(control, seed, epoch+1, 'validation LER', round(score[0],4), flush=True)
    lookup = []
    for path in sorted(run.glob('seed_*/*/selected.npz')):
        for comp,t in load_tables(path).items():
            for state,score in enumerate(t.frozen_scores()):
                lookup.append(dict(seed=path.parent.parent.name,control=path.parent.name,
                    component=comp,adjacent_count=state//(4*t.width),belief_bin=(state//t.width)%4,
                    wider_bin=state%t.width,visits=int(t.visits[state]),q=float(t.q[state]),
                    frozen_score=float(score),belief_edges=t.edges[0].tolist(),wider_edges=t.edges[1].tolist()))
    save_csv(lookup,run/'selected_tables.csv')
    save_json({'complete':True},run/'training_complete.json')
    return run


def pair(a,b):
    a = sorted(a,key=lambda r:r['shot'])
    b = sorted(b,key=lambda r:r['shot'])
    if [r['shot'] for r in a] != list(range(len(b))) or [r['shot'] for r in b] != list(range(len(a))):
        raise ValueError('Shot IDs must match exactly once in both arms.')
    wins = sum(x['success'] and not y['success'] for x,y in zip(a,b))
    losses = sum(y['success'] and not x['success'] for x,y in zip(a,b))
    return dict(shots=len(a), first_only_success=wins, second_only_success=losses,
                ler_difference=(losses-wins)/len(a))


def one_setting(job):
    run, part, source, c_batch, code, rate, settings = job
    name = f'bb{code}_p{round(100*rate):02d}'
    folder = source/name
    target = run/part/name
    raw = folder/'results.csv'
    dataset_path = folder/'test_data.npz'
    seeds = settings['seeds']
    paths = {(seed,c):run/f'seed_{seed}'/c/'selected.npz' for seed in seeds for c in CONTROLS}
    specialist = c_batch/f'bb{code}'/'mixed'/'selected_model.npz'
    include_c = part == 'E' and round(rate*100) in (2,4,6,8,10)
    evidence = {str(p):digest(p) for p in [raw,dataset_path,*paths.values()]+([specialist] if include_c else [])}
    if (target/'complete.json').exists() and read_json(target/'complete.json') == evidence:
        return target
    prepared = prepare(dataset_path)
    data = prepared[0]
    if data['settings']['code_size'] != code or not np.isclose(data['settings']['error_probability'],rate):
        raise ValueError('Unexpected test setting.')
    count = 2 if settings['mode']=='smoke' else len(data['errors_x'])
    arms = defaultdict(list)
    for r in read_rows(raw):
        i = int(r['shot'])
        seed = int(r['training_seed']) if r['training_seed'] else 0
        if i < count and (not seed or seed in seeds):
            if any(r[k] not in ('True','False') for k in ('success','converged')):
                raise ValueError('Unrecognized boolean in reference data.')
            arms[(seed,r['schedule'])].append(dict(shot=i, schedule=r['schedule'],
                success=r['success']=='True',converged=r['converged']=='True',
                total_component_sweeps=int(r['total_component_sweeps']),variable_updates=int(r['variable_updates'])))
    if include_c:
        model, meta = load_model(specialist)
        check_dataset(model,data)
        if meta['max_sweeps'] != settings['cap']:
            raise ValueError('Specialist sweep cap mismatch.')
        for i in range(count):
            r = decode_one_shot(data,i,model,settings['cap'])
            arms[(0,'C_specialist')].append(dict(r,shot=i,schedule='C_specialist'))
    trace, raw_q, timing = [], [], []
    for (seed,control), path in paths.items():
        tables = load_tables(path)
        label = 'table_'+control
        start = perf_counter()
        for i in range(count):
            steps = [] if i < 8 else None
            r = dict(decode(prepared,i,tables,settings['cap'],trace=steps),schedule=label)
            arms[(seed,label)].append(r)
            raw_q.append(dict(r,training_seed=seed))
            for step in steps or []:
                trace.append(dict(step,training_seed=seed,schedule=label))
        timing.append(dict(training_seed=seed,schedule=label,seconds=perf_counter()-start,shots=count))
    fields = dict(code_size=code, rate=rate,graph='familiar' if code in (72,90) else 'unseen',
                  rate_status='familiar' if rate in RATES else 'interpolation' if .02<rate<.10 else 'extrapolation')
    summaries,pairs = [],[]
    for (seed,label),rows in arms.items():
        if sorted(r['shot'] for r in rows)!=list(range(count)):
            raise ValueError(f'Incomplete results for {label}')
        summaries.append(dict(summarize_results(rows)[0],training_seed=seed,**fields))
    for seed in seeds:
        main = arms[(seed,'table_mixed_full')]
        required = [(0,s) for s in ('flooding','fixed_serial','random_serial')]+[(seed,'mixed_full')]
        if part=='E':
            required.append((0,'max_adjacent_mismatch'))
        if any(key not in arms for key in required):
            raise ValueError('Missing archived comparator.')
        for (s,label),rows in arms.items():
            if s in (0,seed) and label!='table_mixed_full':
                pairs.append(dict(pair(main,rows),training_seed=seed,comparator=label,**fields))
    for filename,records in [('results',raw_q),('summary',summaries),('paired',pairs),
                             ('sweep_starts',trace),('timing',timing)]:
        save_csv(records,target/(filename+'.csv'))
    save_json(evidence,target/'complete.json')
    return target


def evaluate(run, part, workers=1, e_batch=E_BATCH, c_batch=C_BATCH):
    run = Path(run)
    if part not in ('D','E') or not (run/'training_complete.json').exists():
        raise ValueError('Select a completed shared-table training run and part D or E.')
    settings = read_json(run/'settings.json')
    source = Path(settings['d_batch'])/'test' if part=='D' else Path(e_batch)
    if part=='E' and read_json(source/'settings.json')['max_sweeps_per_component'] != settings['cap']:
        raise ValueError('E sweep cap mismatch.')
    codes,rates = ([72,90],RATES) if part=='D' else ([72,90,108,144,288],[i/100 for i in range(1,21)])
    if settings['mode']=='smoke':
        codes,rates = ([72],[.06]) if part=='D' else ([72,108],[.08])
    jobs = [(run,part,source,Path(c_batch),n,p,settings) for n in codes for p in rates]
    if workers==1:
        folders = []
        for job in jobs:
            folders.append(one_setting(job))
            print(part,folders[-1].name,flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            folders = list(pool.map(one_setting,jobs))
    for name in ('summary','paired','timing'):
        rows = [row for folder in folders for row in read_rows(folder/(name+'.csv'))]
        save_csv(rows,run/part/('all_'+name+'.csv'))
    groups = defaultdict(lambda:np.zeros(3,dtype=np.int64))
    for row in read_rows(run/part/'all_paired.csv'):
        key = tuple(row[k] for k in ('training_seed','comparator','graph','rate_status'))
        groups[key] += [int(row[k]) for k in ('shots','first_only_success','second_only_success')]
    save_csv([dict(training_seed=k[0],comparator=k[1],graph=k[2],rate_status=k[3],
                   shots=int(n),first_only_success=int(w),second_only_success=int(l),
                   ler_difference=float((l-w)/n)) for k,(n,w,l) in groups.items()],
             run/part/'transfer_groups.csv')
    return run/part


def plot_results(directory, comparator='random_serial'):
    """One paired curve per fit, plus matched LER and convergence panels."""
    import matplotlib.pyplot as plt
    directory = Path(directory)
    paired = [r for r in read_rows(directory/'all_paired.csv') if r['comparator']==comparator]
    summaries = read_rows(directory/'all_summary.csv')
    codes = sorted({int(r['code_size']) for r in paired})
    fig,axes = plt.subplots(3,len(codes),squeeze=False,sharex='col',
                            figsize=(max(7,len(codes)*3.3),8),layout='constrained')
    for k,n in enumerate(codes):
        subset = [r for r in summaries if int(r['code_size'])==n]
        for label in ('random_serial','fixed_serial','flooding','mixed_full','table_mixed_full'):
            for seed in sorted({r['training_seed'] for r in subset if r['schedule']==label}):
                group = sorted((r for r in subset if r['schedule']==label and r['training_seed']==seed),
                               key=lambda r:float(r['rate']))
                line = label if seed=='0' else f'{label} {seed}'
                for ax,metric in zip(axes[:2,k],('failure_rate','convergence_rate')):
                    ax.plot([float(r['rate']) for r in group],[float(r[metric]) for r in group],
                            marker='.',label=line)
        for seed in sorted({r['training_seed'] for r in paired}):
            rows = sorted((r for r in paired if int(r['code_size'])==n and r['training_seed']==seed),
                          key=lambda r:float(r['rate']))
            axes[2,k].plot([float(r['rate']) for r in rows],[100*float(r['ler_difference']) for r in rows],
                           marker='o',label=seed)
        axes[2,k].axhline(0,color='gray',lw=.8)
        axes[2,k].set_xlabel('Physical error probability')
        axes[0,k].set_title(f'BB{n}')
    for ax,title in zip(axes[:,0],['Logical error rate','Convergence fraction',
                                    f'Table minus {comparator}\nLER (percentage points)']):
        ax.set_ylabel(title)
    axes[0,-1].legend(fontsize=7)
    axes[2,-1].legend(title='Training seed',fontsize=7)
    fig.savefig(directory/f'comparison_{comparator}.png',dpi=160)
    return fig


def interpret(directory):
    """Aggregate sampled sweep starts; report conditioning and sample denominators."""
    directory = Path(directory)
    groups = defaultdict(list)
    for path in sorted(directory.glob('bb*_p*/sweep_starts.csv')):
        code,rate = path.parent.name.split('_p')
        for row in read_rows(path):
            key = (code,int(rate)/100,row['training_seed'],row['schedule'],row['component_success'])
            groups[key].append(row)
    report = []
    for (code,rate,seed,policy,success),rows in groups.items():
        r = dict(code=code,rate=rate,training_seed=seed,policy=policy,
                 component_success=success,sampled_sweep_starts=len(rows))
        r['tie_fraction'] = float(np.mean([int(s['tied_best'])>1 for s in rows]))
        r['unvisited_candidate_fraction'] = sum(int(s['unvisited_candidates']) for s in rows)/sum(
            int(s['candidates']) for s in rows)
        r['repeated_fraction'] = float(np.mean([int(s['repeated_sweep_start_pattern']) for s in rows]))
        for feature in ('adjacent','belief','wider','four_cycles','active_six_cycles'):
            r[feature+'_chosen_minus_available'] = float(np.mean([
                float(s['chosen_'+feature])-float(s['mean_'+feature]) for s in rows]))
        report.append(r)
    save_csv(report,directory/'feature_diagnostics.csv')
    return report
