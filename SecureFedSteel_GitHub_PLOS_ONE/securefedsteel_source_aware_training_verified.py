"""SecureFedSteel — source-aware SteelBench training and conformal evaluation.

Requires preparation by securefedsteel_source_aware_validation.py and neighboring
securefedsteel_steelbench.py + securefedsteel_proposed.py. Does not modify inputs.

Windows PowerShell:
 .\\.venv\\Scripts\\python.exe -u securefedsteel_source_aware_training.py --quick
 .\\.venv\\Scripts\\python.exe -u securefedsteel_source_aware_training.py

Research caveats: NEW exploratory source-aware test split, not an independent
historical holdout; possible overlap with NIMS; pooled TRAINING-only feature
scaling is not end-to-end federated privacy; conditional conformal validity
requires calibration/test exchangeability. No post-hoc test optimization.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import random
from datetime import datetime
from collections import Counter, defaultdict, deque
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from securefedsteel_steelbench import (
    MLP, tensor_features, train_local, state_with_delta, trimmed_mean,
    poison, metrics, predict, proposed_aggregate
)

BASE = Path(__file__).resolve().parent
SPLITS = ('train', 'validation', 'calibration', 'test')
METHODS = ('FedAvg', 'Median', 'TrimmedMean', 'SecureFedSteel')
ATTACKS = ('sign_flip', 'model_replacement', 'gaussian_noise')
CAL_METHODS = ('Global', 'Normalized', 'SourceConditional')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--batch', type=Path, default=None, help='Source-aware prepared batch folder')
    p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--local-epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--attack-start', type=int, default=6)
    p.add_argument('--seeds', type=int, nargs='+', default=[11,21,42,52,62])
    p.add_argument('--attack-scales', type=float, nargs='+', default=[5.,10.])
    p.add_argument('--malicious-counts', type=int, nargs='+', default=[1,2])
    p.add_argument('--alpha', type=float, default=.10)
    p.add_argument('--min-source-cal', type=int, default=20)
    p.add_argument('--min-source-grades', type=int, default=2)
    p.add_argument('--clip-multiplier', type=float, default=2.0)
    p.add_argument('--lambda-distance', type=float, default=0.8)
    p.add_argument('--lambda-temporal', type=float, default=0.4)
    p.add_argument('--min-reliability', type=float, default=.10)
    p.add_argument('--max-client-weight', type=float, default=.40)
    p.add_argument('--max-distance-score', type=float, default=10.)
    p.add_argument('--max-temporal-score', type=float, default=2.)
    p.add_argument('--server-lr', type=float, default=1.)
    p.add_argument('--out-root', type=Path, default=BASE/'results'/'securefedsteel_source_aware_training')
    a = p.parse_args()
    if a.quick:
        a.seeds = [42]
        a.attack_scales = [5.]
        a.malicious_counts = [1]
        a.rounds = 3
        a.local_epochs = 2
        a.attack_start = 2
    if not (0 < a.alpha < 1) or a.rounds < 1 or a.local_epochs < 1:
        p.error('Check alpha, rounds, local_epochs')
    if a.min_source_cal < 1 or a.min_source_grades < 1:
        p.error('Minimum source size/grades must be positive')
    if a.max_client_weight < .20 or a.max_client_weight > 1.:
        p.error('With five clients max-client-weight must be in [0.20,1]')
    return a


def latest_batch():
    root = BASE/'steelbench_source_aware'
    batches = sorted((p for p in root.glob('batch_*') if p.is_dir()),
                     key=lambda p: p.stat().st_mtime)
    if not batches:
        raise FileNotFoundError(f'No source-aware prepared batch under {root}; run the preparation script first.')
    return batches[-1]


def csv_row_keys(path, ordered_columns):
    """Return exact serialized CSV records (all fields as text, no dtype inference).

    All raw source-aware files were written by a single pandas export routine.
    Reading with pandas can infer different dtypes in small client subsets,
    turning otherwise identical rows into different comparison keys.
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or set(reader.fieldnames) != set(ordered_columns):
            raise ValueError(f"Unexpected CSV columns in {path}")
        return [tuple(row[col] for col in ordered_columns) for row in reader]


def verify_source_aware_reconstruction(folder, raw, ready):
    """Verify pooled train == union of five clients using CSV row identity.

    Align model-ready records by their corresponding RAW CSV row, then
    compare transformed values numerically. This verifies both raw data and
    encoded data without assuming client row ordering or type inference.
    Fail closed on missing/extra records, duplicates or changed features.
    """
    raw_dir = folder / "raw_partitions"
    columns = list(raw["train"].columns)
    pooled_keys = csv_row_keys(raw_dir / "train.csv", columns)
    if len(pooled_keys) != len(raw["train"]):
        raise ValueError("Pooled raw CSV length mismatch")

    pool_locations = defaultdict(deque)
    for idx, key in enumerate(pooled_keys):
        pool_locations[key].append(idx)

    missing_clients = []
    encoded_differences = []
    matched = 0
    expected_cols = list(ready["train"].columns)
    for client_id in range(1, 6):
        name = f"client_{client_id}"
        client_keys = csv_row_keys(raw_dir / f"{name}.csv", columns)
        if len(client_keys) != len(raw[name]):
            raise ValueError(f"{name}: raw CSV length mismatch")
        if list(ready[name].columns) != expected_cols:
            raise ValueError(f"{name}: model-ready feature columns differ")
        if len(ready[name]) != len(client_keys):
            raise ValueError(f"{name}: encoded/raw row count mismatch")

        for row_idx, key in enumerate(client_keys):
            if not pool_locations[key]:
                missing_clients.append((name, row_idx, key[0:3]))
                continue
            pooled_idx = pool_locations[key].popleft()
            matched += 1
            pooled_vals = ready["train"].iloc[pooled_idx].to_numpy(dtype=float)
            client_vals = ready[name].iloc[row_idx].to_numpy(dtype=float)
            equal = np.isclose(pooled_vals, client_vals, rtol=1e-7,
                               atol=1e-5, equal_nan=False)
            if not np.all(equal):
                bad_cols = [expected_cols[j] for j in np.where(~equal)[0][:5]]
                encoded_differences.append((name, row_idx, pooled_idx, bad_cols))

    unassigned = sum(len(indices) for indices in pool_locations.values())
    if missing_clients or unassigned:
        raise ValueError(
            "RAW client reconstruction fails: "
            f"unmatched_client_rows={len(missing_clients)}, "
            f"unassigned_training_rows={unassigned}; "
            f"first_unmatched={missing_clients[:3]}. "
            "This is based on exact serialized CSV records, not pandas type inference. "
            "Do not suppress this check."
        )
    print(f"Raw training clients: PASS ({matched} unique row occurrences matched)",
          flush=True)

    if encoded_differences:
        raise ValueError(
            f"ENCODED client reconstruction fails for {len(encoded_differences)} "
            f"rows; examples={encoded_differences[:3]}. "
            "Inspect saved preprocessing and source files."
        )
    print(f"Encoded training clients: PASS ({matched} aligned feature vectors)",
          flush=True)

def load_data(folder):
    raw = {}
    ready = {}
    for name in (*SPLITS, *(f'client_{i}' for i in range(1,6))):
        raw[name] = pd.read_csv(folder/'raw_partitions'/f'{name}.csv')
        ready[name] = pd.read_csv(folder/'model_ready'/f'{name}.csv')
        if len(raw[name]) != len(ready[name]):
            raise ValueError(f'{name} raw/model_ready length mismatch')
    for name in SPLITS:
        if 'grade_id' not in raw[name] or 'source' not in raw[name]:
            raise ValueError(f'{name}: grade_id/source missing')
    grades = {s:set(raw[s]['grade_id'].astype(str)) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if not grades[a].isdisjoint(grades[b]):
                raise ValueError(f'Grade overlap {a}/{b}')
    if sum(len(raw[s]) for s in SPLITS) != 1360:
        print('WARNING: source-aware batch differs from earlier 1,360-row run')
    train_groups = [set(raw[f'client_{i}']['grade_id'].astype(str)) for i in range(1,6)]
    if any(not x for x in train_groups):
        raise ValueError('Empty training client')
    if set.union(*train_groups) != grades['train'] or sum(map(len,train_groups)) != len(grades['train']):
        raise ValueError('Client grade partition differs from training')
    verify_source_aware_reconstruction(folder, raw, ready)
    all_train = pd.concat([ready[f'client_{i}'] for i in range(1,6)],ignore_index=True)
    if list(all_train.columns) != list(ready['train'].columns):
        raise ValueError('Client encoded columns do not match')
    for name in ready:
        if list(ready[name].columns) != list(ready['train'].columns):
            raise ValueError(f'Encoded columns mismatch in {name}')
    cols = [c for c in ready['train'].columns if c not in ('tensile_strength','target_original')]
    if not cols:
        raise ValueError('No encoded input features')
    for name, frame in ready.items():
        if not np.isfinite(frame[cols+['target_original','tensile_strength']].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite prepared data in {name}')
    raw_y = ready['train']['target_original'].to_numpy(float)
    mean, std = float(np.mean(raw_y)), float(np.std(raw_y,ddof=0))
    if std <= 0 or not np.allclose((raw_y-mean)/std,ready['train']['tensile_strength'],atol=5e-5):
        raise ValueError('Target scaler inconsistent with prepared data')
    print('Prepared batch:',folder)
    print('Partitions:',{name:len(raw[name]) for name in SPLITS})
    print('Clients:',[len(raw[f'client_{i}']) for i in range(1,6)])
    print('Encoded features:',len(cols))
    return raw,ready,cols,mean,std


def create_batch(outroot):
    outroot.mkdir(parents=True,exist_ok=True)
    base = datetime.now().strftime('batch_%Y%m%d_%H%M%S')
    dest = outroot/base
    counter = 1
    while dest.exists():
        dest = outroot/f'{base}_{counter}'
        counter += 1
    (dest/'individual_runs').mkdir(parents=True)
    return dest


def finite_quantile(scores,alpha):
    arr = np.sort(np.asarray(scores,dtype=float))
    if not len(arr) or not np.all(np.isfinite(arr)):
        raise ValueError('Empty/nonfinite calibration scores')
    index = math.ceil((len(arr)+1)*(1-alpha))
    return float(arr[index-1]) if index <= len(arr) else float('inf')


def intervals(model, ready, raw, features, mean, std, args, seed):
    val, cal, test = (ready[k] for k in ('validation','calibration','test'))
    y_cal = cal['target_original'].to_numpy(float)
    y_test = test['target_original'].to_numpy(float)
    cal_pred = predict(model,cal,features,mean,std)
    test_pred = predict(model,test,features,mean,std)
    val_pred = predict(model,val,features,mean,std)
    val_abs = np.abs(val['target_original'].to_numpy(float)-val_pred)
    abs_cal = np.abs(y_cal-cal_pred)
    scale_model = RandomForestRegressor(n_estimators=80,min_samples_leaf=8,
                                         random_state=seed,n_jobs=1)
    scale_model.fit(val[features].to_numpy(float),val_abs)
    # Validation-only uncertainty model; no test labels or calibration labels used in fit.
    scales_cal = np.maximum(10.,scale_model.predict(cal[features].to_numpy(float)))
    scales_test = np.maximum(10.,scale_model.predict(test[features].to_numpy(float)))
    test_sources = raw['test']['source'].fillna('Unknown').astype(str).to_numpy()
    cal_sources = raw['calibration']['source'].fillna('Unknown').astype(str).to_numpy()
    q_global = finite_quantile(abs_cal,args.alpha)
    q_normal = finite_quantile(abs_cal/scales_cal,args.alpha)
    source_q = {}
    source_counts = {}
    for source in np.unique(cal_sources):
        sel = cal_sources == source
        grade_count = raw['calibration'].loc[sel,'grade_id'].astype(str).nunique()
        count = int(sel.sum())
        eligible = count >= args.min_source_cal and grade_count >= args.min_source_grades
        source_counts[source] = {'n':count,'grades':int(grade_count),'eligible':bool(eligible)}
        if eligible:
            source_q[source] = finite_quantile(abs_cal[sel],args.alpha)
    widths = {
        'Global': np.full(len(test),q_global),
        'Normalized': q_normal*scales_test,
        'SourceConditional': np.array([source_q.get(s,q_global) for s in test_sources])
    }
    results = []
    interval_tables = {}
    for method,half in widths.items():
        lower = test_pred-half
        upper = test_pred+half
        covered = (y_test >= lower)&(y_test <= upper)
        widths_full = upper-lower
        rec = {'Calibration_Method':method,'PICP':float(covered.mean()),
               'MPIW':float(widths_full.mean()),'Coverage_Gap':float(covered.mean()-(1-args.alpha)),
               'Calibration_N':len(cal)}
        results.append(rec)
        interval_tables[method]=pd.DataFrame({
            'Actual':y_test,'Predicted':test_pred,'Lower':lower,'Upper':upper,
            'Covered':covered.astype(int),'Width':widths_full,'Source':test_sources,
            'Steel_Family':raw['test']['steel_family'].fillna('Unknown').astype(str).to_numpy(),
            'Grade_ID':raw['test']['grade_id'].astype(str).to_numpy()})
    return results,interval_tables,source_counts


def run_scenario(ready,features,initial,seed,method,attack,scale,bad_count,args,mean,std):
    torch.manual_seed(seed)
    model=MLP(len(features))
    model.load_state_dict(copy.deepcopy(initial))
    clients=[tensor_features(ready[f'client_{i}'],features) for i in range(1,6)]
    sizes=[len(x[0]) for x in clients]
    bad=list(range(5-bad_count,5))
    previous=[None]*5
    stream_seed=seed*100000+int(scale*100)*10+bad_count+sum(map(ord,attack))
    rng=np.random.default_rng(stream_seed)
    rows=[]
    for rnd in range(1,args.rounds+1):
        current=copy.deepcopy(model.state_dict())
        honest=[train_local(current,xy,len(features),args) for xy in clients]
        honest_indices=[i for i in range(5) if i not in bad]
        ref_norm=float(torch.stack([torch.linalg.vector_norm(honest[i]) for i in honest_indices]).median())
        updates=[]
        for idx,delta in enumerate(honest):
            if attack!='none' and rnd>=args.attack_start and idx in bad:
                delta=poison(delta,attack,scale,rng,ref_norm)
            updates.append(delta)
        if method=='TrimmedMean':
            updated=state_with_delta(current,trimmed_mean(updates))
        else:
            method_mapping={'FedAvg':'fedavg','Median':'median','SecureFedSteel':'secure'}
            updated,_=proposed_aggregate(current,updates,sizes,method_mapping[method],previous,args)
        model.load_state_dict(updated)
        previous=[d.detach().clone() for d in updates]
        val_pred=predict(model,ready['validation'],features,mean,std)
        val_true=ready['validation']['target_original'].to_numpy(float)
        score=metrics(val_true,val_pred)
        rows.append({'Round':rnd,**{f'Val_{k}':v for k,v in score.items()}})
    final_pred=predict(model,ready['test'],features,mean,std)
    final_score=metrics(ready['test']['target_original'].to_numpy(float),final_pred)
    return model,final_score,rows


def write_summary(dest,finals,rounds,subgroups,source_audit,alpha):
    final=pd.DataFrame(finals)
    history=pd.DataFrame(rounds)
    subgroup=pd.DataFrame(subgroups)
    source=pd.DataFrame(source_audit)
    final.to_csv(dest/'scenario_metrics.csv',index=False)
    history.to_csv(dest/'validation_rounds.csv',index=False)
    if not subgroup.empty: subgroup.to_csv(dest/'subgroup_coverage.csv',index=False)
    if not source.empty: source.to_csv(dest/'source_calibration_availability.csv',index=False)
    if final.empty: return
    grouping=['Attack','Strength','Malicious_N','Aggregation','Calibration_Method']
    summ=final.groupby(grouping,dropna=False)[['MAE','RMSE','R2','PICP','MPIW']].agg(['mean','std']).reset_index()
    summ.columns=['_'.join(map(str,c)).rstrip('_') for c in summ.columns]
    summ.to_csv(dest/'statistical_summary.csv',index=False)
    wide=final.pivot_table(index=['Seed','Attack','Strength','Malicious_N','Aggregation'],
                            columns='Calibration_Method',values=['PICP','MPIW'],aggfunc='first')
    wide.columns=[f'{a}_{b}' for a,b in wide.columns]
    wide=wide.reset_index()
    wide.to_csv(dest/'paired_calibration.csv',index=False)
    with pd.ExcelWriter(dest/'SecureFedSteel_Source_Aware_Training.xlsx',engine='openpyxl') as writer:
        final.to_excel(writer,sheet_name='Scenario_Metrics',index=False)
        summ.to_excel(writer,sheet_name='Mean_Std',index=False)
        wide.to_excel(writer,sheet_name='Paired_Calibration',index=False)
        subgroup.to_excel(writer,sheet_name='Subgroup_Coverage',index=False)
        source.to_excel(writer,sheet_name='Calibration_Adequacy',index=False)
        history.to_excel(writer,sheet_name='Validation_Rounds',index=False)
    # Chart: clean PICP across methods; do not imply all sources have conditional coverage.
    clean=summ[summ['Attack']=='none']
    if not clean.empty:
        fig,ax=plt.subplots(figsize=(9,5))
        methods=list(CAL_METHODS)
        agg=list(METHODS)
        x=np.arange(len(agg))
        for j,method in enumerate(methods):
            values=[clean[(clean['Aggregation']==a)&(clean['Calibration_Method']==method)]['PICP_mean'].mean()*100 for a in agg]
            ax.bar(x+(j-1)*.23,values,width=.22,label=method)
        ax.axhline((1-alpha)*100,color='black',linestyle='--',linewidth=1,label=f'Nominal {(1-alpha)*100:.0f}%')
        ax.set_xticks(x,agg)
        ax.set_ylabel('Observed PICP (%)')
        ax.set_ylim(0,110)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(dest/'clean_coverage_comparison.png',dpi=220)
        plt.close(fig)


def main():
    args=parse_args()
    torch.set_num_threads(2)
    prepared=args.batch or latest_batch()
    raw,ready,features,mean,std=load_data(prepared)
    destination=create_batch(args.out_root)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update({'prepared_batch':str(prepared),'new_split':'Exploratory source-aware split, not old holdout',
                   'privacy':'Pooled training-only normalization; not private end-to-end FL',
                   'test_usage':'Report only; no model/interval tuning with test labels',
                   'source_fallback':f'Global if calibration <{args.min_source_cal} records or <{args.min_source_grades} grades',
                   'historical_warning':'NIMS overlap candidates; do not call independent external validation'})
    (destination/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('SECUREFEDSTEEL SOURCE-AWARE TRAINING',flush=True)
    print('Output:',destination,flush=True)
    cases=[('none',0.,0)]
    if args.quick: cases += [('sign_flip',5.,1)]
    else: cases += [(attack,strength,n) for attack in ATTACKS
                   for strength in args.attack_scales for n in args.malicious_counts]
    finals=[]; rounds=[]; subgroups=[]; source_audit=[]
    expected=len(args.seeds)*len(cases)*len(METHODS)
    for seed in args.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        initial=copy.deepcopy(MLP(len(features)).state_dict())
        for attack,strength,bad_count in cases:
            for method in METHODS:
                tag=f'seed{seed}_{attack}_scale{strength:g}_bad{bad_count}_{method}'
                model,base,history=run_scenario(ready,features,initial,seed,method,attack,strength,bad_count,args,mean,std)
                cal_results,intervals,src=intervals_for_model(model,ready,raw,features,mean,std,args,seed)
                for cm in cal_results:
                    entry={'Seed':seed,'Attack':attack,'Strength':strength,'Malicious_N':bad_count,
                           'Aggregation':method,**base,**cm}
                    finals.append(entry)
                    file=destination/'individual_runs'/f'{tag}_{cm["Calibration_Method"]}_intervals.csv'
                    table=intervals[cm['Calibration_Method']]
                    table.to_csv(file,index=False)
                    for dimension,column in [('Source','Source'),('Steel_Family','Steel_Family')]:
                        for g,group in table.groupby(column,dropna=False):
                            subgroups.append({'Seed':seed,'Attack':attack,'Strength':strength,'Malicious_N':bad_count,
                                              'Aggregation':method,'Calibration_Method':cm['Calibration_Method'],
                                              'Dimension':dimension,'Group':str(g),'N':len(group),
                                              'PICP':group['Covered'].mean(),'MPIW':group['Width'].mean()})
                    if cm['Calibration_Method']=='SourceConditional':
                        for s,information in src.items():
                            source_audit.append({'Seed':seed,'Attack':attack,'Strength':strength,'Malicious_N':bad_count,
                                                 'Aggregation':method,'Source':s,**information})
                rounds.extend([{'Seed':seed,'Attack':attack,'Strength':strength,'Malicious_N':bad_count,
                                'Aggregation':method,**row} for row in history])
                pd.DataFrame(finals).to_csv(destination/'scenario_metrics.csv',index=False)
                pd.DataFrame(rounds).to_csv(destination/'validation_rounds.csv',index=False)
                print(f'[{len(finals)//len(CAL_METHODS):03d}/{expected}] seed={seed} {method:14s} '
                      f'attack={attack:18s} strength={strength:g} bad={bad_count} '
                      f'MAE={base["MAE"]:.2f} globalPICP={cal_results[0]["PICP"]:.3f}',flush=True)
    write_summary(destination,finals,rounds,subgroups,source_audit,args.alpha)
    print('\nCOMPLETE: model scenarios',len(finals)//len(CAL_METHODS),'interval evaluations',len(finals))
    print('Workbook:',destination/'SecureFedSteel_Source_Aware_Training.xlsx')

# separate name avoids shadowing the intervals() function with its output mapping
intervals_for_model = intervals

if __name__=='__main__':
    main()
