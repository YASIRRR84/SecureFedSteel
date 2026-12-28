"""Collect unmodified historical files locally; never generate study data."""
import argparse, csv, hashlib, json, shutil, sys
from pathlib import Path
SPLITS = ('train','validation','calibration','test')
CLIENTS = tuple(f'client_{i}' for i in range(1,6))
BATCHES = {
    'steelbench_federated/batch_20261121_125934': (690,267,133,270),
    'steelbench_federated/configuration_B_balanced_20261121_130529': (690,267,133,270),
    'steelbench_source_aware/batch_20261203_124908': (657,154,298,251)}
RESULTS = (
    'results/automated_poisoning/batch_20261120_130101',
    'results/securefedsteel_proposed/batch_20261121_095251',
    'results/securefedsteel_ablation/batch_20261121_101007',
    'results/securefedsteel_multiattack/batch_20261121_104102',
    'results/securefedsteel_steelbench/batch_20261121_142414',
    'results/securefedsteel_calibration_optimization/batch_20261203_111625',
    'results/securefedsteel_source_aware_training/batch_20261204_103110')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()
def rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.reader(f)
        if not next(reader,None): raise ValueError('empty CSV')
        return sum(1 for row in reader if any(x.strip() for x in row))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.home()/'SecureFedSteel')
    parser.add_argument('--data-root',type=Path,default=Path(r'E:\My Paper\Steel\Datasets'))
    parser.add_argument('--output',type=Path,default=Path.cwd()/'SecureFedSteel_original_evidence')
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists(): parser.error('Choose a new output directory; nothing overwritten.')
    out.mkdir(parents=True)
    payload=out/'review_before_public_upload'
    payload.mkdir()
    report={'copied':[],'missing':[],'warnings':[]}
    def copy(original,rel,expected=None):
        if not original.is_file():
            report['missing'].append(rel); return
        record={'relative_path':rel,'sha256':sha(original),'bytes':original.stat().st_size}
        if original.suffix.lower()=='.csv':
            try:
                record['rows']=rows(original)
                if expected is not None and record['rows']!=expected:
                    report['warnings'].append(f"{rel}: expected {expected}, found {record['rows']} records")
            except (ValueError,UnicodeError,csv.Error) as e:
                report['warnings'].append(f'{rel}: CSV check failed ({e})')
        dest=payload/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,dest)
        if sha(dest)!=record['sha256']: raise IOError(f'Copy hash mismatch: {rel}')
        report['copied'].append(record)
    for name,expected in [('NIMS Fatigue.csv',360),('steelbench_core_open.csv',1360)]:
        candidates=sorted(p for p in args.data_root.rglob(name) if p.is_file()) if args.data_root.is_dir() else []
        if not candidates:
            report['missing'].append('data/'+name)
        elif len({sha(p) for p in candidates})!=1:
            report['missing'].append('data/'+name)
            report['warnings'].append(f'Conflicting copies of {name}: narrow --data-root')
        else: copy(candidates[0],'data/'+name,expected)
    for name in CLIENTS+('global_test','client_summary'):
        rel=f'federated_data/{name}.csv'
        copy(args.project/rel,rel,72 if name=='global_test' else None)
    for batch,counts in BATCHES.items():
        copy(args.project/batch/'configuration.json',batch+'/configuration.json')
        for kind in ('raw_partitions','model_ready'):
            for name in SPLITS+CLIENTS:
                rel=f'{batch}/{kind}/{name}.csv'
                copy(args.project/rel,rel,counts[SPLITS.index(name)] if name in SPLITS else None)
        for f in sorted((args.project/batch).glob('*Audit*.xlsx')):
            copy(f,batch+'/'+f.name)
    for batch in RESULTS:
        folder=args.project/batch/'individual_runs'
        files=[p for p in sorted(folder.glob('*.csv')) if p.is_file() and ('interval' in p.name.lower() or 'predict' in p.name.lower())]
        if not files:
            report['warnings'].append(batch+': no record-level outputs found')
            if batch in RESULTS[-3:]: report['missing'].append(batch+'/individual_runs record-level outputs')
        for f in files: copy(f,batch+'/individual_runs/'+f.name)
    report['status']='INCOMPLETE_OR_REVIEW_REQUIRED' if report['missing'] or report['warnings'] else 'COLLECTED_NOT_SCIENTIFICALLY_VALIDATED'
    (out/'collection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['relative_path']}\n" for r in sorted(report['copied'],key=lambda r:r['relative_path'])),encoding='utf-8')
    print(f"Collected {len(report['copied'])}; missing {len(report['missing'])}; warnings {len(report['warnings'])}. Review before publishing.")
    return 1 if report['missing'] or report['warnings'] else 0
if __name__=='__main__': sys.exit(main())
