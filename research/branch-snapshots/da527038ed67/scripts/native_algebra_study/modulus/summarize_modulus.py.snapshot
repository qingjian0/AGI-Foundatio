import json,statistics,hashlib,itertools
from pathlib import Path
mean=statistics.mean
def cf(r):
    tables={n:{tuple(x['key'][1:]):x for x in r['records'][n]}for n in ('7','13','17')}
    rows=[]
    for n,m in itertools.combinations(tables,2):
        for k in tables[n].keys() & tables[m].keys():
            o,a,b=k;p=a+b if o=='+' else a*b
            if p%int(n)==p%int(m):continue
            x,y=tables[n][k],tables[m][k];rows.append((x['answer_correct'] and y['answer_correct'],x['prediction']==y['prediction']))
    return dict(pairs=len(rows),both=mean(x[0]for x in rows),same_bytes=mean(x[1]for x in rows))
import sys
prefix=sys.argv[1] if len(sys.argv)>1 else 'mod'
runs={(r['arch'],r['arm'],r['seed']):r for p in Path('.').glob(prefix+'-*.json')for r in [json.loads(p.read_text())]}
assert len(runs)==18
for (arch,arm,seed),r in runs.items():assert hashlib.sha256(Path(f'{prefix}-{seed}-{arch}-{arm}.pt').read_bytes()).hexdigest()==r['checkpoint_sha']
out={}
for arch in ('anc','attention'):
    d={}
    for arm in ('direct','trace','answerfirst'):
        rr=[runs[arch,arm,s]for s in (17,29,43)]
        d[arm]=dict(answer={k:mean(r['metrics'][k]['all']['answer']for r in rr)for k in rr[0]['metrics']},exact={k:mean(r['metrics'][k]['all']['exact']for r in rr)for k in rr[0]['metrics']},common={k:mean(r['metrics'][k]['common_operands']['answer']for r in rr)for k in ('7','13','17')},per_seed_unseen=[mean(r['metrics'][n]['all']['answer']for n in ('7','13','17'))for r in rr],cf= [cf(r)for r in rr],valid={k:mean(r['metrics'][k]['all']['valid']for r in rr)for k in rr[0]['metrics']},label_count=rr[0]['supervised_labels'])
        if prefix=='cont':
            d[arm]['teacher_remainder']={k:mean(r['teacher'][k]['teacher_remainder']for r in rr)for k in rr[0]['teacher']}
            if arm!='direct':d[arm]['teacher_raw']={k:mean(r['teacher'][k]['teacher_raw']for r in rr)for k in rr[0]['teacher']}
    for seed in (17,29,43):
        rs=[runs[arch,arm,seed]for arm in ('direct','trace','answerfirst')]
        assert len({r['sample_hash']for r in rs})==1 and len({r['split_hash']for r in rs})==1
    b=d['direct'];c=d['trace'];checks=dict(unseen=all(c['answer'][n]>=.8 for n in ('7','13','17')),gain=mean(c['answer'][n]-b['answer'][n]for n in ('7','13','17'))>=.15,all_seeds_positive=all(x>y for x,y in zip(c['per_seed_unseen'],b['per_seed_unseen'])),seen=c['answer']['seen']>=.95,within=c['answer']['within']>=.8)
    out[arch]=dict(arms=d,gate=checks,promoted=all(checks.values()))
total=dict(runs=len(runs),updates=sum(r['steps']for r in runs.values()),examples=sum(r['examples']for r in runs.values()),inputs=sum(r['input_bytes']for r in runs.values()),padded=sum(r['padded_elements']for r in runs.values()),labels=sum(r['supervised_labels']for r in runs.values()),arch=out)
Path(prefix+'-summary.json').write_text(json.dumps(total,indent=2));print(json.dumps(total,indent=2))
