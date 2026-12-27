import hashlib,json,statistics,itertools
from pathlib import Path
mean=statistics.mean
runs={(r['arch'],r['arm'],r['seed']):r for p in Path('.').glob('prim-*.json')for r in [json.loads(p.read_text())]}
assert len(runs)==18
for (arch,arm,seed),r in runs.items():
 p=Path(f'prim-{seed}-{arch}-{arm}.pt');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['checkpoint_sha']
def cf(r):
 tables={n:{tuple(x['key'][1:]):x for x in r['records'][n]}for n in ('7','13','17')};v=[]
 for n,m in itertools.combinations(tables,2):
  for k in tables[n].keys()&tables[m].keys():
   op,a,b=k;p=a+b if op=='+' else a*b
   if p%int(n)==p%int(m):continue
   x,y=tables[n][k],tables[m][k];v.append((x['full_ok']and y['full_ok'],x['composed_ok']and y['composed_ok']))
 return dict(pairs=len(v),native_both=mean(x[0]for x in v),external_both=mean(x[1]for x in v))
out={}
for arch in ('anc','attention'):
 d={}
 for arm in ('direct','mixed','curriculum'):
  rr=[runs[arch,arm,s]for s in (17,29,43)]
  d[arm]=dict(metrics={k:{f:mean(r['metrics'][k]['all'][f]for r in rr)for f in ('full_ok','raw_ok','teacher_ok','composed_ok','valid')}for k in rr[0]['metrics']},common={k:{f:mean(r['metrics'][k]['common'][f]for r in rr)for f in ('full_ok','raw_ok','teacher_ok','composed_ok') }for k in ('7','13','17')},per_seed_unseen=[mean(r['metrics'][n]['all']['full_ok']for n in ('7','13','17'))for r in rr],cf=[cf(r)for r in rr],task_counts=rr[0]['task_counts'])
 for seed in (17,29,43):
  rr=[runs[arch,arm,seed]for arm in ('direct','mixed','curriculum')]
  assert len({r['sample_hash']for r in rr})==len({r['split_hash']for r in rr})==1 and len({r['labels']for r in rr})==len({r['input_bytes']for r in rr})==1
 b=d['direct'];gate={}
 for arm in ('mixed','curriculum'):
  c=d[arm]
  gate[arm]=dict(seen=c['metrics']['seen']['full_ok']>=.95,within=c['metrics']['within']['full_ok']>=.8,unseen=all(c['metrics'][k]['full_ok']>=.8 for k in ('7','13','17')),gain=mean(c['metrics'][k]['full_ok']-b['metrics'][k]['full_ok']for k in ('7','13','17'))>=.15,each_seed=all(x>y for x,y in zip(c['per_seed_unseen'],b['per_seed_unseen'])))
 out[arch]=dict(arms=d,gate=gate)
r=list(runs.values());summary=dict(runs=len(r),updates=sum(x['steps']for x in r),input_bytes=sum(x['input_bytes']for x in r),labels=sum(x['labels']for x in r),examples=sum(x['examples']for x in r),arch=out)
Path('primitive-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
