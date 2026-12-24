import json,statistics,hashlib,random
from pathlib import Path
mean=statistics.mean
runs={(r['arch'],r['seed']):r for p in Path('.').glob('feedback-[0-9]*-*.json') for r in [json.loads(p.read_text())]}
assert len(runs)==6
for (arch,s),r in runs.items():
 for stage,k in [('initial','initial_sha'),('revised','revision_sha')]:
  assert hashlib.sha256(Path(f'{stage}-{s}-{arch}.pt').read_bytes()).hexdigest()==r[k]
 assert len({x['id']for x in r['raw']['within']['A']})==len(r['raw']['within']['A'])
 for sp in r['raw']:
  for i,first in enumerate(r['raw'][sp]['A']):
   assert all(r['raw'][sp][a][i]['A']==first['guess']and r['raw'][sp][a][i]['id']==first['id']for a in 'BCD')
assert len({v['split_hash'] for v in runs.values()})==1
out={}
for arch in ('anc','attention'):
 rr=[runs[arch,s]for s in (17,29,43)]
 d={}
 for sp in ('train','within','shift'):
  a={arm:{k:mean(r['metrics'][sp][arm][k]for r in rr)for k in ('accuracy','valid','public_consistency','average_version_space','symbolic_accuracy')}for arm in 'ABCD'}
  for arm in 'BCD':
   corrected=sum(r['metrics'][sp][arm]['corrected']for r in rr);spoiled=sum(r['metrics'][sp][arm]['spoiled']for r in rr)
   n=sum(r['metrics'][sp]['A']['n']for r in rr);initial_correct=sum(sum(x['correct']for x in r['raw'][sp]['A'])for r in rr)
   a[arm].update(corrected=corrected,spoiled=spoiled,corrected_fraction=corrected/max(n-initial_correct,1),spoil_fraction=spoiled/max(initial_correct,1))
   rows=[x for r in rr for x in r['raw'][sp][arm]]
   for label,subset in [('unique',[x for x in rows if x['version_space']==1]),('ambiguous',[x for x in rows if x['version_space']>1])]:
    a[arm][label]=dict(n=len(subset),accuracy=mean(x['correct']for x in subset)if subset else None)
  # Matched within-seed deltas, no pseudo independent rows from combining overlapping seeds.
  per=[dict(seed=r['seed'],C_B=r['metrics'][sp]['C']['accuracy']-r['metrics'][sp]['B']['accuracy'],C_D=r['metrics'][sp]['C']['accuracy']-r['metrics'][sp]['D']['accuracy'])for r in rr]
  # Cluster bootstrap by unique task IDs; average paired differences over the three model seeds.
  each=[mean(int(r['raw'][sp]['C'][i]['correct'])-int(r['raw'][sp]['B'][i]['correct'])for r in rr)for i in range(len(rr[0]['raw'][sp]['A']))]
  rng=random.Random(123);boot=sorted(mean(rng.choices(each,k=len(each)))for _ in range(2000))
  d[sp]=dict(arms=a,per_seed=per,task_cluster_C_B_CI95=[boot[50],boot[1949]],gate=dict(gain=a['C']['accuracy']-a['B']['accuracy']>=.10,selection=a['C']['accuracy']-a['D']['accuracy']>=.03,each=all(z['C_B']>0 and z['C_D']>0 for z in per),absolute=a['C']['accuracy']>=.80,spoil=a['C']['spoil_fraction']<=.05))
 out[arch]=d
rr=list(runs.values());r=dict(runs=len(rr)*2,models=len(rr),updates=sum(x['initial_steps']+x['revision_steps']for x in rr),processed_input_bytes=sum(x['processed_input_bytes']for x in rr),labels=sum(x['supervised_labels']for x in rr),padded_elements=sum(x['padded_elements']for x in rr),arch=out)
Path('feedback-summary.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
