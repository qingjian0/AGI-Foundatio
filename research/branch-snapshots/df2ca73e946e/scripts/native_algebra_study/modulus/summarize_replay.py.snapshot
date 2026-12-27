import json,statistics,hashlib,random
from pathlib import Path
import study_primitive_curriculum as p
train,*_=p.prev.split();mean=statistics.mean
out={}
for arch in ('anc','attention'):
 rr=[]
 for seed in (17,29,43):
  mid=json.load(open(f'mid-{seed}-{arch}-curriculum.json'));full=json.load(open(f'prim-{seed}-{arch}-curriculum.json'));replay=json.load(open(f'replay-{seed}-{arch}-curriculum.json'))
  assert replay['base_sha']==mid['checkpoint_sha'] and mid['losses']==full['losses'][:800]
  rng=random.Random(seed+71429);order=list(range(len(train)));rng.shuffle(order);ptr=0;d=hashlib.sha256()
  for step in range(1600):
   ii=[]
   while len(ii)<32:
    if ptr==len(order):rng.shuffle(order);ptr=0
    ii.append(order[ptr]);ptr+=1
   if step>=800:d.update(json.dumps([train[i]for i in ii]).encode())
  assert d.hexdigest()==replay['sample_hash']
  assert hashlib.sha256(Path(f'replay-{seed}-{arch}-curriculum.pt').read_bytes()).hexdigest()==replay['checkpoint_sha']
  rr.append((mid,full,replay))
 out[arch]={k:{a:[mean(z[i]['metrics'][k]['all'][a]for z in rr)for i in range(3)]for a in ('full_ok','raw_ok','teacher_ok','composed_ok')}for k in ('seen','within','7','13','17')}
Path('replay-summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
