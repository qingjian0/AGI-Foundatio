"""Paired native byte-model code-comparator revisions with disjoint public/hidden checks.
Study-only synthetic compact task language. No external pretrained weights.
"""
import argparse,hashlib,itertools,json,operator,os,random,re,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import train_trace as base

OPS={'a':operator.lt,'b':operator.le,'c':operator.gt,'d':operator.ge,'e':operator.eq,'f':operator.ne}
KINDS=('C','F','L') # count, first, last
SIGN={'a':{-1},'b':{-1,0},'c':{1},'d':{0,1},'e':{0},'f':{-1,1}}
def sha(b):return hashlib.sha256(b).hexdigest()
def exec_candidate(kind,op,arr,t):
 z=[i for i,v in enumerate(arr)if OPS[op](v,t)]
 return len(z) if kind=='C' else (z[0 if kind=='F' else -1] if z else -1)
def reference(kind,op,arr,t):
 # Independent sign-table evaluator; no candidate implementation invoked.
 count=0;first=-1;last=-1
 for i,v in enumerate(arr):
  sign=(1 if v>t else -1 if v<t else 0)
  if sign in SIGN[op]:
   count+=1
   if first==-1:first=i
   last=i
 return count if kind=='C' else first if kind=='F' else last
def enc_num(x):return f'{x:+02d}'
def enc_case(arr,t,y):return ''.join(enc_num(x)for x in arr)+enc_num(t)+str(y+1)
def initial_prompt(task):return task['kind']+'|'+enc_case(*task['initial'])+'|P='
def candidates(kind,cases):
 return [o for o in OPS if all(exec_candidate(kind,o,arr,t)==y for arr,t,y in cases)]
def gen():
 rng=random.Random(24121549);seen=set();out={}
 for name,rep,domain in [('within',24,tuple(range(-3,4))),('shift',24,(-8,-7,-6,-5,5,6,7,8)),('train',140,tuple(range(-3,4)))]:
  rows=[]
  for kind in KINDS:
   for op in OPS:
    for j in range(rep):
     for tries in range(100000):
      arr=tuple(rng.choices(domain,k=3));t=rng.choice(domain);y=reference(kind,op,arr,t);initial=(arr,t,y)
      task=dict(kind=kind,op=op,initial=initial)
      p=initial_prompt(task)
      if p in seen or len(candidates(kind,[initial]))<2:continue
      pool=[];poolkeys={(arr,t)}
      while len(pool)<8:
       a=tuple(rng.choices(domain,k=3));b=rng.choice(domain)
       if (a,b)in poolkeys:continue
       poolkeys.add((a,b));pool.append((a,b,reference(kind,op,a,b)))
      task['public_pool']=pool;task['id']=sha(p.encode());seen.add(p);rows.append(task);break
     else:raise RuntimeError('unable to find unique initial prompt')
  rng.shuffle(rows);out[name]=rows
 return out
def feedback(task,guess,arm):
 if arm=='B':return None
 pool=task['public_pool'];kind=task['kind']
 if arm=='C' and guess in OPS:
  c=next((x for x in pool if exec_candidate(kind,guess,x[0],x[1])!=x[2]),pool[0])
 else:c=pool[0]
 actual=exec_candidate(kind,guess,c[0],c[1])if guess in OPS else None
 return c,actual
def revise_prompt(task,guess,arm):
 fb=feedback(task,guess,arm)
 evidence='?'*10 if fb is None else enc_case(*fb[0])+('?' if fb[1] is None else str(fb[1]+1))
 return initial_prompt(task)+guess+'!|E='+evidence+'|P='
def grade(task,guess):
 if guess not in OPS:return False
 # Independent hidden tests. Thresholds ±9 never in public input domains.
 for n in range(4):
  for arr in itertools.product((-9,0,9),repeat=n):
   for t in (-9,9):
    if exec_candidate(task['kind'],guess,arr,t)!=reference(task['kind'],task['op'],arr,t):return False
 return True
def batch(prompts,targets,width=40):
 X=torch.zeros(len(prompts),width,dtype=torch.long);Y=torch.full_like(X,-100)
 for i,(p,t) in enumerate(zip(prompts,targets,strict=True)):
  p=p.encode();t=(t+'!').encode();assert len(p)+1<=width
  X[i,:len(p)+1]=torch.tensor(list(p+t[:1]));Y[i,len(p)-1:len(p)+1]=torch.tensor(list(t))
 return X,Y
@torch.no_grad()
def generate(m,ps):
 m.eval();result=[]
 for i in range(0,len(ps),128):
  p=ps[i:i+128];L=len(p[0]);assert all(len(x)==L for x in p)
  x=torch.tensor([list(z.encode())+[0]for z in p]);z=m(x[:,:L])[0][:,-1].argmax(-1);x[:,L]=z;stop=m(x)[0][:,-1].argmax(-1)
  result.extend(chr(int(a)) if int(a) in list(map(ord,OPS)) and int(b)==33 else '?' for a,b in zip(z,stop))
 return result
def score(tasks,guesses,initial=None,arm='A'):
 rows=[]
 for t,g in zip(tasks,guesses,strict=True):
  a=initial[len(rows)] if initial is not None else g
  fb=feedback(t,a,arm) if arm!='A' else None
  public=[t['initial']]+([fb[0]]if fb else [])
  poss=candidates(t['kind'],public);assert t['op']in poss
  rows.append(dict(id=t['id'],kind=t['kind'],target=t['op'],guess=g,A=a,initial_correct=grade(t,a),correct=grade(t,g),public_consistent=g in poss,version_space=len(poss),symbolic_correct=grade(t,poss[0]),feedback=fb))
 return dict(n=len(rows),accuracy=statistics.mean(r['correct']for r in rows),valid=statistics.mean(r['guess']in OPS for r in rows),public_consistency=statistics.mean(r['public_consistent']for r in rows),average_version_space=statistics.mean(r['version_space']for r in rows),symbolic_accuracy=statistics.mean(r['symbolic_correct']for r in rows),corrected=sum(not r['initial_correct']and r['correct']for r in rows),spoiled=sum(r['initial_correct']and not r['correct']for r in rows)),rows
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('--initial-steps',type=int,default=800);p.add_argument('--revision-steps',type=int,default=1000);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
 data=gen();train=data['train'];m=base.build(a.arch);opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);rng=random.Random(a.seed+551)
 d=hashlib.sha256();losses=[];start=time.perf_counter();inputs=0;labels=0;order=list(range(len(train)));rng.shuffle(order);ptr=0
 def take(n):
  nonlocal ptr
  ids=[]
  while len(ids)<n:
   if ptr==len(order):rng.shuffle(order);ptr=0
   ids.append(order[ptr]);ptr+=1
  return ids
 def update(ps,ts):
  nonlocal inputs,labels
  m.train();x,y=batch(ps,ts);opt.zero_grad(set_to_none=True);z=m(x)[0];loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();inputs+=sum(len(p)+1 for p in ps);labels+=2*len(ps);losses.append(float(loss.detach()))
 for step in range(a.initial_steps):
  ids=take(32);d.update(bytes().join(i.to_bytes(4,'little')for i in ids));update([initial_prompt(train[i])for i in ids],[train[i]['op']for i in ids])
  if (step+1)%200==0:print(a.seed,a.arch,'initial',step+1,losses[-1],flush=True)
 # Freeze initial answers for both training revision and all heldout interventions.
 initial={k:generate(m,[initial_prompt(t)for t in rows])for k,rows in data.items()}
 ck=Path(f'initial-{a.seed}-{a.arch}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler=rng.getstate(),order=order,pointer=ptr,step=a.initial_steps),ck)
 initial_metrics={k:score(rows,initial[k])[0]for k,rows in data.items()}
 for g in opt.param_groups:g['lr']=.0015
 for step in range(a.revision_steps):
  ids=take(32);arms=[('B','C','D')[(step+j)%3]for j in range(32)]
  d.update(bytes().join(i.to_bytes(4,'little')for i in ids));d.update(''.join(arms).encode())
  update([revise_prompt(train[i],initial['train'][i],arm)for i,arm in zip(ids,arms)], [train[i]['op']for i in ids])
  if (step+1)%200==0:print(a.seed,a.arch,'revise',step+1,losses[-1],flush=True)
 # Paired intervention: same initial answer A and same revision weights, no hidden answer in prompt.
 metrics={};raw={}
 for k,rows in data.items():
  metrics[k]={};raw[k]={}
  for arm in ('A','B','C','D'):
   guesses=initial[k] if arm=='A' else generate(m,[revise_prompt(t,g,arm)for t,g in zip(rows,initial[k])])
   metrics[k][arm],raw[k][arm]=score(rows,guesses,initial[k],arm)
 path=Path(f'revised-{a.seed}-{a.arch}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler=rng.getstate(),step=a.initial_steps+a.revision_steps),path)
 r=dict(seed=a.seed,arch=a.arch,parameters=sum(p.numel()for p in m.parameters()),initial_steps=a.initial_steps,revision_steps=a.revision_steps,processed_input_bytes=inputs,supervised_labels=labels,padded_elements=40*32*(a.initial_steps+a.revision_steps),split_hash=sha(json.dumps(data,sort_keys=True).encode()),sample_hash=d.hexdigest(),initial_sha=sha(ck.read_bytes()),revision_sha=sha(path.read_bytes()),initial_metrics=initial_metrics,metrics=metrics,raw=raw,losses=losses,seconds=time.perf_counter()-start)
 Path(f'feedback-{a.seed}-{a.arch}.json').write_text(json.dumps(r,allow_nan=False));print('done',a.seed,a.arch,{k:{arm:z['accuracy']for arm,z in v.items()}for k,v in metrics.items()},flush=True)
if __name__=='__main__':main()
