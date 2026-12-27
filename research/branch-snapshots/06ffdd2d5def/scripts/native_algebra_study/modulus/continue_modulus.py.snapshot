"""Matched direct and structured byte generation on unseen modular arithmetic.
No arithmetic oracle, constrained decoding, or external program scheduler in inference.
"""
import argparse,hashlib,itertools,json,os,random,re,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import train_trace as base

TRAIN=(3,5,8,11,14)
TEST=(7,13,17)
ARMS=('direct','trace','answerfirst')
OPS=('+','*')
def sha(b):return hashlib.sha256(b).hexdigest()
def prompt(k):
 n,o,a,b=k
 return f'm={n:02d};{a:02d}{o}{b:02d}='
def oracle(k):
 n,o,a,b=k
 p=a+b if o=='+' else a*b
 q,r=divmod(p,n)
 assert p==q*n+r and 0<=r<n
 return p,q,r
def answer(k,arm):
 p,q,r=oracle(k)
 return f'{r:02d}!' if arm=='direct' else f'{p:03d}/{q:02d}/{r:02d}!' if arm=='trace' else f'{r:02d}/{p:03d}/{q:02d}!'
def split():
 rng=random.Random(12241349)
 train=[];within=[];group={}
 for n in TRAIN:
  for o in OPS:
   pairs=list(itertools.combinations(range(n),2));rng.shuffle(pairs)
   h={t for a,b in pairs[:max(1,len(pairs)//5)] for t in ((a,b),(b,a))}
   group[n,o]=[(n,o,a,b)for a,b in itertools.product(range(n),repeat=2)if (a,b)not in h]
   train+=group[n,o];within += [(n,o,a,b)for a,b in sorted(h)]
 tests={str(n):[(n,o,a,b)for o in OPS for a,b in itertools.product(range(n),repeat=2)]for n in TEST}
 assert not set(train)&set(within) and not set(train)&set(sum(tests.values(),[]))
 return train,within,tests,group
def batch(keys,arm):
 # Equal padded shape: longest target 10 bytes, teacher forcing only on current arm bytes.
 X=torch.zeros(len(keys),21+3,dtype=torch.long);Y=torch.full_like(X,-100)
 for i,k in enumerate(keys):
  p=prompt(k);t=answer(k,arm);x=(p+t[:-1]).encode()
  X[i,:len(x)]=torch.tensor(list(x));Y[i,len(p)-1:len(p)+len(t)-1]=torch.tensor(list(t.encode()))
 return X,Y
@torch.no_grad()
def score(m,keys,arm):
 m.eval();records=[]
 for i in range(0,len(keys),64):
  ks=keys[i:i+64];p=prompt(ks[0]);L=len(p)
  x=torch.zeros(len(ks),L+10,dtype=torch.long)
  for j,k in enumerate(ks):x[j,:L]=torch.tensor(list(prompt(k).encode()))
  done=torch.zeros(len(ks),dtype=torch.bool);pred=[b'' for _ in ks]
  for j in range(10):
   z=m(x[:,:L+j])[0][:,-1].argmax(-1)
   for idx,v in enumerate(z.tolist()):
    if not done[idx]:
     pred[idx]+=bytes([v])
     if v==33:done[idx]=True
   x[:,L+j]=z
   if done.all():break
  for k,p in zip(ks,pred):
   pat=rb'(\d{2})!' if arm=='direct' else (rb'(\d{3})/(\d{2})/(\d{2})!' if arm=='trace' else rb'(\d{2})/(\d{3})/(\d{2})!')
   match=re.fullmatch(pat,p);r=None;consistent=False
   if match:
    v=[int(t)for t in match.groups()]
    if arm=='direct':r=v[0]
    else:
     raw,q,r=v if arm=='trace' else (v[1],v[2],v[0]);consistent=raw==q*k[0]+r and 0<=r<k[0]
   records.append(dict(key=list(k),prediction=p.hex(),answer_correct=r==oracle(k)[2],exact=p==answer(k,arm).encode(),valid=bool(match),consistent=consistent))
 def summary(rows):return dict(n=len(rows),answer=statistics.mean(x['answer_correct']for x in rows),exact=statistics.mean(x['exact']for x in rows),valid=statistics.mean(x['valid']for x in rows),consistent=statistics.mean(x['consistent']for x in rows))
 out={'all':summary(records)}
 for o in OPS:
  rows=[r for r in records if r['key'][1]==o]
  if rows:out[o]=summary(rows)
 common=[r for r in records if max(r['key'][2:])<=12]
 if common:out['common_operands']=summary(common)
 return out,records
@torch.no_grad()
def teacher_diagnostic(m,keys,arm):
 m.eval();correct=0;count=0;raw_correct=0;q_correct=0
 for i in range(0,len(keys),64):
  ks=keys[i:i+64];x,y=batch(ks,arm);z=m(x)[0].argmax(-1)
  L=len(prompt(ks[0]))-1
  rem=7 if arm=="trace" else 0
  correct+=int((z[:,L+rem:L+rem+2]==y[:,L+rem:L+rem+2]).all(-1).sum())
  if arm!="direct":
   raw=0 if arm=="trace" else 3;q=4 if arm=="trace" else 7
   raw_correct+=int((z[:,L+raw:L+raw+3]==y[:,L+raw:L+raw+3]).all(-1).sum())
   q_correct+=int((z[:,L+q:L+q+2]==y[:,L+q:L+q+2]).all(-1).sum())
  count+=len(ks)
 return dict(n=count,teacher_remainder=correct/count,teacher_raw=raw_correct/count if arm!="direct" else None,teacher_quotient=q_correct/count if arm!="direct" else None)
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('arm',choices=ARMS);p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
 train,within,tests,group=split();m=base.build(a.arch);opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);rng=random.Random(a.seed+9916)
 orig=Path(f'mod-{a.seed}-{a.arch}-{a.arm}.pt');old=json.loads(orig.with_suffix('.json').read_text());assert sha(orig.read_bytes())==old['checkpoint_sha']
 ck=torch.load(orig,weights_only=True);assert ck['step']==1200;m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);rng.setstate(ck['sampler_state'])
 for g in opt.param_groups:g['lr']=.0015
 seen=set();digest=hashlib.sha256();losses=[];labels=0;input_bytes=0;start=time.perf_counter()
 for step in range(1,a.steps+1):
  ks=[rng.choice(group[rng.choice(TRAIN),rng.choice(OPS)])for _ in range(32)];seen.update(ks);digest.update(json.dumps(ks).encode())
  x,y=batch(ks,a.arm);labels+=int((y!=-100).sum());input_bytes+=sum(len(prompt(k))+len(answer(k,a.arm))-1 for k in ks)
  m.train();opt.zero_grad(set_to_none=True);z=m(x)[0];loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
  if step%300==0:print(a.seed,a.arch,a.arm,step,statistics.mean(losses[-100:]),flush=True)
 metrics={};records={};teacher={}
 for k,ks in {'seen':train,'within':within,**tests}.items():metrics[k],records[k]=score(m,ks,a.arm);teacher[k]=teacher_diagnostic(m,ks,a.arm)
 path=Path(f'cont-{a.seed}-{a.arch}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler_state=rng.getstate(),step=1200+a.steps,arch=a.arch,arm=a.arm,seed=a.seed),path)
 report=dict(base_sha=old['checkpoint_sha'],total_steps=1200+a.steps,seed=a.seed,arch=a.arch,arm=a.arm,steps=a.steps,parameters=sum(p.numel()for p in m.parameters()),input_bytes=input_bytes,padded_elements=a.steps*32*24,supervised_labels=labels,examples=a.steps*32,distinct_train_keys=len(seen),train_keys=len(train),within_keys=len(within),sample_hash=digest.hexdigest(),split_hash=sha(json.dumps([train,within,tests],sort_keys=True).encode()),metrics=metrics,teacher=teacher,records=records,losses=losses,seconds=time.perf_counter()-start,checkpoint_sha=sha(path.read_bytes()))
 Path(f'cont-{a.seed}-{a.arch}-{a.arm}.json').write_text(json.dumps(report,allow_nan=False));print('done',a.seed,a.arch,a.arm,{k:v['all']['answer']for k,v in metrics.items()},flush=True)
if __name__=='__main__':main()
