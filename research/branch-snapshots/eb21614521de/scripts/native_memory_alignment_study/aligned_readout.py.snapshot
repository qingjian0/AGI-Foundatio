"""Trainable native-state query alignment. Explicit two-option lexical interface.
Shared recurrent query encoder; equal 64 state features for matrix and recurrent arms.
Not free-vocabulary language generation; ordinary CE trained concurrently.
"""
import argparse,hashlib,json,math,os,random,time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
import query_recall as qr
import realtext_credit as old

class Readout(nn.Module):
 def __init__(self):
  super().__init__();self.q=nn.Linear(32,8);self.v=nn.Linear(32,4)
 def forward(self,states,words,arm,control='real'):
  # words [B,2,32]; states from the corresponding earlier prefix. No answer enters.
  q=F.normalize(self.q(words),dim=-1);v=F.normalize(self.v(words),dim=-1)
  mats=[]
  for h,m in states:
   S=m[...,:4] if arm=='matrix' else h.reshape(h.shape[0],8,4)
   if arm=='zero' or control=='reset':S=torch.zeros_like(S)
   elif control=='swap':S=S.reshape(-1,2,8,4).flip(1).reshape_as(S)
   S=F.normalize(S.flatten(1),dim=-1,eps=1e-4).reshape_as(S)
   mats.append(torch.einsum('bqi,bij,bqj->bq',q,S,v))
  return 8*torch.stack(mats).mean(0)

def batch(rows,lag,revs):
 xs=[];words=[];labels=[]
 for r,rev in zip(rows,revs):
  a,b=r[2:4];opts=[b[1],a[1]]if rev else [a[1],b[1]]
  for x,y in zip((a,b),(int(rev),int(not rev))):
   xs.append(x[2]+r[5][:lag]);words.extend(opts);labels.append(y)
 n=max(map(len,words));p=torch.tensor([list(x)for x in xs]);w=torch.tensor([list(x.rjust(n,b' '))for x in words])
 return p,w,torch.tensor(labels)

def forward(model,head,p,w,arm,control='real'):
 # Query words encoded from independent zero state. No write into prefix's memory.
 _,s=model(p);_,qs=model(w)
 word=qs[-1][0].reshape(p.shape[0],2,32)
 return head(s,word,arm,control)

@torch.no_grad()
def ev(model,head,rows,arm,test):
 model.eval();head.eval();out={}
 for lag in (0,64,128,192):
  data=[]
  for i in range(0,len(rows),32):
   for rev in (False,True):
    p,w,y=batch(rows[i:i+32],lag,[rev]*len(rows[i:i+32]))
    z=forward(model,head,p,w,arm)
    s=forward(model,head,p,w,arm,'swap');r=forward(model,head,p,w,arm,'reset')
    margin=z.gather(1,y[:,None]).squeeze(1)-z.gather(1,(1-y)[:,None]).squeeze(1)
    data.append(torch.stack((z.argmax(1)==y,s.argmax(1)==y,r.argmax(1)==y,margin>1e-6),1).reshape(-1,2,4))
  x=torch.cat(data);out[str(lag)]=dict(accuracy=float(x[:,:,0].float().mean()),both=float(x[:,:,0].all(1).float().mean()),swap=float(x[:,:,1].float().mean()),reset=float(x[:,:,2].float().mean()),both_margin=float(x[:,:,3].all(1).float().mean()),pairs=len(x))
 bpb={}
 for n,spans in test.items():
  sums=[]
  for t in spans:
   for i in range(0,1024,256):
    w=torch.tensor(list(t[i:i+257]));z,_=model(w[:-1][None]);sums.append(float(F.cross_entropy(z[0],w[1:],reduction='sum')))
  bpb[n]=sum(sums)/(4096*math.log(2))
 return dict(qa=out,bpb=bpb)

def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=('matrix','recurrent','zero'));p.add_argument('--steps',type=int,default=700);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
 rows,general,test,meta=qr.prep();train=[r for r in rows if r[1]];hold=[r for r in rows if not r[1]]
 model,s=qr.build(a.seed);head=Readout();opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(s['optimizer'])
 for g in opt.param_groups:g['lr']=.001
 opt.add_param_group(dict(params=list(head.parameters()),lr=.003))
 rng=random.Random(91443+a.seed);losses=[];digest=hashlib.sha256();start=time.perf_counter();inputs=labels=0
 for step in range(a.steps):
  model.train();head.train();rs=rng.sample(train,2);revs=[bool(rng.randrange(2))for _ in rs];lag=(0,64,128)[step%3]
  p,w,y=batch(rs,lag,revs);g=torch.tensor([list(x)for x in rng.sample(general,2)])
  for x in (p,w,y,g):digest.update(bytes(x.flatten().tolist()))
  z=forward(model,head,p,w,a.arm);out,_=model(g[:,:-1]);qa=F.cross_entropy(z,y);ce=F.cross_entropy(out.reshape(-1,256),g[:,1:].reshape(-1))
  opt.zero_grad(set_to_none=True);loss=qa+.25*ce;loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.,error_if_nonfinite=True);opt.step()
  inputs+=p.numel()+w.numel()+g[:,:-1].numel();labels+=y.numel()+g[:,1:].numel();losses.append([float(qa.detach()),float(ce.detach())])
  if (step+1)%100==0:print(a.seed,a.arm,step+1,losses[-1],flush=True)
 held=ev(model,head,hold,a.arm,test);training=ev(model,head,train[:64],a.arm,{})
 path=Path(f'align-{a.seed}-{a.arm}.pt');torch.save(dict(model=model.state_dict(),head=head.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler_state=rng.getstate(),seed=a.seed,arm=a.arm,steps=a.steps,floor=s['floor']),path)
 r=dict(seed=a.seed,arm=a.arm,steps=a.steps,parameters=sum(p.numel()for p in model.parameters())+sum(p.numel()for p in head.parameters()),train_pairs=len(train),heldout_pairs=len(hold),state_features=64,meta=meta,inputs=inputs,labels=labels,train_hash=digest.hexdigest(),losses=losses,heldout=held,train=training,seconds=time.perf_counter()-start,checkpoint_sha=old.sha(path.read_bytes()))
 Path(f'align-{a.seed}-{a.arm}.json').write_text(json.dumps(r,allow_nan=False));print('done',a.seed,a.arm,held,flush=True)
if __name__=='__main__':main()
