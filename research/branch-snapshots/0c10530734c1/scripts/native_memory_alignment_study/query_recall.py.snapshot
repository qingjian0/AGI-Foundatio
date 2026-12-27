"""Native byte answer generation from crossed real-text lexical anchors.
Explicit query boundary. No oracle answer, no external lookup, no extra state.
Study-only: synthetic prompt around real text, not free-form comprehension.
"""
import argparse,hashlib,json,math,random,time,os
from pathlib import Path
import torch
import torch.nn.functional as F
import frozen_probe as fp
import causal_pair as cp
import realtext_credit as old

class QueryMemory(cp.RampMemory):
    readonly=False
    def forward(self,x,state=None):
        if not self.readonly:return super().forward(x,state)
        if state is None:state=x.new_zeros(x.size(0),self.key_dim,self.value_dim)
        q=F.normalize(self.project(x)[...,self.key_dim:2*self.key_dim],dim=-1)
        return self.output(q@state),state

def configure(m,readonly):
    for b in m.blocks:b.memory.readonly=readonly

def build(seed):
    p=Path(f'pair-{seed}-floor.pt')
    assert old.sha(p.read_bytes())==json.load(open(f'pair-{seed}-floor.json'))['checkpoint_sha256']
    s=torch.load(p,weights_only=True);m=cp.model()
    for b in m.blocks:
        orig=b.memory;q=QueryMemory(orig.project.in_features,orig.key_dim,orig.value_dim)
        q.chunk_size=orig.chunk_size;q.chunked_scan=True;b.memory=q
    m.load_state_dict(s['model']);cp.setfloor(m,s['floor'])
    assert sum(p.numel() for p in m.parameters())==24530
    return m,s

def prep(pins="query-pins.json"):
    docs={}
    for p in json.load(open(pins)):
        b=Path(p['file']).read_bytes()
        assert old.sha(b)==p['sha256'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==p['blob']
        docs[p['file']]=b
    tr=set(old.trainnames);held={n for n in docs if n.startswith('fresh-')}
    tg=set().union(*(old.grams(docs[n]) for n in tr));hg=set().union(*(old.grams(docs[n]) for n in held))
    rng=random.Random(391155);rows=[]
    for n in sorted(tr|held):
        b=docs[n];train=n in tr;foreign=hg if train else tg;words={};seen=set()
        for m in fp.PAT.finditer(b):
            w=m.group();i=m.end()
            if i<128 or fp.partition(w)!=train or w.lower() in seen:continue
            x=b[i-128:i]
            if old.grams(x)&foreign:continue
            words.setdefault(len(w),[]).append((i,w,x));seen.add(w.lower())
        filler=[(i,b[i:i+192]) for i in range(0,len(b)-191,193) if not old.grams(b[i:i+192])&foreign]
        made=[]
        for length,group in sorted(words.items()):
            rng.shuffle(group)
            while len(group)>1:
                a=group.pop();j=next((j for j,c in enumerate(group) if abs(a[0]-c[0])>=128 and not fp.has(a[1],c[2]) and not fp.has(c[1],a[2])),None)
                if j is None:continue
                c=group.pop(j)
                valid=[(i,w) for i,w in filler if not fp.has(a[1],w) and not fp.has(c[1],w) and all(i+192<=p-128 or i>=p for p in [a[0],c[0]])]
                if valid:made.append((n,train,a,c,*rng.choice(valid)))
        rng.shuffle(made);rows.extend(made[:120 if train else 100])
    for t in (True,False):assert sum(r[1]==t for r in rows)>50
    words=lambda t:{x[1].lower() for r in rows if r[1]==t for x in r[2:4]}
    assert not words(True)&words(False)
    # Ordinary untouched source panels from fresh holdouts. Never use heldout source for training.
    general=[]
    for n in sorted(tr):
        b=docs[n]
        general.extend(b[i:i+193] for i in range(0,len(b)-192,193) if not old.grams(b[i:i+193])&hg)
    test={}
    for n in sorted(held):
        b=docs[n];out=[]
        for i in range(0,len(b)-1024,1025):
            w=b[i:i+1025]
            if not old.grams(w)&tg:out.append(w)
            if len(out)==4:break
        assert len(out)==4;test[n]=out
    meta=[dict(doc=r[0],train=r[1],anchors=[[x[0],old.sha(x[1]),old.sha(x[2])] for x in r[2:4]],filler=[r[4],old.sha(r[5])]) for r in rows]
    return rows,general,test,meta

def encode(r,lag,reverse,fmt):
    a,c=r[2:4];opts=(c,a) if reverse else (a,c)
    # fixed-size query, space before marker, no padding after final answer cue
    if fmt==0:q=b'\nWhich word was in the earlier passage? A: '+opts[0][1]+b' B: '+opts[1][1]+b'\nAnswer:'
    elif fmt==1:q=b'\nChoose the earlier word. A: '+opts[0][1]+b' B: '+opts[1][1]+b'\nAnswer:'
    else:q=b'\nWhich appeared above? A: '+opts[0][1]+b' B: '+opts[1][1]+b'\nAnswer:'
    return [a[2]+r[5][:lag],c[2]+r[5][:lag]],q,[66,65] if reverse else [65,66]

def batch(rows,lag,reverse,fmt):
    enc=[encode(r,lag,rev,fmt) for r,rev in zip(rows,reverse)]
    prefix=torch.tensor([list(x) for z in enc for x in z[0]])
    qs=[z[1] for z in enc for _ in range(2)];n=max(map(len,qs))
    # left-pad question with spaces, preserve exactly same final position and options
    q=torch.tensor([list(x.rjust(n,b' ')) for x in qs]);y=torch.tensor([v for z in enc for v in z[2]])
    return prefix,q,y

def forward(m,p,q,arm,control='normal'):
    configure(m,False);_,s=m(p)
    if control=='swap':s=tuple(tuple(v.reshape(-1,2,*v.shape[1:]).flip(1).reshape_as(v) for v in layer) for layer in s)
    if arm=='reset' or control=='reset':s=tuple((h,None) for h,memory in s)
    if arm=='readonly':
        # reset memory is exactly zero to read from; no new question writes
        if arm=='reset' or control=='reset':s=tuple((h,torch.zeros_like(p.new_zeros(h.size(0),8,8,dtype=h.dtype))) for h,_ in s)
        configure(m,True)
    z,_=m(q,s);configure(m,False)
    return z[:,-1]

@torch.no_grad()
def evaluate(m,rows,arm,test):
    m.eval();out={}
    for lag in (0,64,128,192):
      for fmt in (0,2):
        key=f'{lag}-{fmt}';records=[]
        for j in range(0,len(rows),32):
          r=rows[j:j+32]
          for rev in (False,True):
            p,q,y=batch(r,lag,[rev]*len(r),fmt);z=forward(m,p,q,arm)
            swapped=forward(m,p,q,arm,'swap');reset=forward(m,p,q,arm,'reset')
            records.append(torch.stack((z.argmax(-1)==y,z[:,65:67].argmax(-1)+65==y,swapped.argmax(-1)==y,reset.argmax(-1)==y),1).reshape(-1,2,4))
        a=torch.cat(records);out[key]=dict(full=float(a[:,:,0].float().mean()),both=float(a[:,:,0].all(1).float().mean()),restricted=float(a[:,:,1].float().mean()),swap=float(a[:,:,2].float().mean()),reset=float(a[:,:,3].float().mean()),pairs=len(a))
    bpb={}
    configure(m,False)
    for n,spans in test.items():
        sums=[]
        for t in spans:
            for i in range(0,1024,256):
                w=torch.tensor(list(t[i:i+257]));z,_=m(w[:-1][None]);sums.append(float(F.cross_entropy(z[0],w[1:],reduction='sum')))
        bpb[n]=sum(sums)/(4096*math.log(2))
    return dict(qa=out,bpb=bpb)

def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=['normal','readonly','reset']);p.add_argument('--steps',type=int,default=500);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
    rows,gen,test,meta=prep();train=[r for r in rows if r[1]];hold=[r for r in rows if not r[1]]
    rng=random.Random(29101+a.seed);m,s=build(a.seed);opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.load_state_dict(s['optimizer'])
    for g in opt.param_groups:g['lr']=.001
    # Fixed schedule, same across arms. Train with three lag lengths and two formats.
    start=time.perf_counter();dig=hashlib.sha256();losses=[];inputs=0;labels=0
    for step in range(a.steps):
        m.train();rr=rng.sample(train,2);revs=[bool(rng.randrange(2)) for _ in rr];lag=(0,64,128)[step%3];fmt=step%2
        p,q,y=batch(rr,lag,revs,fmt);w=torch.tensor([list(x) for x in rng.sample(gen,2)])
        for x in (p,q,y,w):dig.update(x.numpy().tobytes() if False else bytes(x.flatten().tolist()))
        z=forward(m,p,q,a.arm);zz,_=m(w[:,:-1]);qa=F.cross_entropy(z,y);ce=F.cross_entropy(zz.reshape(-1,256),w[:,1:].reshape(-1))
        opt.zero_grad(set_to_none=True);loss=qa+.25*ce;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        assert torch.isfinite(loss)
        losses.append([float(qa.detach()),float(ce.detach())]);inputs+=p.numel()+q.numel()+w[:,:-1].numel();labels+=y.numel()+w[:,1:].numel()
        if (step+1)%100==0:print(a.seed,a.arm,step+1,losses[-1],flush=True)
    # Evaluate training and heldout with actual full-vocab final byte and causal controls.
    ev=evaluate(m,hold,a.arm,test);train_ev=evaluate(m,train[:64],a.arm,{})
    path=Path(f'q-{a.seed}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),python_rng=rng.getstate(),seed=a.seed,steps=a.steps,arm=a.arm,floor=s['floor']),path)
    report=dict(seed=a.seed,arm=a.arm,steps=a.steps,parameters=24530,train_pairs=len(train),heldout_pairs=len(hold),meta=meta,processed_input_bytes=inputs,supervised_labels=labels,train_hash=dig.hexdigest(),seconds=time.perf_counter()-start,checkpoint_sha=old.sha(path.read_bytes()),heldout=ev,train=train_ev,losses=losses)
    Path(f'q-{a.seed}-{a.arm}.json').write_text(json.dumps(report,allow_nan=False));print(a.seed,a.arm,ev,flush=True)
if __name__=='__main__':main()
