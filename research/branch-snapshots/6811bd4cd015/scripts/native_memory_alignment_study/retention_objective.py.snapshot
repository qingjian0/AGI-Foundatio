"""Matched native-memory retention/real repeated-word loss, study-only."""
import argparse, hashlib, json, math, os, random, re, resource, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
from agi_ai.anc_stable_memory import StableMemory
from agi_ai.anc_chunked_memory import chunked_memory_scan
import realtext_credit as old

class FloorMemory(StableMemory):
    """Opt-in minimum decay of 256-token half life on last half rows.
    The homogeneous map remains nonexpansive (normalized key, decay <=1).
    No new trainable tensor or persistent state. Erasure is unchanged.
    This is a bounded-decay experiment, not guaranteed memory retention.
    """
    def forward(self,x,state=None):
        if not self.chunked_scan or self.residual_write or self.rls_memory or self.diagonal_memory or self.stateless_control:
            raise ValueError('floor candidate requires vanilla chunked memory')
        if state is None: state=x.new_zeros(x.shape[0],self.key_dim,self.value_dim)
        if state.shape != (x.shape[0],self.key_dim,self.value_dim) or state.dtype != x.dtype or state.device != x.device: raise ValueError('invalid state')
        if not x.shape[1]: return x,state
        k,q,d,v,w,b=self.project(x).split((self.key_dim,self.key_dim,self.key_dim,self.value_dim,self.value_dim,1),dim=-1)
        k,q=F.normalize(k,dim=-1),F.normalize(q,dim=-1)
        d=d.sigmoid()
        cut=self.key_dim//2
        f=math.exp(-math.log(2)/256)
        d=torch.cat((d[...,:cut],f+(1-f)*d[...,cut:]),-1)
        r,s=chunked_memory_scan(k,q,d,w.sigmoid()*v,b.sigmoid(),state,block=self.chunk_size)
        return self.output(r),s

def model(floor):
    m=old.model()
    if floor:
        for block in m.blocks:
            a=block.memory
            b=FloorMemory(a.project.in_features,a.key_dim,a.value_dim)
            b.load_state_dict(a.state_dict());b.chunked_scan=True;b.chunk_size=a.chunk_size;block.memory=b
    return m

def prep():
    _,test,cases,base_meta=old.prep()
    hold=set().union(*(old.grams(Path(n).read_bytes()) for n in old.holdnames))
    holdwords={w.lower() for rows in cases.values() for j,span,w,k,swap in rows}
    pattern=re.compile(rb'(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{4,19}(?![A-Za-z0-9_])')
    seq=288; target=[]; general=[]; ledger=[]
    for n in old.trainnames:
        b=Path(n).read_bytes()
        for m in pattern.finditer(b):
            j=m.start();w=m.group()
            if j<256 or j+33>len(b) or w.lower() in holdwords:continue
            if not re.search(rb'(?<![A-Za-z0-9_])'+re.escape(w)+rb'(?![A-Za-z0-9_])',b[j-256:j-64]) or w.lower() in b[j-64:j].lower():continue
            window=b[j-256:j+33]
            if old.grams(window)&hold:continue
            mask=[False]*seq
            for k in range(255,255+len(w)):mask[k]=True
            target.append((n,j-256,window,mask))
        for i in range(0,len(b)-seq,seq+1):
            w=b[i:i+seq+1]
            if not old.grams(w)&hold:general.append((n,i,w,[False]*seq))
    assert len(target)>30 and len(general)>30
    # Each seed consumes the same set of examples, different deterministic order.
    return target,general,test,cases,base_meta

def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=('ce','target','floor_ce','floor_target'));p.add_argument('--steps',type=int,default=400);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
    target,general,test,cases,meta=prep();rng=random.Random(82200+a.seed)
    print('pools',len(target),len(general),flush=True)
    schedule=[];digest=hashlib.sha256();positions=set();targets=set();target_count=0;ledger=[]
    orders=[list(range(len(target))),list(range(len(general)))];ptr=[0,0]
    for order in orders:rng.shuffle(order)
    for step in range(a.steps):
        rows=[]
        for idx,pool in enumerate((target,general)):
            if ptr[idx]==len(pool):rng.shuffle(orders[idx]);ptr[idx]=0
            row=pool[orders[idx][ptr[idx]]];ptr[idx]+=1;rows.append(row)
        ids=torch.tensor([list(w) for n,i,w,m in rows])
        mask=torch.tensor([m for n,i,w,m in rows])
        for n,i,w,mm in rows:
            positions.update((n,i+k)for k in range(1,len(w)))
            targets.update((n,i+k+1)for k,v in enumerate(mm)if v)
            digest.update(w);digest.update(bytes(mm));ledger.append([n,i,old.sha(w),sum(mm)])
        schedule.append((ids,mask));target_count+=int(mask.sum())
    cp=Path(f'credit-{a.seed}-full.pt');r=json.load(open(f'credit-{a.seed}-full.json'));assert old.sha(cp.read_bytes())==r['checkpoint_sha256']
    s=torch.load(cp,weights_only=True);assert s['step']==1400
    m=model(a.arm.startswith('floor'));assert sum(x.numel()for x in m.parameters())==24530;m.load_state_dict(s['model']);opt=torch.optim.AdamW(m.parameters(),lr=.0005);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['rng'])
    for g in opt.param_groups:g['lr']=.0005
    with torch.no_grad():
        ids=schedule[0][0][:,:-1];whole,_=m(ids);split=old.chunks(m,ids);torch.testing.assert_close(whole,split,atol=3e-5,rtol=3e-5)
    before=old.ev(m,test,cases);print('before',a.seed,a.arm,before['conditional'],flush=True)
    losses=[];times=[]
    for step,(ids,mask) in enumerate(schedule,1):
        m.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        out,_=m(ids[:,:-1]);nll=F.cross_entropy(out.reshape(-1,256),ids[:,1:].reshape(-1),reduction='none')
        if a.arm.endswith('target'):loss=nll.mean()+.5*nll[mask.flatten()].mean()
        else:loss=nll.mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        times.append(time.perf_counter()-t);losses.append(float(loss.detach()));assert math.isfinite(losses[-1])
        if step%100==0: print(a.seed,a.arm,step,statistics.mean(losses[-100:]),flush=True)
    after=old.ev(m,test,cases);path=Path(f'retention-{a.seed}-{a.arm}.pt')
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),seed=a.seed,arm=a.arm,step=1400+a.steps,train_digest=digest.hexdigest(),parent_sha256=r['checkpoint_sha256']),path)
    result=dict(seed=a.seed,arm=a.arm,parameters=24530,updates=a.steps,processed_target_bytes=576*a.steps,independent_target_positions=len(positions),remote_target_processed=target_count,remote_target_distinct=len(targets),source_pool_counts=[len(target),len(general)],parent_sha256=r['checkpoint_sha256'],train_digest=digest.hexdigest(),ledger=ledger,before=before,after=after,losses=losses,rate=a.steps*576/sum(times),seconds=sum(times),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checkpoint_sha256=old.sha(path.read_bytes()),meta=meta)
    Path(f'retention-{a.seed}-{a.arm}.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('done',a.seed,a.arm,after['conditional'],flush=True)
if __name__=='__main__': main()
