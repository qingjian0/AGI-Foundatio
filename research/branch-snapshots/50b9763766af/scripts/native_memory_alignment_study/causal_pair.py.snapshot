"""Training-only matched true/swapped remote evidence objective on real technical text."""
import argparse,hashlib,json,math,os,random,resource,time,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
import realtext_credit as old
from retention_objective import FloorMemory,prep as retention_prep

class RampMemory(FloorMemory):
    """Same matrix shape, same norm bound. Smoothly introduce decay floor."""
    floor=0.
    def forward(self,x,state=None):
        from agi_ai.anc_chunked_memory import chunked_memory_scan
        if state is None:state=x.new_zeros(x.shape[0],self.key_dim,self.value_dim)
        if state.shape!=(x.shape[0],self.key_dim,self.value_dim) or state.dtype!=x.dtype or state.device!=x.device:raise ValueError('state')
        if not x.shape[1]:return x,state
        k,q,d,v,w,b=self.project(x).split((self.key_dim,self.key_dim,self.key_dim,self.value_dim,self.value_dim,1),dim=-1)
        k,q=F.normalize(k,dim=-1),F.normalize(q,dim=-1);d=d.sigmoid();cut=self.key_dim//2;f=self.floor
        if f:d=torch.cat((d[...,:cut],f+(1-f)*d[...,cut:]),dim=-1)
        r,s=chunked_memory_scan(k,q,d,w.sigmoid()*v,b.sigmoid(),state,block=self.chunk_size)
        return self.output(r),s

def model():
    m=old.model()
    for block in m.blocks:
        b=block.memory;x=RampMemory(b.project.in_features,b.key_dim,b.value_dim);x.load_state_dict(b.state_dict());x.chunk_size=b.chunk_size;x.chunked_scan=True;block.memory=x
    return m

def setfloor(m,f):
    for b in m.blocks:b.memory.floor=f

def pair_prep():
    target,general,test,cases,meta=retention_prep()
    hg=set().union(*(old.grams(Path(n).read_bytes())for n in old.holdnames))
    docs={n:Path(n).read_bytes() for n in old.trainnames}
    allowed={n:[(k,d[k:k+192].lower())for k in range(0,len(d)-191,193)if not old.grams(d[k:k+192])&hg]for n,d in docs.items()}
    pairs=[]
    for n,i,w,mask in target:
        d=docs[n];word=w[256:256+sum(mask)].lower()
        assert len(w)==289 and word and word in w[:192].lower() and word not in w[192:256].lower()
        # Deterministic same-document distractor, exclude target, nonoverlapping and uncontaminated.
        eligible=[k for k,span in allowed[n] if (k+192<=i or k>=i+289) and word not in span]
        if not eligible:continue
        k=eligible[int(old.sha(w)[:8],16)%len(eligible)]
        swap=d[k:k+192]+w[192:]
        assert swap[192:]==w[192:] and word not in swap[:192].lower()
        pairs.append((n,i,w,mask,k,swap))
    assert len(pairs)>100
    return pairs,general,test,cases,meta

def objective(logits,ids,mask,arm):
    # Same true, control, swapped forward + backward graph, CE on true and natural control only.
    nll=F.cross_entropy(logits.reshape(-1,256),ids[:,1:].reshape(-1),reduction='none').reshape(3,-1)
    ce=nll[:2].mean()
    real=nll[0,mask].mean();wrong=nll[2,mask].mean()
    contrast=F.softplus(.1+real-wrong)
    return ce+(.25 if arm=='pair' else 0.)*contrast,real,wrong

def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=('ce','floor','pair'));p.add_argument('--steps',type=int,default=600);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
    pairs,general,test,cases,meta=pair_prep();print('eligible',len(pairs),len(general),flush=True)
    rng=random.Random(95100+a.seed);orders=[list(range(len(pairs))),list(range(len(general)))];ptr=[0,0]
    for order in orders:rng.shuffle(order)
    schedule=[];ledger=[];seen=set();targetseen=set();digest=hashlib.sha256()
    for st in range(a.steps):
        rows=[]
        for idx,pool in enumerate((pairs,general)):
            if ptr[idx]==len(pool):rng.shuffle(orders[idx]);ptr[idx]=0
            rows.append(pool[orders[idx][ptr[idx]]]);ptr[idx]+=1
        n,i,w,mask,k,swap=rows[0];n2,i2,w2,_=rows[1]
        ids=torch.tensor([list(w),list(w2),list(swap)])
        schedule.append((ids,torch.tensor(mask)))
        seen.update((n,i+j)for j in range(1,289));seen.update((n2,i2+j)for j in range(1,289))
        targetseen.update((n,i+j+1)for j,b in enumerate(mask)if b)
        digest.update(w+w2+swap+bytes(mask));ledger.append([n,i,old.sha(w),k,old.sha(swap),n2,i2,old.sha(w2),sum(mask)])
    cp=Path(f'retention-{a.seed}-ce.pt');r=json.load(open(f'retention-{a.seed}-ce.json'));assert old.sha(cp.read_bytes())==r['checkpoint_sha256']
    s=torch.load(cp,weights_only=True);assert s['step']==1800
    m=model();assert sum(x.numel()for x in m.parameters())==24530;m.load_state_dict(s['model']);opt=torch.optim.AdamW(m.parameters(),lr=.0005);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['rng'])
    for g in opt.param_groups:g['lr']=.0005
    before=old.ev(m,test,cases);print('before',a.seed,a.arm,before['conditional'],flush=True)
    losses=[];times=[];margins=[]
    for step,(ids,mask) in enumerate(schedule,1):
        # logit-decay floor ramps continuously over first 300 steps, both floor arms identical.
        f=math.exp(-math.log(2)/256)*min(step/300,1.) if a.arm!='ce' else 0.
        setfloor(m,f);m.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        out,_=m(ids[:,:-1]);l,tr,wr=objective(out,ids,mask,a.arm);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        times.append(time.perf_counter()-t);losses.append(float(l.detach()));margins.append(float((wr-tr).detach()));assert math.isfinite(losses[-1])
        if step%150==0:print(a.seed,a.arm,step,statistics.mean(losses[-150:]),statistics.mean(margins[-150:]),flush=True)
    after=old.ev(m,test,cases);path=Path(f'pair-{a.seed}-{a.arm}.pt')
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),floor=m.blocks[0].memory.floor,seed=a.seed,arm=a.arm,step=1800+a.steps,train_digest=digest.hexdigest(),parent_sha256=r['checkpoint_sha256']),path)
    result=dict(seed=a.seed,arm=a.arm,parameters=24530,updates=a.steps,processed_input_bytes=864*a.steps,ordinary_target_bytes=576*a.steps,independent_ordinary_target_positions=len(seen),remote_target_distinct=len(targetseen),remote_target_processed=sum(x[-1]for x in ledger),pair_pool_count=len(pairs),general_pool_count=len(general),parent_sha256=r['checkpoint_sha256'],train_digest=digest.hexdigest(),ledger=ledger,before=before,after=after,losses=losses,margins=margins,rate=a.steps*864/sum(times),seconds=sum(times),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checkpoint_sha256=old.sha(path.read_bytes()),meta=meta)
    Path(f'pair-{a.seed}-{a.arm}.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('done',a.seed,a.arm,after['conditional'],flush=True)
if __name__=='__main__':main()
