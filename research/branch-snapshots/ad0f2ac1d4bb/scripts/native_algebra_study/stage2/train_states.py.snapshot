"""Matched program/compute-shape competition: direct answer versus supervised execution states."""
import sys,math,json,hashlib,random,time,statistics,resource,argparse,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import train_trace as base
def sha(b):return hashlib.sha256(b).hexdigest()
def load():
    m=json.loads(Path('stage2-manifest.json').read_text());r={}
    for name,p in m.items():
        b=Path(name+'.jsonl').read_bytes();assert sha(b)==p['sha256'];r[name]=[json.loads(x) for x in b.splitlines()]
    return m,r
def flatten(rows):
    return [(p,t,int(y),r['family']) for r in rows for p,t,y in zip(r['prompts'],r['traces'],r['answers'])]
def batch(rows,arm):
    z=flatten(rows);width=max(len(p)+len(t) for p,t,_,_ in z)
    # Exact padded model shape shared by both arms. Direct sees no trace digits.
    X=torch.zeros(len(z),width,dtype=torch.long);Y=torch.full_like(X,-100)
    for i,(p,t,y,_) in enumerate(z):
        ans=(str(y) if arm=='direct' else t)+'!'
        x=(p+ans[:-1]).encode();X[i,:len(x)]=torch.tensor(list(x));Y[i,len(p)-1:len(p)+len(ans)-1]=torch.tensor(list(ans.encode()))
    return X,Y,sum(len(p) for p,_,_,_ in z),int((Y!=-100).sum())
def loss(m,X,Y):
    z,_=m(X);nll=F.cross_entropy(z.reshape(-1,256),Y.flatten(),ignore_index=-100,reduction='none').reshape_as(Y)
    return (nll.sum(1)/(Y!=-100).sum(1)).mean()
@torch.no_grad()
def score(model,rows,arm,teacher=False):
    model.eval();groups=collections.defaultdict(list)
    for offset in range(0,len(rows),48):
        z=flatten(rows[offset:offset+48]);lens=torch.tensor([len(x[0])for x in z]);N=len(z)
        X=torch.zeros(N,int(lens.max())+12,dtype=torch.long)
        for j,(p,_,_,_) in enumerate(z):X[j,:len(p)]=torch.tensor(list(p.encode()))
        preds=['']*N;ended=torch.zeros(N,dtype=torch.bool);valid=torch.ones(N,dtype=torch.bool)
        for s in range(12):
            width=int(lens.max())+s;ll,_=model(X[:,:width]);v=ll[torch.arange(N),lens+s-1].argmax(-1)
            for j,k in enumerate(v.tolist()):
                if ended[j]:continue
                if k==33:ended[j]=True
                elif 48<=k<=54:preds[j]+=chr(k)
                else:valid[j]=False;ended[j]=True
            X[torch.arange(N),lens+s]=v
            if ended.all():break
        for j in range(0,N,2):
            out=[]
            for k in (j,j+1):
                _,t,y,f=z[k];p=preds[k];legal=bool(ended[k] and valid[k] and p and (arm!='direct' or len(p)==1))
                out.append(dict(correct=int(legal and int(p[-1])==y),full=int(legal and p==t) if arm!='direct' else int(legal and p==str(y)),valid=int(legal),init=int(bool(p) and p[0]==t[0]) if arm!='direct' else 0,exact_length=int(legal and len(p)==(len(t)if arm!='direct' else 1)),prediction=p,truth=t))
            item=dict(correct=sum(x['correct']for x in out),both=int(all(x['correct']for x in out)),full=sum(x['full']for x in out),both_full=int(all(x['full']for x in out)),valid=sum(x['valid']for x in out),init=sum(x['init']for x in out),exact_length=sum(x['exact_length']for x in out),same=int(out[0]['prediction']==out[1]['prediction']))
            groups['all'].append(item);groups[z[j][3]].append(item)
    return {n:dict(pairs=len(v),**{k:sum(x[k]for x in v)/(len(v)*(1 if k in ('both','both_full','same') else 2))for k in v[0]})for n,v in groups.items()}
@torch.no_grad()
def teacher_score(m,rows,arm):
    m.eval();counts=collections.Counter();totals=collections.Counter()
    for i in range(0,len(rows),48):
        z=flatten(rows[i:i+48]);x,y,_,_=batch(rows[i:i+48],arm);p=m(x)[0].argmax(-1)
        for j,(q,t,a,f) in enumerate(z):
            s=len(q)-1;labels=(str(a)if arm=='direct' else t)+'!'
            for k,ch in enumerate(labels):
                key='stop' if ch=='!' else 'final' if k==len(labels)-2 else 'initial' if k==0 else 'intermediate'
                totals[key]+=1;counts[key]+=int(p[j,s+k]==ord(ch))
    return {k:dict(correct=counts[k],total=v,accuracy=counts[k]/v)for k,v in totals.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('arm',choices=('direct','trace'));p.add_argument('--steps',type=int,default=1000);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    manifest,splits=load();train=splits['train'];m=base.build(a.arch);params=sum(x.numel()for x in m.parameters());assert params in (24530,24564)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);rng=random.Random(99801+a.seed);order=list(range(len(train)));rng.shuffle(order);ptr=0
    digest=hashlib.sha256();seen=set();prompt_bytes=elements=labels=0;losses=[];curve={};elapsed=0.;start=time.perf_counter()
    for step in range(1,a.steps+1):
        js=[]
        while len(js)<8:
            if ptr==len(order):rng.shuffle(order);ptr=0
            js.append(order[ptr]);ptr+=1
        for j in js:digest.update(j.to_bytes(4,'little'));seen.add(j)
        x,y,pb,nt=batch([train[j]for j in js],a.arm);prompt_bytes+=pb;elements+=x.numel();labels+=nt
        tick=time.perf_counter();m.train();opt.zero_grad(set_to_none=True);l=loss(m,x,y);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();elapsed+=time.perf_counter()-tick;losses.append(float(l.detach()))
        if step%250==0:
            curve[str(step)]=teacher_score(m,splits['dev'],a.arm);print(a.seed,a.arch,a.arm,step,statistics.mean(losses[-250:]),curve[str(step)],flush=True)
    metrics={n:score(m,z,a.arm)for n,z in splits.items() if n!='train'}
    teacher={n:teacher_score(m,z,a.arm)for n,z in splits.items()}
    path=Path(f'state-{a.seed}-{a.arch}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sample_digest=digest.hexdigest(),sampler_state=rng.getstate(),order=order,pointer=ptr,seed=a.seed,arch=a.arch,arm=a.arm,step=a.steps,manifest=manifest),path)
    r=dict(seed=a.seed,arch=a.arch,arm=a.arm,parameters=params,steps=a.steps,examples=a.steps*16,prompt_bytes=prompt_bytes,padded_input_elements=elements,supervised_labels=labels,distinct_pairs=len(seen),sample_digest=digest.hexdigest(),metrics=metrics,teacher=teacher,curve=curve,losses=losses,checkpoint_sha256=sha(path.read_bytes()),train_seconds=elapsed,elapsed=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(f'state-{a.seed}-{a.arch}-{a.arm}.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    print('done',a.seed,a.arch,a.arm,{n:z['all']for n,z in metrics.items()},flush=True)
if __name__=='__main__':main()
