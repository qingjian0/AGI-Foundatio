"""Frozen state diagnostic on crossed real technical-text word anchors.
Only probes train; model weights unchanged. Study-only, not semantic reasoning."""
import json, hashlib, random, re, math, argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import realtext_credit as old
import causal_pair as cp

PAT=re.compile(rb'(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{4,11}(?![A-Za-z0-9_])')
def partition(w): return int(old.sha(w.lower())[:8],16)%10<7
def has(w, s): return w.lower() in s.lower()
def dataset():
    docs={}
    for p in json.load(open('credit-text-pins.json')):
        b=Path(p['file']).read_bytes()
        assert old.sha(b)==p['sha256'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==p['blob']
        docs[p['file']]=b
    trains=set().union(*(old.grams(docs[n]) for n in old.trainnames))
    holds=set().union(*(old.grams(docs[n]) for n in old.holdnames))
    rng=random.Random(261224); rows=[]
    for name,b in docs.items():
        train=name in old.trainnames
        foreign=holds if train else trains
        anchors={}; seen=set()
        for m in PAT.finditer(b):
            w=m.group(); pos=m.end()
            if pos<128 or partition(w)!=train or w.lower() in seen:continue
            x=b[pos-128:pos]
            if old.grams(x)&foreign:continue
            anchors.setdefault(len(w),[]).append((pos,w,x));seen.add(w.lower())
        # Natural, exactly 64-byte panels, with low/high counts of distinct words.
        candidates=[]
        for i in range(0,len(b)-64,13):
            s=b[i:i+64]
            if s[:1] not in b' \t\n' or s[-1:] not in b' \t\n' or old.grams(s)&foreign:continue
            candidates.append((len(set(PAT.findall(s.lower()))),i,s))
        candidates.sort()
        made=[]
        for k, group in sorted(anchors.items()):
            rng.shuffle(group)
            while len(group)>1:
                a=group.pop(); j=next((j for j,c in enumerate(group) if abs(a[0]-c[0])>=128 and not has(a[1],c[2]) and not has(c[1],a[2])),None)
                if j is None:continue
                c=group.pop(j)
                def valid(s):
                    _,i,z=s
                    return not has(a[1],z) and not has(c[1],z) and all(i+64<=p-128 or i>=p for p in (a[0],c[0]))
                eligible=[z for z in candidates if valid(z)]
                if len(eligible)<8:continue
                q=max(1,len(eligible)//4)
                lo=rng.choice(eligible[:q]);hi=rng.choice(eligible[-q:])
                if lo is None or hi is None or hi[0]<lo[0]+2:continue
                made.append((name,train,a,c,lo,hi))
        rng.shuffle(made);rows.extend(made[:120 if train else 100])
    assert not ({a[1].lower() for _,t,a,c,*_ in rows if t}|{c[1].lower() for _,t,a,c,*_ in rows if t}) & ({a[1].lower() for _,t,a,c,*_ in rows if not t}|{c[1].lower() for _,t,a,c,*_ in rows if not t})
    assert len(rows)>200 and sum(not r[1] for r in rows)>50
    return rows
def flat(s,j): return torch.cat([x[j].flatten(1) for x in s],1)
def ids(xs):return torch.tensor([list(x) for x in xs])
def expand_state(s):return tuple(tuple(v.repeat_interleave(2,0) for v in layer) for layer in s)
@torch.no_grad()
def extract(m,rows):
    records=[]
    for n in range(0,len(rows),48):
        batch=rows[n:n+48];b=len(batch)
        _,s=m(ids([x[2] for r in batch for x in r[2:4]]))
        # mean of frozen byte embeddings, no test fitting.
        q=torch.stack([m.embed(torch.tensor(list(x[1]))).mean(0) for r in batch for x in r[2:4]]).reshape(b,2,32)
        q=F.normalize(q,dim=-1)
        d={'q':q,'before':{j:flat(s,j).reshape(b,2,-1) for j in (0,1)}}
        for label,ix in [('low',4),('high',5)]:
            ys,st=m(ids([r[ix][2] for r in batch for _ in range(2)]),s)
            d[label]={j:flat(st,j).reshape(b,2,-1) for j in (0,1)}
            scores=torch.zeros(b,2,2)
            for length in sorted({len(r[2][1]) for r in batch}):
                bi=[i for i,r in enumerate(batch) if len(r[2][1])==length]
                indices=torch.tensor([2*i+j for i in bi for j in (0,1)])
                sub=tuple(tuple(v[indices] for v in layer) for layer in st)
                targets=ids([r[k][1] for i in bi for r in [batch[i]] for _ in (0,1) for k in (2,3)])
                first=ys[indices,-1].repeat_interleave(2,0)[:,None]
                rest,_=m(targets[:,:-1],expand_state(sub))
                lp=F.log_softmax(torch.cat([first,rest],1),-1).gather(-1,targets[:,:,None]).squeeze(-1).mean(1)
                scores[bi]=lp.reshape(len(bi),2,2)
            d[label+'_native']=scores
        records.append(d)
    return {k:({j:torch.cat([r[k][j] for r in records]) for j in (0,1)} if k in ('before','low','high') else torch.cat([r[k] for r in records])) for k in records[0]}
def score(v, mask):
    # Scores [pair,state,query]. Both directions must select true anchor.
    z=v[mask];a=z[:,0,0]-z[:,0,1];b=z[:,1,1]-z[:,1,0]
    return dict(accuracy=float(((a>0).float()+(b>0).float()+.5*(a==0).float()+.5*(b==0).float()).mean()/2),
                both=float(((a>0)&(b>0)).float().mean()),assignment=float(((a+b>0).float()+.5*(a+b==0).float()).mean()),
                mean_margin=float((a+b).mean()/2),assignment_1e6=float(((a+b>1e-6).float()+.5*((a+b).abs()<=1e-6).float()).mean()),pairs=len(z))
def probe(x,q,train,masks):
    # Equal 64-feature state budget. Matrix projected with frozen orthonormal random basis,
    # recurrent uses all 64 features. Both use same 32-D frozen query (2048 coefficients).
    if x.size(-1)>64:
        g=torch.Generator().manual_seed(12390);p=torch.linalg.qr(torch.randn(x.size(-1),64,generator=g)).Q
        x=x@p
    sigma=x[train].flatten(0,1).std(0).clamp_min(1e-4)
    x=(x-x[train].flatten(0,1).mean(0))/sigma
    f=torch.einsum('bsi,bqj->bsqij',x,q).flatten(-2)
    # Pair balanced ridge: no intercept; fit all four cross scores, fixed regularization 10.
    X=f[train].reshape(-1,2048); y=torch.tensor([1.,-1.,-1.,1.]).repeat(int(train.sum()))
    w=torch.linalg.solve(X.T@X+10*torch.eye(2048),X.T@y)
    pred=f@w
    return {n:score(pred,m) for n,m in masks.items()}
def main():
    pa=argparse.ArgumentParser();pa.add_argument('seed',type=int);pa.add_argument('arm');a=pa.parse_args()
    torch.set_num_threads(1);torch.manual_seed(19)
    rows=dataset();train=torch.tensor([r[1] for r in rows]);masks={'train':train,'heldout':~train,**{n:torch.tensor([r[0]==n for r in rows]) for n in old.holdnames}}
    path=Path(f'pair-{a.seed}-{a.arm}.pt');assert old.sha(path.read_bytes())==json.load(open(f'pair-{a.seed}-{a.arm}.json'))['checkpoint_sha256']
    st=torch.load(path,weights_only=True);m=cp.model();m.load_state_dict(st['model']);cp.setfloor(m,st['floor']);m.eval()
    weights=old.sha(path.read_bytes())
    rec=extract(m,rows);result={}
    for label in ('before','low','high'):
        result[label]={}
        for j,name in [(0,'recurrent'),(1,'matrix')]:
            x=rec[label][j];diff=(x[:,0]-x[:,1]).norm(dim=-1)
            result[label][name]={'probe':probe(x,rec['q'],train,masks),'heldout_diff_median':float(diff[~train].median()),'heldout_diff_mean':float(diff[~train].mean()),'state_bytes':x.size(-1)*4}
        if label!='before':result[label]['native']={n:score(rec[label+'_native'],v) for n,v in masks.items()}
    meta=[dict(source=r[0],train=r[1],anchors=[[x[0],old.sha(x[1]),old.sha(x[2])] for x in r[2:4]],suffixes=[[x[0],x[1],old.sha(x[2])] for x in r[4:]]) for r in rows]
    assert old.sha(path.read_bytes())==weights and all(torch.equal(v,st['model'][k]) for k,v in m.state_dict().items())
    Path(f'probe-{a.seed}-{a.arm}.json').write_text(json.dumps(dict(seed=a.seed,arm=a.arm,parameters=sum(p.numel() for p in m.parameters()),probe_coefficients=2048,checkpoint_sha=weights,model_updates=0,meta=meta,result=result),indent=2,allow_nan=False))
    print(a.seed,a.arm,len(rows),int(train.sum()),{l:{k:round(v['probe']['heldout']['assignment'],4) if k!='native' else round(v['heldout']['assignment'],4) for k,v in d.items()} for l,d in result.items()},flush=True)
if __name__=='__main__':main()
