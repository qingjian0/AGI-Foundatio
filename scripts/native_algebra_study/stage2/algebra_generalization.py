"""Finite arithmetic completion: neural primitive prediction with explicit unlabeled algebra constraints.
No oracle labels at withheld operand pairs. The structure loss queries all inputs transductively.
The external execution schedule is a separate diagnostic, not native program generation.
"""
import argparse,collections,hashlib,itertools,json,math,os,random,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import train_trace as base
import train_states as ts
import local_execution as local

N=7
OPS=local.OPS
KEYS=[(o,a,b) for o in OPS for a in range(N) for b in range(N)]
INDEX={k:i for i,k in enumerate(KEYS)}
MASKS=(105,308)

def split_keys(mask):
    rng=random.Random(mask);hidden=set()
    # Both operand orders hidden, identities and diagonal retained, all comparison labels seen.
    for op,values,count in [('+',range(1,N),8),('*',range(2,N),6)]:
        pairs=list(itertools.combinations(values,2));rng.shuffle(pairs)
        for a,b in pairs[:count]:hidden.update(((op,a,b),(op,b,a)))
    train=[k for k in KEYS if k not in hidden]
    assert len(hidden)==28 and len(train)==119
    return train,sorted(hidden)

def sqdist(a,b):return (a-b).square().sum(-1).mean()

def algebra_loss(prob):
    # prob[op,a,b,out], only + and * are subject to ring identities.
    A,M=prob[0],prob[1]
    comm=sqdist(A,A.transpose(0,1))+sqdist(M,M.transpose(0,1))
    def assoc(T):
        left=torch.einsum('abk,kcd->abcd',T,T)
        right=torch.einsum('bck,akd->abcd',T,T)
        return sqdist(left,right)
    associativity=assoc(A)+assoc(M)
    left=torch.einsum('bck,akd->abcd',A,M)
    right=torch.einsum('abi,acj,ijd->abcd',M,M,A)
    distribution=sqdist(left,right)
    entropy=-(prob[:2]*prob[:2].clamp_min(1e-9).log()).sum(-1).mean()
    return comm,associativity,distribution,entropy

def symbolic_closure(observed):
    """No withheld oracle: deterministic equality propagation from observed labels."""
    tab=dict(observed);journal=[]
    def eq(left,right,rule):
        a,b=tab.get(left),tab.get(right)
        if a is not None and b is not None:
            if a!=b:raise ValueError('inconsistent observed/derived table')
            return
        if a is not None:tab[right]=a;journal.append((rule,right,a,left))
        elif b is not None:tab[left]=b;journal.append((rule,left,b,right))
    while True:
        n=len(tab)
        for o in ('+','*'):
            for a,b in itertools.product(range(N),repeat=2):
                eq((o,a,b),(o,b,a),'comm')
            for a,b,c in itertools.product(range(N),repeat=3):
                x=tab.get((o,a,b));y=tab.get((o,b,c))
                if x is not None and y is not None:eq((o,x,c),(o,a,y),'assoc')
        for a,b,c in itertools.product(range(N),repeat=3):
            bc=tab.get(('+',b,c));ab=tab.get(('*',a,b));ac=tab.get(('*',a,c))
            if bc is not None and ab is not None and ac is not None:
                eq(('*',a,bc),('+',ab,ac),'distrib')
        if len(tab)==n:return tab,journal

def metrics(t,train,hidden):
    out={}
    for op in OPS:
        for name,keys in [('observed',train),('unseen',hidden),('all',KEYS)]:
            ks=[k for k in keys if k[0]==op]
            out[op+name]=dict(correct=sum(t.get(k)==local.oracle(*k)for k in ks),total=len(ks),covered=sum(k in t for k in ks))
    return out

def eval_program(t,splits,train):
    # The local execution diagnostic takes neural lookup outcomes and externally schedules AST ops.
    groups,_=local.evaluate({k:t.get(k,-1)for k in KEYS},splits,set(train))
    return groups

def violations(t):
    # Invalid full-vocabulary predictions count as violations, no oracle targets.
    invalid=lambda z:z is None or not 0<=z<N
    def get(*k):return t.get(k)
    def compare(x,y):return invalid(x) or invalid(y) or x!=y
    out={}
    for op in ('+','*'):
        out[op+'comm']=sum(compare(get(op,a,b),get(op,b,a))for a,b in itertools.product(range(N),repeat=2))
        n=0
        for a,b,c in itertools.product(range(N),repeat=3):
            u,v=get(op,a,b),get(op,b,c)
            n+=invalid(u) or invalid(v) or compare(get(op,u,c),get(op,a,v))
        out[op+'assoc']=n
    n=0
    for a,b,c in itertools.product(range(N),repeat=3):
        bc,ab,ac=get('+',b,c),get('*',a,b),get('*',a,c)
        n+=invalid(bc) or invalid(ab) or invalid(ac) or compare(get('*',a,bc),get('+',ab,ac))
    out['distrib']=n
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('mask',type=int,choices=MASKS);p.add_argument('arm',choices=('ce','comm','algebra'));p.add_argument('--steps',type=int,default=600);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
    manifest,splits=ts.load();train,hidden=split_keys(a.mask)
    # No hidden oracle call in the training-label builder. Model sees held-out input prompts as unlabeled.
    X=torch.tensor([list(local.prompt(k).encode())for k in KEYS],dtype=torch.long)
    I=torch.tensor([INDEX[k]for k in train]);Y=torch.tensor([48+local.oracle(*k)for k in train])
    m=base.build(a.arch);opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
    init=hashlib.sha256(str([(k,tuple(v.shape))for k,v in m.state_dict().items()]).encode()).hexdigest()
    losses=[];start=time.perf_counter();curve={}
    for step in range(1,a.steps+1):
        m.train();opt.zero_grad(set_to_none=True)
        z=m(X)[0][:,-1];ce=F.cross_entropy(z[I],Y)
        probs=z[:,48:55].softmax(-1).reshape(3,N,N,N)
        comm,assoc,dist,ent=algebra_loss(probs)
        loss=ce
        if a.arm=='comm':loss=ce+2*comm
        elif a.arm=='algebra':loss=ce+2*comm+2*assoc+2*dist+.05*ent
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append([float(v.detach()) for v in (ce,comm,assoc,dist,ent,loss)])
        if step%200==0:print(a.seed,a.arch,a.mask,a.arm,step,losses[-1],flush=True)
    m.eval()
    with torch.no_grad():z=m(X)[0][:,-1]
    t={k:int(v)-48 for k,v in zip(KEYS,z.argmax(-1))}
    strict=metrics(t,train,hidden);result=eval_program(t,splits,train)
    path=Path(f'alg-{a.seed}-{a.arch}-{a.mask}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=a.steps,arch=a.arch,arm=a.arm,mask=a.mask,seed=a.seed,observed_keys=train),path)
    r=dict(arch=a.arch,arm=a.arm,seed=a.seed,mask=a.mask,steps=a.steps,parameters=sum(p.numel()for p in m.parameters()),observed_keys=train,hidden_keys=hidden,train_label_sha=hashlib.sha256(bytes(Y.tolist())).hexdigest(),input_sha=hashlib.sha256(bytes(X.flatten().tolist())).hexdigest(),input_bytes=X.numel()*a.steps,supervised_labels=len(train)*a.steps,unlabeled_prompts=len(hidden)*a.steps,losses=losses,metrics=strict,violations=violations(t),table=[[list(k),v]for k,v in t.items()],program=result,seconds=time.perf_counter()-start,checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    Path(f'alg-{a.seed}-{a.arch}-{a.mask}-{a.arm}.json').write_text(json.dumps(r,allow_nan=False));print('done',a.seed,a.arch,a.mask,a.arm,strict,{n:result[n]['all']['trace']for n in ('dev','length','structure')},flush=True)

if __name__=='__main__':main()
