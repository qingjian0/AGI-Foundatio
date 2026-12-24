"""Diagnostic: learn small arithmetic primitives, then compose via an external explicit program schedule.
Not a unified native executor; the scheduler must not compute arithmetic targets at inference."""
import argparse,sys,random,hashlib,json,collections,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import train_trace as base
import train_states as ts
OPS=('+','*','<')
def oracle(op,a,b):
    if op=='+':return (a+b)%7
    if op=='*':return (a*b)%7
    if op=='<':return int(a<b)
    raise ValueError(op)
def execute(f,p,x,primitive):
    a,b,c,d,k,n=p;v=[x]
    def aff(A,B):return primitive('+',primitive('*',A,v[-1]),B)
    def loop():
        for i in range(n):v.append(primitive('+',aff(a,b),primitive('*',k,i%7)))
    def branch():
        cond=primitive('<',v[-1],c)
        if cond not in (0,1):raise ValueError('bad condition')
        v.append(aff(1,b) if cond else aff(a,d))
    if f=='linear':v.append(aff(a,b));v.append(aff(c,d))
    elif f=='loop':loop()
    elif f=='branch':branch()
    elif f=='loop_branch':
        for _ in range(n):branch()
    elif f=='loop_then_branch':loop();branch()
    elif f=='branch_then_loop':branch();loop()
    else:raise ValueError(f)
    return v
def data():
    manifest,splits=ts.load();keys=set()
    def op(o,a,b):
        keys.add((o,a,b));return oracle(o,a,b)
    for r in splits['train']:
        for x,t in zip(r['inputs'],r['traces']):assert ''.join(map(str,execute(r['family'],r['parameters'],x,op)))==t
    return manifest,splits,sorted(keys)
def masked(key):return (key[1]-key[2])%7 in (2,5)
def prompt(k):o,a,b=k;return f'{a}{o}{b}='
def batch(keys):
    p=[prompt(k)for k in keys];y=[oracle(*k)for k in keys];return base.encode(p,y)
@torch.no_grad()
def table(m):
    m.eval();keys=[(o,a,b)for o in OPS for a in range(7)for b in range(7)]
    z,y=base.logits(m,batch(keys));pred=z.argmax(1)-48
    return {k:int(v)for k,v in zip(keys,pred)}
def evaluate(table,splits,train):
    def pred(o,a,b):
        z=table[o,a,b]
        if not 0<=z<=6:raise ValueError('not digit')
        return z
    groups={}
    for name,rows in splits.items():
        acc=collections.defaultdict(list)
        for r in rows:
            ps=[]
            for x,t in zip(r['inputs'],r['traces']):
                try:p=''.join(map(str,execute(r['family'],r['parameters'],x,pred)))
                except (ValueError,KeyError):p=''
                ps.append((bool(p) and p[-1]==t[-1],p==t))
            item=(sum(a for a,b in ps),sum(b for a,b in ps),int(all(a for a,b in ps)),int(all(b for a,b in ps)))
            acc['all'].append(item);acc[r['family']].append(item)
        groups[name]={k:dict(pairs=len(z),final=sum(x[0]for x in z)/(2*len(z)),trace=sum(x[1]for x in z)/(2*len(z)),both=sum(x[2]for x in z)/len(z),both_trace=sum(x[3]for x in z)/len(z))for k,z in acc.items()}
    metrics={}
    for o in OPS:
        for name,cond in [('seen',lambda k:k in train),('unseen',lambda k:k not in train),('withheld',masked),('all',lambda k:True)]:
            z=[k for k in table if k[0]==o and cond(k)]
            metrics[o+name]=dict(total=len(z),correct=sum(table[k]==oracle(*k)for k in z))
    return groups,metrics
def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('arm',choices=('observed','withheld'));p.add_argument('--steps',type=int,default=1000);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    man,splits,keys=data();train=[k for k in keys if a.arm=='observed' or not masked(k)]
    assert len(train)>50
    m=base.build(a.arch);opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);rng=random.Random(a.seed+7900);dg=hashlib.sha256();losses=[];curve={};elapsed=0
    # Equal updates, 32 examples per update, uniform over observed primitive keys.
    for step in range(1,a.steps+1):
        ks=rng.choices(train,k=32);dg.update(str(ks).encode());b=batch(ks);tick=time.perf_counter();m.train();opt.zero_grad(set_to_none=True);z,y=base.logits(m,b);l=F.cross_entropy(z,y);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();elapsed+=time.perf_counter()-tick;losses.append(float(l.detach()))
        if step%250==0:
            t=table(m);curve[str(step)]={o:sum(t[k]==oracle(*k)for k in t if k[0]==o)/49 for o in OPS};print(a.seed,a.arch,a.arm,step,curve[str(step)],flush=True)
    t=table(m);result,metrics=evaluate(t,splits,set(train))
    path=Path(f'local-{a.seed}-{a.arch}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler_state=rng.getstate(),train_keys=train,step=a.steps,seed=a.seed,arch=a.arch,arm=a.arm),path)
    out=dict(seed=a.seed,arch=a.arch,arm=a.arm,steps=a.steps,parameters=sum(p.numel()for p in m.parameters()),examples=a.steps*32,input_bytes=a.steps*32*4,observed_keys=keys,train_keys=train,table=[[list(k),v]for k,v in t.items()],metrics=metrics,result=result,curve=curve,losses=losses,sample_digest=dg.hexdigest(),elapsed=elapsed,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path(f'local-{a.seed}-{a.arch}-{a.arm}.json').write_text(json.dumps(out,indent=2,allow_nan=False));print('done',a.seed,a.arch,a.arm,metrics,{n:z['all']for n,z in result.items()},flush=True)
if __name__=='__main__':main()
