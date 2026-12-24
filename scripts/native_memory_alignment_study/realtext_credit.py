"""Match real-text continuation, and evaluate actual repeated identifiers at 64–256 byte lag."""
import argparse,random,hashlib,json,math,time,statistics,os,resource,re
from pathlib import Path
import torch
from torch.nn import functional as F
from agi_ai.anc_scalable import ScalableANC
sha=lambda b:hashlib.sha256(b).hexdigest()
grams=lambda b:{b[i:i+32] for i in range(len(b)-31)}
trainnames=('intro.rst','modules.rst','errors.rst','controlflow.rst','functional.rst','logging.rst')
holdnames=('hold.rst','julia.md','rust.md')
def prep():
    docs={}
    for p in json.load(open('credit-text-pins.json')):
        b=Path(p['file']).read_bytes();assert sha(b)==p['sha256'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==p['blob'];docs[p['file']]=b
    hg=set().union(*(grams(docs[n]) for n in holdnames));tg=set().union(*(grams(docs[n])for n in trainnames))
    pools={};seen=set();test={};cases={}
    for n in trainnames:
        b=docs[n];rows=[]
        for i in range(0,len(b)-128,129):
            w=b[i:i+129];h=sha(w[1:])
            if h not in seen and not grams(w)&hg:rows.append((i,w,h));seen.add(h)
        assert rows;pools[n]=rows
    pattern=re.compile(rb'(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{4,19}(?![A-Za-z0-9_])')
    for n in holdnames:
        b=docs[n];rows=[];i=0
        while i+1025<=len(b) and len(rows)<4:
            w=b[i:i+1025]
            if not grams(w)&tg:rows.append((i,w,sha(w)));i+=1025
            else:i+=1
        assert len(rows)==4;test[n]=rows
        # Case definition frozen by source order; one case per unique word per document.
        # Previous complete occurrence 64–256 bytes back, never in common last64.
        eligible=[];seenwords=set();last_end=-1
        for m in pattern.finditer(b):
            j=m.start();word=m.group()
            if j<256 or word.lower() in seenwords or j<last_end+64:continue
            remote=b[j-256:j-64];local=b[j-64:j]
            if not re.search(rb'(?<![A-Za-z0-9_])'+re.escape(word)+rb'(?![A-Za-z0-9_])',remote) or word.lower() in local.lower():continue
            w=b[j-256:m.end()]
            if grams(w)&tg:continue
            # same-document remote replacement: disjoint, no target word, same 192-byte length.
            cand=next(((k,b[k:k+192]) for k in range(0,len(b)-191,193) if (k+192<=j-256 or k>=m.end()) and word.lower() not in b[k:k+192].lower() and not grams(b[k:k+192])&tg),None)
            if cand is None:continue
            k,swap=cand;eligible.append((j,w,word,k,swap));seenwords.add(word.lower());last_end=m.end()
            if len(eligible)==32:break
        assert len(eligible)>=8,(n,len(eligible));cases[n]=eligible
    meta=dict(pools={n:len(v)for n,v in pools.items()},pool_positions=sum(len(v)*128 for v in pools.values()),panels={n:[[i,h,len(w)-1]for i,w,h in v]for n,v in test.items()},cases={n:[dict(offset=j,span_sha256=sha(w),target_sha256=sha(word),target_bytes=len(word),swap_offset=k,swap_sha256=sha(swap))for j,w,word,k,swap in v]for n,v in cases.items()})
    return pools,test,cases,meta
def model():
    return ScalableANC(32,2,8,8).use_serial_adjoint().use_memory_backend('chunked',32)
def detached(s):return tuple((h.detach(),m.detach())for h,m in s)
def chunks(m,ids,truncate=False):
    state=None;outputs=[]
    for x in ids.split(32,dim=1):
        out,state=m(x,state);outputs.append(out)
        if truncate:state=detached(state)
    return torch.cat(outputs,1)
@torch.no_grad()
def ev(m,test,cases):
    m.eval();bpb={};conditional={};case_rows=[]
    for n,rows in test.items():
        vals=[]
        for i,w,h in rows:
            x=torch.tensor(list(w),dtype=torch.long)
            for st in range(0,1024,256):
                a=x[st:st+257];out,_=m(a[:-1][None]);vals.append(float(F.cross_entropy(out[0],a[1:],reduction='sum')))
        bpb[n]=math.fsum(vals)/(4096*math.log(2))
    for n,rows in cases.items():
        totals={k:[] for k in ('real','swap','reset_all','reset_memory','reset_recurrent')}
        for j,w,word,k,swap in rows:
            prefix=torch.tensor(list(w[:192]),dtype=torch.long)[None];core=torch.tensor(list(w[192:]),dtype=torch.long)[None]
            _,state=m(prefix)
            _,swapped=m(torch.tensor(list(swap),dtype=torch.long)[None])
            controls=dict(real=state,swap=swapped,reset_all=None,reset_memory=tuple((h,None)for h,s in state),reset_recurrent=tuple((None,s)for h,s in state))
            row={}
            for name,s in controls.items():
                y,_=m(core[:,:-1],s);z=float(F.cross_entropy(y[0,63:],core[0,64:],reduction='sum'));totals[name].append(z);row[name]=z/(len(word)*math.log(2))
            case_rows.append(dict(source=n,offset=j,bytes=len(word),bpb=row))
        denominator=sum(len(word)for _,_,word,_,_ in rows)*math.log(2);conditional[n]={k:math.fsum(v)/denominator for k,v in totals.items()}
    return dict(general=bpb,conditional=conditional,cases=case_rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=('full','detach'));p.add_argument('--steps',type=int,default=400);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);os.umask(0o077)
    pools,test,cases,meta=prep();rng=random.Random(67200+a.seed);perm={n:list(range(len(v)))for n,v in pools.items()};ptr={n:0 for n in pools}
    for n in pools:rng.shuffle(perm[n])
    schedule=[];digest=hashlib.sha256();positions=set()
    for step in range(a.steps):
        rows=[]
        for z in range(4):
            n=trainnames[(step*4+z)%len(trainnames)]
            if ptr[n]==len(perm[n]):rng.shuffle(perm[n]);ptr[n]=0
            i,w,h=pools[n][perm[n][ptr[n]]];ptr[n]+=1;rows.append(w);positions.add((n,i));digest.update(w)
        schedule.append(torch.tensor([list(w)for w in rows],dtype=torch.long))
    cp=Path(f'weights/text-{a.seed}-dense.pt');r=json.load(open(f'text-{a.seed}-dense.json'));assert sha(cp.read_bytes())==r['checkpoint_sha256']
    s=torch.load(cp,weights_only=True);assert s['step']==1000 and s['seed']==a.seed
    m=model();assert sum(x.numel()for x in m.parameters())==24530;m.load_state_dict(s['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['rng'])
    for g in opt.param_groups:g['lr']=.001
    # Numerical streaming parity before training, same mathematical backend and history.
    with torch.no_grad():
        whole,_=m(schedule[0][:,:-1]);split=chunks(m,schedule[0][:,:-1]);assert torch.allclose(whole,split,atol=2e-5,rtol=2e-5)
    before=ev(m,test,cases);print(a.seed,a.arm,'baseline',before['general'],before['conditional'],flush=True)
    times=[];losses=[]
    for step,ids in enumerate(schedule,1):
        m.train();t=time.perf_counter();opt.zero_grad(set_to_none=True);out=chunks(m,ids[:,:-1],a.arm=='detach');loss=F.cross_entropy(out.reshape(-1,256),ids[:,1:].reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()));assert math.isfinite(losses[-1])
        if step%100==0:print(a.seed,a.arm,step,statistics.mean(losses[-100:]),flush=True)
    after=ev(m,test,cases);out=Path(f'credit-{a.seed}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),seed=a.seed,arm=a.arm,step=1000+a.steps,parent_sha256=r['checkpoint_sha256'],rng=torch.get_rng_state(),train_digest=digest.hexdigest()),out)
    result=dict(seed=a.seed,arm=a.arm,parameters=24530,updates=a.steps,processed_target_bytes=a.steps*512,distinct_target_positions=len(positions)*128,parent_sha256=r['checkpoint_sha256'],train_digest=digest.hexdigest(),checkpoint_sha256=sha(out.read_bytes()),first_loss=losses[0],losses=losses,before=before,after=after,meta=meta,elapsed=sum(times),rate=a.steps*512/sum(times),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(f'credit-{a.seed}-{a.arm}.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('done',a.seed,a.arm,after['general'],after['conditional'],flush=True)
if __name__=='__main__':main()
