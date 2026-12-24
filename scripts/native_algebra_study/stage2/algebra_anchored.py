"""Matched continuation from CE control; anchor algebra equations with observed labels.
Separate derived-supervision arm uses only proof closure, not unknown oracle.
"""
import argparse,hashlib,json,os,random,time
from pathlib import Path
import torch
import torch.nn.functional as F
import algebra_generalization as a

def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arch',choices=('anc','attention'));p.add_argument('mask',type=int,choices=a.MASKS);p.add_argument('arm',choices=('ce_continue','anchored','derived'));p.add_argument('--steps',type=int,default=400);args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);os.umask(0o077)
    seed,arch,mask,arm=args.seed,args.arch,args.mask,args.arm
    train,hidden=a.split_keys(mask);observed={k:a.local.oracle(*k)for k in train}
    # All derived targets are obtained by equality propagation from observed labels.
    closure,journal=a.symbolic_closure(observed)
    assert all(k in closure for k in hidden)
    manifest,splits=a.ts.load()
    X=torch.tensor([list(a.local.prompt(k).encode())for k in a.KEYS]);I=torch.tensor([a.INDEX[k]for k in train]);Y=torch.tensor([48+observed[k]for k in train])
    H=torch.tensor([a.INDEX[k]for k in hidden]);HY=torch.tensor([48+closure[k]for k in hidden])
    known=torch.zeros(len(a.KEYS),dtype=torch.bool);known[I]=True
    fixed=torch.zeros(len(a.KEYS),a.N);fixed[I,Y-48]=1
    orig=Path(f'alg-{seed}-{arch}-{mask}-ce.pt');report=json.loads(orig.with_suffix('.json').read_text())
    assert hashlib.sha256(orig.read_bytes()).hexdigest()==report['checkpoint_sha']
    ck=torch.load(orig,weights_only=True);assert ck['step']==600 and ck['observed_keys']==train
    m=a.base.build(arch);m.load_state_dict(ck['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False);opt.load_state_dict(ck['optimizer'])
    for g in opt.param_groups:g['lr']=.001
    torch.set_rng_state(ck['rng']);rng=random.Random(seed+mask+910);ds=hashlib.sha256();losses=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        m.train();opt.zero_grad(set_to_none=True);z=m(X)[0][:,-1]
        chosen=torch.tensor(rng.sample(range(len(train)),91))
        if arm=='derived':
            ids=torch.cat((I[chosen],H));labels=torch.cat((Y[chosen],HY))
        else:ids=I;labels=Y
        assert len(ids)==119
        ds.update(bytes(ids.tolist()));ds.update(bytes(labels.tolist()))
        ce=F.cross_entropy(z[ids],labels)
        probs=z[:,48:55].softmax(-1);anchored=torch.where(known[:,None],fixed,probs).reshape(3,7,7,7)
        comm,assoc,dist,ent=a.algebra_loss(anchored)
        factor=min(1.,step/80)
        loss=ce+factor*(2*comm+2*assoc+2*dist+.05*ent) if arm=='anchored' else ce
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append([float(v.detach())for v in (ce,comm,assoc,dist,ent,loss)])
        if step%100==0:print(seed,arch,mask,arm,step,losses[-1],flush=True)
    m.eval()
    with torch.no_grad():z=m(X)[0][:,-1]
    t={k:int(v)-48 for k,v in zip(a.KEYS,z.argmax(-1))}
    result=a.eval_program(t,splits,train);strict=a.metrics(t,train,hidden)
    path=Path(f'cont-{seed}-{arch}-{mask}-{arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),sampler_state=rng.getstate(),step=600+args.steps,base_sha=report['checkpoint_sha'],observed_keys=train,arch=arch,mask=mask,arm=arm,seed=seed),path)
    r=dict(seed=seed,arch=arch,mask=mask,arm=arm,steps=args.steps,total_steps=600+args.steps,parameters=sum(p.numel()for p in m.parameters()),base_sha=report['checkpoint_sha'],label_digest=ds.hexdigest(),input_bytes=args.steps*X.numel(),supervised_labels=args.steps*119,observed_label_uses=args.steps*(91 if arm=='derived' else 119),derived_label_uses=args.steps*(28 if arm=='derived' else 0),unlabeled_heldout_prompts=args.steps*(0 if arm=='derived' else 28),closure_labels=len(journal),losses=losses,metrics=strict,violations=a.violations(t),table=[[list(k),v]for k,v in t.items()],program=result,seconds=time.perf_counter()-start,checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    Path(f'cont-{seed}-{arch}-{mask}-{arm}.json').write_text(json.dumps(r,allow_nan=False));print('done',seed,arch,mask,arm,strict,{n:result[n]['all']['trace']for n in ('dev','length','structure')},flush=True)
if __name__=='__main__':main()
