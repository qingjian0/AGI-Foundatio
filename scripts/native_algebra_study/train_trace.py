"""Matched-byte, matched-step three-arm training for bounded Python tracing."""
import argparse,json,hashlib,random,math,time,resource,statistics
from pathlib import Path
from collections import defaultdict
import torch
from torch import nn
import torch.nn.functional as F
from agi_ai.anc_scalable import ScalableANC
from program_trace import make,evaluate
def sha(b):return hashlib.sha256(b).hexdigest()
class GRU(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(256,28);self.gru=nn.GRU(28,28,2,batch_first=True);self.out=nn.Linear(28,256,bias=False)
    def forward(self,x):return self.out(self.gru(self.embed(x))[0]),None
class Attention(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(256,32)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(32,4,58,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2))
        self.norm=nn.LayerNorm(32)
        pos=torch.arange(256)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,32,2)/32)
        pe=torch.stack((pos.sin(),pos.cos()),-1).flatten(1)
        self.register_buffer('pe',pe,persistent=False)
    def forward(self,x):
        v=self.embed(x)+self.pe[:x.shape[1]]
        mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device).triu(1)
        for b in self.blocks:v=b(v,src_mask=mask,is_causal=True)
        return F.linear(self.norm(v),self.embed.weight),None
def build(arm):
    if arm=='gru':return GRU()
    if arm=='attention':return Attention()
    m=ScalableANC(32,2,8,8).use_serial_adjoint()
    # Fixed chunked backend; no-history uses identical weights, ignores historical matrix.
    m.use_memory_backend('chunked',32)
    if arm=='nohist':
        for b in m.blocks:b.memory.stateless_control=True;b.memory.chunked_scan=False
    return m
def encode(prompts,targets):
    lens=torch.tensor([len(x.encode()) for x in prompts])
    data=torch.zeros(len(prompts),int(lens.max()),dtype=torch.long)
    for i,p in enumerate(prompts):data[i,:lens[i]]=torch.tensor(list(p.encode()))
    return data,lens,torch.tensor([48+x for x in targets])
def logits(m,b):
    x,l,y=b;z,_=m(x);return z[torch.arange(len(x)),l-1],y
def read_split(n,manifest):
    b=Path(n+'.jsonl').read_bytes();assert sha(b)==manifest[n]['sha256'];r=[json.loads(x)for x in b.splitlines()]
    return r
def batch(rows):
    return encode([p for r in rows for p in r['prompts']],[a for r in rows for a in r['answers']])
def format_control(rows):
    out=[]
    for r in rows:
        qs=[make(r['family'],r['parameters'],x,'q','j','alternate') for x in r['inputs']]
        assert [x[1]for x in qs]==r['answers'];out.append(dict(**{k:v for k,v in r.items() if k!='prompts'},prompts=[x[0]for x in qs]))
    return out
@torch.no_grad()
def score(m,rows,blind=False):
    m.eval();groups=defaultdict(list)
    for i in range(0,len(rows),32):
        r=rows[i:i+32];data=batch(r)
        if blind:
            data=encode([p[-10:]for row in r for p in row['prompts']],[a for row in r for a in row['answers']])
        z,y=logits(m,data);pred=z.argmax(1);con=z[:,48:55].argmax(1)+48
        ce=F.cross_entropy(z,y,reduction='none')
        for j,row in enumerate(r):
            a=2*j;u=pred[a:a+2]==y[a:a+2];c=con[a:a+2]==y[a:a+2]
            item=dict(correct=int(u.sum()),both=int(u.all()),constrained=int(c.sum()),con_both=int(c.all()),same=int(pred[a]==pred[a+1]),loss=float(ce[a:a+2].sum()),predictions=[int(x)for x in pred[a:a+2]],truth=[int(x)for x in y[a:a+2]])
            groups[row['family']].append(item);groups['all'].append(item)
    return {n:dict(pairs=len(v),accuracy=sum(x['correct']for x in v)/(2*len(v)),both=sum(x['both']for x in v)/len(v),constrained=sum(x['constrained']for x in v)/(2*len(v)),con_both=sum(x['con_both']for x in v)/len(v),same=sum(x['same']for x in v)/len(v),nll=statistics.mean(x['loss']/2 for x in v))for n,v in groups.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=['anc','nohist','gru','attention']);p.add_argument('--steps',type=int,default=800);p.add_argument('--task',choices=('execute','input'),default='execute');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    manifest=json.load(open('trace-manifest.json'));splits={n:read_split(n,manifest)for n in manifest};splits['format_control']=format_control(splits['dev'])
    if a.task=='input':
        for name,rows in splits.items():
            for row in rows:
                old=row['prompts'];row['prompts']=[q.replace('# What does this print?\n','# What is first value? \n').replace('# Find the printed integer.\n','# Find the first integer.  \n').replace('# output: ','# input : ').replace('# result: ','# input : ') for q in old];row['answers']=row['inputs']
                assert all(len(a.encode())==len(b.encode()) for a,b in zip(old,row['prompts']))
    train=splits['train'];rng=random.Random(a.seed+80281);order=list(range(len(train)));rng.shuffle(order);pointer=0;digest=hashlib.sha256();seen=set();count=0;pad_count=0
    m=build(a.arm);params=sum(x.numel()for x in m.parameters());assert params in (24530,24080,24564)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False);t0=time.perf_counter();curve={};losses=[];train_seconds=0
    for step in range(1,a.steps+1):
        batch_indices=[]
        while len(batch_indices)<8:
            if pointer==len(order):rng.shuffle(order);pointer=0
            batch_indices.append(order[pointer]);pointer+=1
        for j in batch_indices:digest.update(j.to_bytes(4,'little'));seen.add(j)
        b=batch([train[j]for j in batch_indices]);count+=int(b[1].sum());pad_count+=b[0].numel()
        t=time.perf_counter();m.train();opt.zero_grad(set_to_none=True);z,y=logits(m,b);loss=F.cross_entropy(z,y);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        train_seconds+=time.perf_counter()-t;losses.append(float(loss.detach()))
        if step%200==0 or step==a.steps:
            curve[str(step)]=score(m,splits['dev'])['all'];print(a.seed,a.arm,step,statistics.mean(losses[-200:]),curve[str(step)],flush=True)
    final={n:score(m,v)for n,v in splits.items()};blind={n:score(m,v,True)for n,v in splits.items() if n!='train'}
    tag='trace' if a.task=='execute' else 'trace-input'
    path=Path(f'{tag}-{a.seed}-{a.arm}.pt');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),seed=a.seed,arm=a.arm,step=a.steps,sample_digest=digest.hexdigest(),sampler_state=rng.getstate(),order=order,pointer=pointer,manifest=manifest),path)
    report=dict(task=a.task,seed=a.seed,arm=a.arm,parameters=params,steps=a.steps,targets=a.steps*16,processed_input_bytes=count,padded_input_elements=pad_count,distinct_pairs=len(seen),unique_input_bytes=sum(len(p.encode())for j in seen for p in train[j]['prompts']),sample_digest=digest.hexdigest(),curves=curve,losses=losses,final=final,blind=blind,checkpoint_sha256=sha(path.read_bytes()),elapsed=time.perf_counter()-t0,train_seconds=train_seconds,rate=count/train_seconds,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(f'{tag}-{a.seed}-{a.arm}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('done',a.seed,a.arm,{n:v['all']for n,v in final.items()},flush=True)
if __name__=='__main__':main()
