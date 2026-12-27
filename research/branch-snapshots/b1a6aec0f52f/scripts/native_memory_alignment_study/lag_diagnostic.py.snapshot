"""Frozen checkpoint lag sweep and actual state intervention diagnostic."""
import argparse,json,hashlib,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
import aligned_readout as a
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('arm',choices=('matrix','recurrent','zero'));x=p.parse_args()
 torch.set_num_threads(1);rows,gen,test,_=a.qr.prep();hold=[r for r in rows if not r[1]]
 path=Path(f'align-{x.seed}-{x.arm}.pt');assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['checkpoint_sha']
 model,_=a.qr.build(x.seed);head=a.Readout();s=torch.load(path,weights_only=True);model.load_state_dict(s['model']);head.load_state_dict(s['head']);model.eval();head.eval();out={}
 for lag in (0,1,2,4,8,16,32,64,128):
  vals=[];diffs=[]
  for i in range(0,len(hold),32):
   r=hold[i:i+32];p,w,y=a.batch(r,lag,[False]*len(r));_,state=model(p);_,qs=model(w);words=qs[-1][0].reshape(p.shape[0],2,32);z=head(state,words,x.arm)
   ok=z.argmax(-1)==y;correct=z.gather(1,y[:,None]).squeeze(1);wrong=z.gather(1,(1-y)[:,None]).squeeze(1)
   vals.append(torch.stack((ok.float(),correct-wrong),1).reshape(-1,2,2))
   h=torch.cat([h.flatten(1)for h,m in state],1);m=torch.cat([m[...,:4].flatten(1)for h,m in state],1)
   diffs.append(torch.stack(((h[0::2]-h[1::2]).norm(dim=1),(m[0::2]-m[1::2]).norm(dim=1)),1))
  v=torch.cat(vals);f=torch.cat(diffs);out[str(lag)]=dict(accuracy=float(v[:,:,0].mean()),both=float(v[:,:,0].bool().all(1).float().mean()),mean_margin=float(v[:,:,1].mean()),recurrent_diff_median=float(f[:,0].median()),matrix_diff_median=float(f[:,1].median()))
 Path(f'lag-{x.seed}-{x.arm}.json').write_text(json.dumps(out,indent=2));print(x.seed,x.arm,out,flush=True)
if __name__=='__main__':main()
