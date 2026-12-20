import torch
from torch.nn.functional import normalize


def pack(k):
    scale=k.abs().amax(-1,keepdim=True).clamp_min(1e-12)/7
    c=(k/scale).round().clamp(-7,7).to(torch.int16)+7
    return (c[:,0::2]|(c[:,1::2]<<4)).to(torch.uint8),scale
def unpack(c,s):
    a=(c&15).float()-7
    b=(c>>4).float()-7
    return torch.stack((a,b),-1).flatten(1)*s
def shortlist(q,c,s,top,block=2048):
    vals=q.new_empty(q.size(0),0)
    ids=torch.empty(q.size(0),0,dtype=torch.long)
    for i in range(0,len(c),block):
        z=q@unpack(c[i:i+block],s[i:i+block]).T
        v,j=z.topk(min(top,z.size(1)),dim=-1)
        vals,p=torch.cat((vals,v),1).topk(min(top,vals.size(1)+v.size(1)),dim=-1)
        ids=torch.cat((ids,j+i),1).gather(1,p)
    return ids
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (1024,16384,65536):
            g=torch.Generator().manual_seed(seed)
            k=normalize(torch.randn(n,64,generator=g),dim=-1)
            c,s=pack(k)
            assert c.numel()==n*32
            torch.testing.assert_close(unpack(c,s),(k/s).round().clamp(-7,7)*s)
            target=torch.randint(n,(128,),generator=g)
            noise=torch.randn(128,64,generator=g)
            for sigma in (.1,.3,.6):
                q=normalize(k[target]+sigma*noise,dim=-1)
                ref=(q@k.T).argmax(-1)
                for top in (1,4,16,64):
                    ids=shortlist(q,c,s,top)
                    v=(q[:,None]*k[ids]).sum(-1)
                    pred=ids.gather(1,v.argmax(-1,keepdim=True)).squeeze(1)
                    print({"seed": seed,"n": n,"sigma": sigma,"top": top,"recall": float((pred==ref).float().mean()),"target": float((pred==target).float().mean()),"exact": float((ref==target).float().mean()),"code_bytes": c.numel()+4*s.numel(),"source_bytes": 4*k.numel()},flush=True)
if __name__=="__main__":main()
