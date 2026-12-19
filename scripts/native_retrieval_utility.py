import torch
from torch import nn
from torch.nn.functional import cross_entropy,normalize
from native_retrieval_lm import RetrievalLM

def batch(g,b,n):
    keys=torch.rand(b,64,generator=g).argsort(-1)[:,:n]+1
    vals=torch.randint(65,129,(b,n),generator=g)
    idx=torch.randint(n,(b,1),generator=g)
    prompt=torch.stack((keys,vals),-1).flatten(1)
    return torch.cat((prompt,torch.full((b,1),129),keys.gather(1,idx)),1),vals.gather(1,idx).squeeze(1),idx.squeeze(1)

class Model(RetrievalLM):
    def forward(self,tokens):
        x=self.emb(tokens)
        for block in self.blocks:
            x,_=block(x)
        q=normalize(self.q(x[:,-1]),dim=-1)
        k=normalize(self.k(x[:,1:-2:2]),dim=-1)
        s=torch.einsum("bd,bnd->bn",q,k)*16
        r=torch.einsum("bn,bnd->bd",s.softmax(-1),self.v(x[:,1:-2:2]))
        h=x[:,-1]+float(self.enabled)*self.gate(x[:,-1]).sigmoid()*r
        return self.norm(h)@self.emb.weight.T,s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for mode in ("baseline","joint","supervised"):
            torch.manual_seed(seed)
            m=Model(mode!="baseline")
            g=torch.Generator().manual_seed(seed+100)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(600):
                x,y,i=batch(g,16,4+4*(step%2))
                z,s=m(x)
                loss=cross_entropy(z,y)
                if mode=="supervised":loss=loss+.3*cross_entropy(s,i)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,y,i=batch(torch.Generator().manual_seed(999),128,n)
                    z,s=m(x)
                    print(dict(seed=seed,mode=mode,n=n,accuracy=float((z.argmax(-1)==y).float().mean()),retrieval=float((s.argmax(-1)==i).float().mean()),nll=float(cross_entropy(z,y))),flush=True)
if __name__=="__main__":main()
