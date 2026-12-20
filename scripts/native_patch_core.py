import torch
from torch import nn


class PatchLM(nn.Module):
    def __init__(self,d=32,max_patch=8,threshold=5.):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.local=nn.GRUCell(d,d)
        self.global_cell=nn.GRUCell(d,d)
        self.entropy_head=nn.Linear(d,256)
        self.out=nn.Linear(2*d,256)
        self.max_patch=max_patch
        self.threshold=threshold
    def forward(self,x,state=None):
        b,_t=x.shape
        h,g,p,n=state if state is not None else (self.emb.weight.new_zeros(b,self.emb.embedding_dim),self.emb.weight.new_zeros(b,self.emb.embedding_dim),self.emb.weight.new_zeros(b,self.emb.embedding_dim),x.new_zeros(b))
        ys=[]; aux=[]; count=0
        for token in x.unbind(1):
            h=self.local(self.emb(token),h)
            p=p+h
            n=n+1
            z=self.entropy_head(h)
            logp=z.float().log_softmax(-1)
            entropy=-(logp.exp()*logp).sum(-1)/0.6931471805599453
            ids=((entropy.detach()>self.threshold)|(n>=self.max_patch)).nonzero().flatten()
            if ids.numel():
                g=g.index_copy(0,ids,self.global_cell(p[ids]/n[ids,None],g[ids]))
                p=p.index_fill(0,ids,0)
                n=n.index_fill(0,ids,0)
            count+=ids.numel()
            ys.append(self.out(torch.cat((h,g),-1)))
            aux.append(z)
        return torch.stack(ys,1),torch.stack(aux,1),(h,g,p,n),count
def smoke():
    torch.set_num_threads(1)
    for threshold in (0.,7.,9.):
        torch.manual_seed(17)
        m=PatchLM(threshold=threshold)
        x=torch.randint(256,(2,33))
        y,a,s,c=m(x)
        z,_b,u,k=m(x[:,:11])
        w,_e,v,l=m(x[:,11:],u)
        torch.testing.assert_close(y,torch.cat((z,w),1))
        for q,r in zip(s,v):torch.testing.assert_close(q,r)
        assert c==k+l
        loss=nn.functional.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten())+.1*nn.functional.cross_entropy(a[:,:-1].flatten(0,1),x[:,1:].flatten())
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        print({'threshold': threshold,'global_updates': c,'bytes': x.numel()},flush=True)
if __name__=='__main__':smoke()
