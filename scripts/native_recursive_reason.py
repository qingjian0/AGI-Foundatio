import torch
from torch import nn


class Reason(nn.Module):
    def __init__(self,d=32):
        super().__init__()
        self.emb=nn.Embedding(32,d)
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(d,d)
        self.cell=nn.GRUCell(d,d)
    def forward(self,edges,start,depth):
        keys=self.k(self.emb.weight)
        values=self.emb(edges)
        h=self.emb(start)
        outputs=[]
        for _ in range(depth):
            a=(self.q(h)@keys.T/keys.size(-1)**.5).softmax(-1)
            h=self.cell(torch.bmm(a[:,None],values).squeeze(1),h)
            outputs.append(h@self.emb.weight.T)
        return torch.stack(outputs,1)
def batch(g,b,depth):
    edges=torch.rand(b,32,generator=g).argsort(-1)
    start=torch.randint(32,(b,),generator=g)
    x=start;targets=[]
    for _ in range(depth):
        x=edges.gather(1,x[:,None]).squeeze(1);targets.append(x)
    return edges,start,torch.stack(targets,1)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for intermediate in (False,True):
            torch.manual_seed(seed);m=Reason()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(1500):
                depth=1+step%4
                e,s,t=batch(g,32,depth);y=m(e,s,depth)
                loss=nn.functional.cross_entropy(y.flatten(0,1),t.flatten()) if intermediate else nn.functional.cross_entropy(y[:,-1],t[:,-1])
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for depth in (1,2,4,8,16,32):
                    e,s,t=batch(torch.Generator().manual_seed(999),512,depth)
                    p=m(e,s,depth).argmax(-1)
                    print({'seed': seed,'intermediate': intermediate,'depth': depth,'final': float((p[:,-1]==t[:,-1]).float().mean()),'all_steps': float((p==t).all(-1).float().mean()),'parameters': sum(p.numel() for p in m.parameters())},flush=True)
if __name__=='__main__':main()
