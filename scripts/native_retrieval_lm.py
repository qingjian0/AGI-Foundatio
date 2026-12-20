import torch
from native_scale_compete import ScaledLM
from native_text_pointer import batch
from torch import nn


class RetrievalLM(ScaledLM):
    def __init__(self,enabled):
        super().__init__(32,2,True)
        self.enabled=enabled
        self.q=nn.Linear(32,32)
        self.k=nn.Linear(32,32)
        self.v=nn.Linear(32,32)
        self.gate=nn.Linear(32,32)
    def forward(self,tokens):
        x=self.emb(tokens)
        for block in self.blocks:
            x,_=block(x)
        q=nn.functional.normalize(self.q(x),dim=-1)
        k=nn.functional.normalize(self.k(x),dim=-1)
        s=q@k.transpose(-1,-2)*16
        t=torch.arange(tokens.size(1),device=tokens.device)
        s=s.masked_fill(t[None,:]>t[:,None],float("-inf"))
        r=s.softmax(-1)@self.v(x)
        x=x+float(self.enabled)*self.gate(x).sigmoid()*r
        return self.norm(x)@self.emb.weight.T
@torch.no_grad()
def evaluate(m,z):
    x=z[:,:-2]
    for _ in range(2):
        x=torch.cat((x,m(x)[:,-1:].argmax(-1)),1)
    return float((x[:,-2:]==z[:,-2:]).all(-1).float().mean())
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for enabled in (False,True):
            torch.manual_seed(seed);m=RetrievalLM(enabled)
            g=torch.Generator().manual_seed(seed+100)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            z=batch(g,2,4,1,"permutation")
            with torch.no_grad():
                torch.testing.assert_close(m(z)[:,:-2],m(z[:,:-2]),atol=1e-4,rtol=1e-4)
            for step in range(1,601):
                z=batch(g,8,4,1+step%2,"permutation")
                y=m(z[:,:-1])[:,-2:]
                loss=nn.functional.cross_entropy(y.flatten(0,1),z[:,-2:].reshape(-1))
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            for n in (4,8,16):
                for depth in (1,2,4):
                    z=batch(torch.Generator().manual_seed(999),64,n,depth,"permutation")
                    print({"seed": seed,"enabled": enabled,"n": n,"depth": depth,"free_exact": evaluate(m,z)},flush=True)
if __name__=="__main__":main()
