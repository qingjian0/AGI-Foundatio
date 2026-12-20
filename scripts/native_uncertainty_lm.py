import torch
from native_rope import rope
from native_rope_lm import RotaryBlock, RotaryLM
from native_window_attention import local
from torch import nn
from torch.nn.functional import cross_entropy, normalize


class Memory(nn.Module):
    def __init__(self,d,adaptive):
        super().__init__()
        self.proj=nn.Linear(d,3*d)
        self.ctrl=nn.Linear(d+2,2)
        self.adaptive=adaptive
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.proj(x).chunk(3,-1)
        q,k=normalize(q,dim=-1),normalize(k,dim=-1)
        s=x.new_zeros(b,d,d,dtype=torch.float32)
        p=x.new_ones(b,d,dtype=torch.float32)
        h=x.new_zeros(b,1,dtype=torch.float32)
        out=[]
        for i in range(t):
            a=k[:,i].float()
            e=v[:,i].float()-torch.einsum('bd,bdv->bv',a,s)
            err=e.square().mean(-1,keepdim=True)
            z=self.ctrl(torch.cat((x[:,i],(err+1e-6).log(),(h+1e-6).log()),-1)).float().clamp(-12,2).exp()
            p=p+(z[:,:1] if self.adaptive else 1e-5)
            u=p*a
            den=(u*a).sum(-1,keepdim=True)+(z[:,1:] if self.adaptive else .25)
            s=s+(u/den)[:,:,None]*e[:,None,:]
            p=(p-u.square()/den).clamp_min(1e-8)
            h=.9*h+.1*err
            out.append(torch.einsum('bd,bdv->bv',q[:,i].float(),s))
        return torch.stack(out,1).to(x.dtype)
class Block(RotaryBlock):
    def __init__(self,d,window,adaptive):
        super().__init__(d,window)
        self.mem=Memory(d,adaptive)
    def forward(self,x):
        z=self.norm(x);m=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        a=local(rope(q),rope(k),v,self.window)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),x.new_zeros(())
class LM(RotaryLM):
    def __init__(self,adaptive):
        super().__init__(d=32,layers=2,vocab=256,window=16)
        self.blocks=nn.ModuleList([Block(32,16,adaptive) for _ in range(2)])
def main():
    torch.set_num_threads(1)
    for adaptive in (False,True):
        torch.manual_seed(17)
        m=LM(adaptive)
        x=torch.randint(256,(2,33))
        y,_=m(x)
        torch.testing.assert_close(y[:,:17],m(x[:,:17])[0],atol=1e-5,rtol=1e-5)
        loss=cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten())
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        if adaptive:assert m.blocks[0].mem.ctrl.weight.grad.abs().sum()>0
        print({'adaptive': adaptive,'parameters': sum(p.numel() for p in m.parameters()),'loss': float(loss.detach())},flush=True)
if __name__=='__main__':main()
