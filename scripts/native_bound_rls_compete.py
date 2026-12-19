import torch
from torch import nn
from torch.nn.functional import normalize,cross_entropy
from native_rls_lm import RLSLM
from native_learned_rls import LearnedRLS
from native_binding_probe import batch
class BoundRLS(LearnedRLS):
    def __init__(self,d,r,shift):
        super().__init__(d,r)
        self.shift=shift
    def forward(self,x,state=None):
        b,t,d=x.shape
        r=self.key.out_features
        s,p,prev=state if state is not None else (x.new_zeros(b,r,d),torch.eye(r,device=x.device,dtype=x.dtype).expand(b,-1,-1)*10,x.new_zeros(b,d))
        out=[]
        for z in x.unbind(1):
            k=normalize(self.key(prev if self.shift else z),dim=-1)
            q=normalize(self.query(z),dim=-1)
            v=self.value(z)
            out.append((q[:,None]@s).squeeze(1))
            e=v-(k[:,None]@s).squeeze(1)
            lam=.98+.02*self.gate(torch.cat((z,e.square().mean(-1,keepdim=True)),-1)).sigmoid()
            u=(p@k[:,:,None]).squeeze(-1)
            g=u/(lam+(k*u).sum(-1,keepdim=True))
            s=s+g[:,:,None]*e[:,None,:]
            p=(p-g[:,:,None]*u[:,None,:])/lam[:,:,None]
            p=(p+p.transpose(-1,-2))*.5
            prev=z
        return torch.stack(out,1),(s,p,prev)
def model(shift):
    m=RLSLM(d=32,vocab=129,window=4)
    for block in m.blocks: block.mem=BoundRLS(32,19,shift)
    return m
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for shift in (False,True):
            torch.manual_seed(seed)
            m=model(shift)
            x=torch.randint(129,(2,17))
            torch.testing.assert_close(m(x)[0][:,:9],m(x[:,:9])[0],atol=5e-5,rtol=5e-5)
            z=torch.randn(2,17,32)
            mem=m.blocks[0].mem
            y,s=mem(z)
            a,c=mem(z[:,:7])
            b,t=mem(z[:,7:],c)
            torch.testing.assert_close(y,torch.cat((a,b),1))
            for u,v in zip(s,t): torch.testing.assert_close(u,v)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(600):
                x,y=batch(g,8,4 if step<200 else 8)
                opt.zero_grad()
                logits=m(x)[0][:,-8::2]
                loss=cross_entropy(logits.flatten(0,1),y.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            m.eval()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,y=batch(torch.Generator().manual_seed(999),128,n)
                    z=m(x)[0][:,-8::2]
                    print(dict(seed=seed,shift=shift,n=n,params=sum(p.numel() for p in m.parameters()),accuracy=float((z.argmax(-1)==y).float().mean()),nll=float(cross_entropy(z.flatten(0,1),y.flatten()))),flush=True)
if __name__=='__main__':main()
