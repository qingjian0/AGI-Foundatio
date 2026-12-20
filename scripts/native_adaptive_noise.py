import torch
from torch import nn
from torch.nn.functional import normalize


def stream(g,b,t,d):
    k=normalize(torch.randn(b,t,d,generator=g),dim=-1)
    w=torch.randn(b,d,d,generator=g)
    y=k@w
    sigma=torch.where(torch.rand(b,t,1,generator=g)<.25,1.,.05)
    return k,y+sigma*torch.randn(y.shape,generator=g),y,sigma
def run(k,v,mode,net,sigma):
    b,t,d=k.shape
    p=k.new_ones(b,d)
    s=k.new_zeros(b,d,d)
    out=[]
    for i in range(t):
        x=k[:,i];e=v[:,i]-torch.einsum('bd,bdv->bv',x,s)
        p=p+1e-5
        u=p*x
        q=(x*u).sum(-1,keepdim=True)
        if mode=='learned':
            r=net(torch.cat((e.square().mean(-1,keepdim=True).add(1e-6).log(),q.add(1e-6).log()),-1)).clamp(-9,3).exp()
        elif mode=='oracle':r=sigma[:,i].square()
        else:r=.25
        den=q+r
        gain=u/den
        s=s+gain[:,:,None]*e[:,None,:]
        p=(p-u.square()/den).clamp_min(1e-8)
        out.append(torch.einsum('bd,bdv->bv',x,s))
    return torch.stack(out,1)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        g=torch.Generator().manual_seed(seed+100)
        for _ in range(200):
            k,v,y,sigma=stream(g,8,64,16)
            loss=(run(k,v,'learned',net,sigma)-y).square().mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            for d in (16,32):
                k,v,y,sigma=stream(torch.Generator().manual_seed(999),32,256,d)
                for mode in ('fixed','learned','oracle'):
                    pred=run(k,v,mode,net,sigma)
                    print({'seed': seed,'d': d,'mode': mode,'mse': float((pred[:,128:]-y[:,128:]).square().mean()),'covariance_elements': d},flush=True)
if __name__=='__main__':main()
