import torch
from native_dual_uncertainty import data
from torch import nn


def run(k,v,net,mode):
    b,t,d=k.shape
    p=k.new_ones(b,d);s=k.new_zeros(b,d,d);h=k.new_zeros(b,1)
    out=[]
    for i in range(t):
        x=k[:,i];e=v[:,i]-torch.einsum('bd,bdv->bv',x,s)
        a=e.square().mean(-1,keepdim=True)
        f=torch.cat(((a+1e-6).log(),(h+1e-6).log(),(p.mean(-1,keepdim=True)+1e-6).log()),-1)
        z=net(f);qr=z[:,:2].clamp(-12,2).exp()
        q=torch.cat((torch.full_like(a,1e-5),torch.full_like(a,1e-5),qr[:,:1]),1)
        r=torch.cat((torch.full_like(a,.25),qr[:,1:],qr[:,1:]),1)
        prior=p[:,None,:]+q[:,:,None]
        u=prior*x[:,None,:]
        den=r+(u*x[:,None,:]).sum(-1)
        gain=u/den[:,:,None]
        post=(prior-u*gain).clamp_min(1e-8)
        if mode=='mix':w=z[:,2:].softmax(-1)
        else:w=torch.nn.functional.one_hot(torch.full((b,),int(mode),device=k.device),3).to(k.dtype)
        g=(w[:,:,None]*gain).sum(1)
        s=s+g[:,:,None]*e[:,None,:]
        p=(w[:,:,None]*post).sum(1)+(w[:,:,None]*(gain-g[:,None,:]).square()).sum(1)*a
        h=.9*h+.1*a
        out.append(torch.einsum('bd,bdv->bv',x,s))
    return torch.stack(out,1)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for mode in ('0','1','2','mix'):
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(3,16),nn.SiLU(),nn.Linear(16,5))
            opt=torch.optim.AdamW(net.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            if mode!='0':
                for _ in range(150):
                    k,v,y=data(g,8,64,16)
                    loss=(run(k,v,net,mode)-y).square().mean()
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for d in (16,32):
                    k,v,y=data(torch.Generator().manual_seed(999),32,256,d)
                    e=(run(k,v,net,mode)-y).square()
                    print({'seed': seed,'mode': mode,'d': d,'pre': float(e[:,96:128].mean()),'early': float(e[:,128:160].mean()),'late': float(e[:,224:].mean())},flush=True)
if __name__=='__main__':main()
