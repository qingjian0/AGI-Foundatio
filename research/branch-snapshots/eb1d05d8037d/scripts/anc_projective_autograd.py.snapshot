import torch

def scan(m,h):
    p=m
    k=1
    while k<len(p):
        p=torch.cat((p[:k],p[k:]@p[:-k]),0)
        p=p/p.abs().amax(dim=(-2,-1),keepdim=True)
        k*=2
    v=p@torch.stack((h,torch.ones_like(h)),-1).unsqueeze(-1)
    return v[...,0,0]/v[...,1,0]

def serial(m,h):
    out=[]
    for a in m:
        h=(a[...,0,0]*h+a[...,0,1])/(a[...,1,0]*h+a[...,1,1]);out.append(h)
    return torch.stack(out)

if __name__=='__main__':
    torch.set_num_threads(1)
    worst=[0.,0.,0.]; n=0
    for seed in range(4):
        torch.manual_seed(seed)
        for t in (1,17,128,1024):
            m=(torch.rand(t,8,2,2,dtype=torch.float64)+.1).requires_grad_()
            h=torch.rand(8,dtype=torch.float64,requires_grad=True)
            a,b=scan(m,h),serial(m,h)
            g=torch.randn_like(a)
            ga=torch.autograd.grad(a,(m,h),g);gb=torch.autograd.grad(b,(m,h),g)
            errors=[(a-b).abs().max().item()]+[(x-y).abs().max().item() for x,y in zip(ga,gb)]
            assert max(errors)<1e-10,errors
            worst=[max(x,y) for x,y in zip(worst,errors)];n+=1
    print(dict(cases=n,state_error=worst[0],matrix_grad_error=worst[1],initial_grad_error=worst[2]))
