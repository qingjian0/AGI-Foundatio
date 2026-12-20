import torch

def online(k,v,alpha):
    p=torch.eye(k.shape[1],dtype=k.dtype,device=k.device)/alpha
    m=k.new_zeros(k.shape[1],v.shape[1])
    for x,y in zip(k,v):
        z=p@x; g=z/(1+x@z)
        m=m+torch.outer(g,y-x@m)
        p=p-torch.outer(g,z)
    return m

def batch(k,v,alpha):
    return torch.linalg.solve(k.T@k+alpha*torch.eye(k.shape[1],dtype=k.dtype,device=k.device),k.T@v)

if __name__=='__main__':
    torch.set_num_threads(1)
    worst=[0.]*4
    for seed in range(10):
        torch.manual_seed(seed)
        for n in (4,16,64):
            k=torch.randn(n,8,dtype=torch.double,requires_grad=True)
            v=torch.randn(n,5,dtype=torch.double,requires_grad=True)
            a=torch.tensor(.1,dtype=torch.double,requires_grad=True)
            q=torch.randn(8,5,dtype=torch.double)
            x,y=online(k,v,a),batch(k,v,a)
            gx=torch.autograd.grad((x*q).sum(),(k,v,a)); gy=torch.autograd.grad((y*q).sum(),(k,v,a))
            for i,(u,w) in enumerate(zip((x,*gx),(y,*gy))):
                torch.testing.assert_close(u,w,atol=1e-9,rtol=1e-9)
                worst[i]=max(worst[i],(u-w).abs().max().item())
    print('30/30',worst)
