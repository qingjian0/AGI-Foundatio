import torch


def update(s,p,k,v):
    u=p@k
    g=u/(1+k@u)
    return s+g[:,None]*(v-k@s)[None,:],p-g[:,None]*u[None,:]
def smoke():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32,64):
            k=torch.randn(256,d,dtype=torch.float64)/d**.5
            v=torch.randn(256,d,dtype=torch.float64)
            for alpha in (.01,.1,1.):
                eye=torch.eye(d,dtype=k.dtype)
                s=torch.zeros_like(eye)
                p=eye/alpha
                for i in range(len(k)):
                    s,p=update(s,p,k[i],v[i])
                    if i+1 in (1,16,64,128,256):
                        a=k[:i+1].T@k[:i+1]+alpha*eye
                        ref=torch.linalg.solve(a,k[:i+1].T@v[:i+1])
                        torch.testing.assert_close(s,ref,atol=1e-8,rtol=1e-8)
                        torch.testing.assert_close(p,torch.linalg.solve(a,eye),atol=1e-8,rtol=1e-8)
                print({"seed": seed,"d": d,"alpha": alpha,"mse": float((k@s-v).square().mean())},flush=True)
if __name__=="__main__":
    smoke()
