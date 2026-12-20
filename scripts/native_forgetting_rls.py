import torch


def update(s,p,k,v,lam):
    u=p@k
    g=u/(lam+k@u)
    return s+g[:,None]*(v-k@s)[None,:],(p-g[:,None]*u[None,:])/lam
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32,64):
            k=torch.randn(256,d,dtype=torch.float64)/d**.5
            w=torch.randn(d,d,dtype=k.dtype)
            v=k@w
            v[128:]=k[128:]@(-w)
            for mode in (1.,.999,.99,.95,"variable"):
                eye=torch.eye(d,dtype=k.dtype)
                s=torch.zeros_like(eye)
                p=eye/.1
                a=.1*eye
                b=torch.zeros_like(eye)
                errors=[]
                for i,(x,y) in enumerate(zip(k,v)):
                    lam=(.95+.05*torch.sigmoid(x[0])) if mode=="variable" else mode
                    errors.append(float((x@s-y).square().mean()))
                    s,p=update(s,p,x,y,lam)
                    a=lam*a+x[:,None]*x[None,:]
                    b=lam*b+x[:,None]*y[None,:]
                    if i+1 in (16,128,144,256):
                        torch.testing.assert_close(s,torch.linalg.solve(a,b),atol=1e-7,rtol=1e-7)
                print({"seed": seed,"d": d,"mode": mode,"pre": sum(errors[96:128])/32,"post": sum(errors[128:160])/32,"late": sum(errors[-32:])/32},flush=True)
if __name__=="__main__": main()
