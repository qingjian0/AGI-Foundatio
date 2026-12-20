import torch
from native_streaming_rfd import update


def merge(a,b,m):
    ba,da,za,fa=a
    bb,db,zb,fb=b
    _,s,h=torch.linalg.svd(torch.cat((fb**.5*ba,bb)),full_matrices=False)
    rho=s[m].square()
    c=(s[:m].square()-rho).clamp_min(0).sqrt()[:,None]*h[:m]
    return c,fb*da+db+rho,fb*za+zb,fa*fb
def block(k,v,m,lam):
    d=k.size(1)
    b=k.new_zeros(m,d)
    z=k.new_zeros(d,v.size(1))
    delta=k.new_zeros(())
    for x,y in zip(k,v): b,delta,z=update(b,delta,z,x,y,lam)
    return b,delta,z,lam**len(k)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            k=torch.randn(256,d,dtype=torch.float64)/d**.5
            v=torch.randn_like(k)
            for m in (4,8,16):
                for lam in (.95,.99,1.):
                    w=lam**torch.arange(255,-1,-1,dtype=k.dtype)
                    c=k.T@(w[:,None]*k)
                    z=k.T@(w[:,None]*v)
                    for size in (8,32,64):
                        nodes=[block(x,y,m,lam) for x,y in zip(k.split(size),v.split(size))]
                        while len(nodes)>1:
                            nodes=[merge(nodes[i],nodes[i+1],m) if i+1<len(nodes) else nodes[i] for i in range(0,len(nodes),2)]
                        b,delta,zz,_f=nodes[0]
                        torch.testing.assert_close(zz,z,atol=1e-9,rtol=1e-9)
                        e=torch.linalg.eigvalsh(c-b.T@b)
                        assert e.min()>=-1e-8 and e.max()<=delta+1e-8
                        print({"seed": seed,"d": d,"m": m,"lam": lam,"block": size,"bound": float(delta),"error": float(e.max())},flush=True)
if __name__=="__main__": main()
