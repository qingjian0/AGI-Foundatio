import torch
from native_mtp import MultiTokenLM


@torch.no_grad()
def greedy(m,x,n):
    for _ in range(n):
        h,_=m.features(x)
        x=torch.cat((x,(h[:,-1:]@m.emb.weight.T).argmax(-1)),1)
    return x

@torch.no_grad()
def speculative(m,x,n):
    assert x.size(0)==1 and not m.training
    end=x.size(1)+n
    calls=accepted=0
    while x.size(1)<end:
        h,_=m.features(x)
        calls+=1
        z=h[:,-1:]
        heads=[None,*m.heads][:end-x.size(1)]
        draft=torch.cat([((z if head is None else head(z))@m.emb.weight.T).argmax(-1) for head in heads],1)
        if draft.size(1)==1:
            x=torch.cat((x,draft),1)
            accepted+=1
            continue
        h,_=m.features(torch.cat((x,draft[:,:-1]),1))
        calls+=1
        truth=(h[:,x.size(1)-1:]@m.emb.weight.T).argmax(-1)
        mismatch=(truth!=draft).nonzero()
        k=int(mismatch[0,1]) if mismatch.numel() else draft.size(1)
        accepted+=k
        x=torch.cat((x,draft[:,:k],truth[:,k:k+1]),1)
    return x,calls,accepted

def smoke():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        m=MultiTokenLM().eval()
        for n in (1,7,16):
            x=torch.randint(256,(1,9))
            y,c,a=speculative(m,x,n)
            torch.testing.assert_close(y,greedy(m,x,n))
            print({"seed": seed,"tokens": n,"calls": c,"accepted": a},flush=True)
if __name__=="__main__":
    smoke()
