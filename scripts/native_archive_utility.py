import torch
from torch import nn
from torch.nn.functional import normalize


def episode(g,n,d,shift=False):
    k=normalize(torch.randn(n,d,generator=g),dim=-1)
    v=normalize(torch.randn(n,d,generator=g),dim=-1)
    f=torch.randn(n,2,generator=g)
    s=torch.zeros(d,d)
    e=[]
    for x,y in zip(k,v):
        r=y-x@s
        e.append(r.square().sum())
        s+=x[:,None]*r[None,:]
    features=torch.cat((f,torch.stack(e)[:,None],torch.linspace(0,1,n)[:,None]),1)
    p=(f[:,0]*(.5 if shift else 1.5)+f[:,1]*.5).softmax(0)
    error=(k@s-v).square().sum(-1)
    return features,p,error
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        g=torch.Generator().manual_seed(seed+100)
        m=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(400):
            f,p,e=episode(g,128,32)
            target=p*e
            target=target/target.sum()
            loss=-(target*m(f).flatten().log_softmax(0)).sum()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for n in (128,512):
                for shift in (False,True):
                    for cap in (16,64):
                        totals=torch.zeros(4)
                        test=torch.Generator().manual_seed(999)
                        for _ in range(16):
                            f,p,e=episode(test,n,32,shift)
                            for i,score in enumerate((f[:,3],f[:,2],m(f).flatten(),p*e)):
                                ids=score.topk(cap).indices
                                totals[i]+=(p*e).sum()-(p*e)[ids].sum()
                        print({'seed': seed,'n': n,'shift': shift,'cap': cap,'weighted_error': (totals/16).tolist()},flush=True)
if __name__=='__main__':main()
