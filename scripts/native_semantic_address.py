import torch
from torch import nn
from torch.nn.functional import cross_entropy, normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        d=32
        transform=torch.randn(16,d)
        def views(z,noise):
            return normalize(z@transform+noise*torch.randn(z.size(0),d),dim=-1)  # noqa: B023
        m=nn.Linear(d,16,bias=False)
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(500):
            z=normalize(torch.randn(64,16),dim=-1)
            a,b=views(z,.5),views(z,.5)
            scores=normalize(m(a),dim=-1)@normalize(m(b),dim=-1).T
            loss=cross_entropy(scores*20,torch.arange(64))
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for n in (32,128,256):
                for noise in (.2,.5,1.):
                    z=normalize(torch.randn(n,16),dim=-1)
                    a,b=views(z,noise),views(z,noise)
                    unknown=views(normalize(torch.randn(n,16),dim=-1),noise)
                    for mode in ('raw','learned'):
                        f=lambda x: normalize(m(x),dim=-1) if mode=='learned' else x  # noqa: B023
                        score=f(b)@f(a).T
                        neg=f(unknown)@f(a).T
                        best,idx=score.max(-1)
                        for threshold in (.5,.7,.9):
                            print({'seed': seed,'n': n,'noise': noise,'mode': mode,'threshold': threshold,'correct': float(((idx==torch.arange(n))&(best>=threshold)).float().mean()),'false_merge': float((neg.max(-1).values>=threshold).float().mean())},flush=True)
if __name__=='__main__':main()
