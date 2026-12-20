import time

import torch
from native_mtp import MultiTokenLM
from native_mtp_decode import greedy, speculative
from torch.nn.functional import cross_entropy


def batch(g,b=4,t=17):
    a=torch.randint(1,64,(b,1),generator=g)
    c=torch.randint(1,8,(b,1),generator=g)
    return (a+c*torch.arange(t))%63+1
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for weight in (0.,.3,1.):
            torch.manual_seed(seed)
            m=MultiTokenLM()
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+1000)
            start=time.perf_counter()
            for step in range(200):
                x=batch(g)
                opt.zero_grad()
                loss=m.objective(x,weight)
                loss.backward()
                opt.step()
            elapsed=time.perf_counter()-start
            m.eval()
            with torch.no_grad():
                x=batch(torch.Generator().manual_seed(9999),64,33)
                h,_=m.features(x[:,:-1])
                y=h@m.emb.weight.T
                ce=cross_entropy(y.flatten(0,1),x[:,1:].flatten())
                acc=(y.argmax(-1)[:,4:]==x[:,5:]).float().mean()
                calls=accepted=0
                for p in x[:4,:8]:
                    z,c,a=speculative(m,p[None],12)
                    torch.testing.assert_close(z,greedy(m,p[None],12))
                    calls+=c
                    accepted+=a
                print({"seed": seed,"weight": weight,"nll": float(ce),"accuracy": float(acc),"calls": calls,"accepted": accepted,"seconds": elapsed},flush=True)
if __name__=="__main__": main()
