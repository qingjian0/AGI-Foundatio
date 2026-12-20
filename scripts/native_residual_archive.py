import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (128,512):
                k=normalize(torch.randn(n,d),dim=-1)
                v=normalize(torch.randn(n,d),dim=-1)
                for cap in (0,16,64):
                    for policy in ('recent','residual'):
                        s=torch.zeros(d,d)
                        ids=[]
                        scores=[]
                        for i,(x,y) in enumerate(zip(k,v)):
                            e=y-x@s
                            s+=x[:,None]*e[None,:]
                            if cap:
                                ids.append(i)
                                scores.append(float(e.square().sum()) if policy=='residual' else i)
                                if len(ids)>cap:
                                    j=min(range(len(ids)),key=scores.__getitem__)
                                    ids.pop(j); scores.pop(j)
                        pred=k@s
                        if ids:
                            sim=k@k[ids].T
                            conf,j=sim.max(-1)
                            pred=torch.where((conf>.9999)[:,None],v[torch.tensor(ids)[j]],pred)
                        acc=(normalize(pred,dim=-1)@v.T).argmax(-1).eq(torch.arange(n)).float().mean()
                        print({'seed': seed,'d': d,'n': n,'cap': cap,'policy': policy,'accuracy': float(acc),'state': d*d+2*cap*d},flush=True)
if __name__=='__main__': main()
