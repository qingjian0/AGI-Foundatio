import torch
from torch.nn.functional import cross_entropy, normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32):
            for n in (d,2*d,4*d):
                k=torch.nn.Parameter(torch.randn(n,d))
                v=torch.nn.Parameter(torch.randn(n,d))
                initial=(normalize(k.detach(),dim=-1),normalize(v.detach(),dim=-1))
                opt=torch.optim.AdamW([k,v],lr=.01)
                g=torch.Generator().manual_seed(seed+100)
                for _ in range(400):
                    a,b=normalize(k,dim=-1),normalize(v,dim=-1)
                    ids=torch.stack([torch.randperm(n,generator=g) for _ in range(8)])
                    pred=(a@a.T)@b[ids]
                    logits=normalize(pred,dim=-1)@b.T
                    loss=cross_entropy(logits.flatten(0,1)*20,ids.flatten())
                    opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad():
                    for mode,(a,b) in [('random',initial),('learned',(normalize(k,dim=-1),normalize(v,dim=-1)))]:
                        g=torch.Generator().manual_seed(999)
                        ids=torch.stack([torch.randperm(n,generator=g) for _ in range(128)])
                        pred=(a@a.T)@b[ids]
                        scores=normalize(pred,dim=-1)@b.T
                        print({'seed': seed,'d': d,'n': n,'mode': mode,'accuracy': float((scores.argmax(-1)==ids).float().mean()),'mse': float((pred-b[ids]).square().mean())},flush=True)
if __name__=='__main__':main()
