import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        g=torch.Generator().manual_seed(seed)
        for n in (1024,16384,65536):
            k=normalize(torch.randn(n,64,generator=g),dim=-1)
            target=torch.randint(n,(128,),generator=g)
            q=normalize(k[target]+.1*torch.randn(128,64,generator=g),dim=-1)
            exact=q@k.T
            ref=exact.argmax(-1)
            for bits in (4,8):
                levels=2**(bits-1)-1
                scale=k.abs().amax(-1,keepdim=True)/levels
                code=(k/scale).round().clamp(-levels,levels).to(torch.int8)
                approx=q@(code.float()*scale).T
                for top in (1,4,16,64):
                    ids=approx.topk(top,dim=-1).indices
                    rerank=exact.gather(1,ids).argmax(-1,keepdim=True)
                    pred=ids.gather(1,rerank).squeeze(1)
                    print({"seed": seed,"n": n,"bits": bits,"top": top,"recall": float((pred==ref).float().mean()),"target_accuracy": float((pred==target).float().mean()),"exact_accuracy": float((ref==target).float().mean()),"ideal_code_bytes": n*64*bits//8+n*4,"actual_code_bytes": code.numel()+scale.numel()*4},flush=True)
if __name__=="__main__":main()
