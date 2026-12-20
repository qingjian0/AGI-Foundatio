import argparse
import json
import time

import torch
from native_chunk_full_output import parallel


def fused(q,k,v,b,s):
    from fla.ops.delta_rule import chunk_delta_rule
    y,h=chunk_delta_rule(q=q[:, :, None].contiguous(),k=k[:, :, None].contiguous(),v=v[:, :, None].contiguous(),beta=b[:, :, None].contiguous(),scale=1.,initial_state=s[:,None].float().contiguous(),output_final_state=True,use_qk_l2norm_in_kernel=False)
    return y.squeeze(2),h.squeeze(1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requires a CUDA device")
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,256,1025):
            d=64
            q,k,v=[torch.randn(2,t,d,device=args.device) for _ in range(3)]
            q,k=[torch.nn.functional.normalize(x,dim=-1) for x in (q,k)]
            b=torch.rand(2,t,device=args.device)
            s=torch.randn(2,d,d,device=args.device)*.1
            dtype=torch.bfloat16 if args.device=="cuda" else torch.float32
            inputs=[x.to(dtype).detach().requires_grad_() for x in (q,k,v,b)]+[s.requires_grad_()]
            def ref(*xs):
                return parallel(*(x.float() for x in xs),32)
            def run(fn):
                y,h=fn(*inputs)  # noqa: B023
                grads=torch.autograd.grad(y.float().square().mean()+h.float().square().mean(),inputs)  # noqa: B023
                return (y,h,*grads)
            baseline=run(ref)
            candidate=run(fused if args.device=="cuda" else ref)
            errors=[]
            for a,z in zip(candidate,baseline):
                assert torch.isfinite(a).all()
                error=float((a.float()-z.float()).norm()/z.float().norm().clamp_min(1e-8))
                assert error<(.08 if args.device=="cuda" else 1e-6),error
                errors.append(error)
            times={}
            for name,fn in (("reference",ref),("candidate",fused if args.device=="cuda" else ref)):
                run(fn)
                if args.device=="cuda":torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(5):run(fn)
                if args.device=="cuda":torch.cuda.synchronize()
                times[name]=(time.perf_counter()-start)/5
            print(json.dumps({"seed": seed,"length": t,"device": args.device,"actual_fused": args.device=="cuda","relative_errors": errors,"seconds": times}),flush=True)
if __name__=="__main__":main()
