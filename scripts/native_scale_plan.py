"""Count candidate parameters on meta device; no training or allocation claim."""
import torch
from native_rope_lm import RotaryLM


def main():
    for target in (100_000_000,1_000_000_000):
        candidates=[]
        for layers in (8,12,16,24,32):
            for d in range(128,2049,64):
                with torch.device("meta"):
                    model=RotaryLM(d=d,layers=layers)
                params=sum(p.numel() for p in model.parameters())
                state=layers*5*d*d*4
                candidates.append((abs(params-target),params,layers,d,state))
        for _,params,layers,d,state in sorted(candidates)[:5]:
            print({"target": target,"params": params,"layers": layers,"width": d,"recurrent_state_bytes_per_sequence": state,"fp32_weight_bytes": params*4},flush=True)
if __name__=="__main__":
    main()
