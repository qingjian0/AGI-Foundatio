"""Checkpoint/input replay reference; not a fused ReplaySSM implementation."""
import torch
from native_stable_delta import step


class Replay:
    def __init__(self,state,capacity=8):
        assert capacity>0
        self.checkpoint=state.clone()
        self.capacity=capacity
        self.records=[]
    def state(self):
        s=self.checkpoint
        for args in self.records:
            s=step(s,*args)
        return s
    def append(self,*args):
        if len(self.records)>=self.capacity:
            raise ValueError("commit or rollback before appending")
        self.records.append(tuple(x.clone() for x in args))
        return self.state()
    def rollback(self,n):
        assert 0<=n<=len(self.records)
        del self.records[n:]
        return self.state()
    def commit(self):
        self.checkpoint=self.state()
        self.records.clear()
        return self.checkpoint

@torch.no_grad()
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    for d in (16,32,64):
        for capacity in (1,4,8,16):
            s=torch.zeros(2,d,d)
            cache=Replay(s,capacity)
            for cycle in range(5):
                states=[s]
                for i in range(capacity):
                    k,v=torch.randn(2,d),torch.randn(2,d)
                    decay,beta,w=[torch.rand(2,d) for _ in range(3)]
                    args=(k,v,decay,beta,w)
                    s=step(s,*args)
                    states.append(s)
                    torch.testing.assert_close(cache.append(*args),s)
                keep=cycle%(capacity+1)
                s=states[keep]
                torch.testing.assert_close(cache.rollback(keep),s)
                torch.testing.assert_close(cache.commit(),s)
                assert not cache.records
            print({"d": d,"capacity": capacity,"checkpoint_elements": 2*d*d,"max_input_elements": capacity*10*d},flush=True)
if __name__=="__main__":
    smoke()
