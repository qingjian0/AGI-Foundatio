import torch


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32,64):
            keys=torch.nn.functional.normalize(torch.randn(128,d,dtype=torch.float64),dim=-1)
            c=.1*torch.eye(d,dtype=keys.dtype)
            for k in keys:
                u=torch.linalg.solve(c,k)
                u=u/(k@u)
                torch.testing.assert_close(k@u,k.new_tensor(1.))
                assert u@c@u<=k@c@k+1e-10
                for _ in range(4):
                    z=torch.randn_like(k)
                    z=z-k*(k@z)
                    w=u+z
                    assert w@c@w>=u@c@u-1e-10
                c=c+k[:,None]*k[None,:]
            print({"seed": seed,"d": d,"status": "PASS"},flush=True)
if __name__=="__main__":main()
