"""Matrix affine scan: linear number of compositions, logarithmic depth."""
import torch


def matrix_prefix(a,b):
    if b.ndim < 3 or b.shape[1] == 0 or a.shape != (*b.shape,b.shape[-1]):
        raise ValueError("expected matching nonempty batched time-axis matrices and vectors")
    n=b.shape[1]
    if n==1:
        return b
    m=n//2
    ae,ao=a[:,:2*m:2],a[:,1:2*m:2]
    be,bo=b[:,:2*m:2],b[:,1:2*m:2]
    odd=matrix_prefix(ao@ae,bo+(ao@be.unsqueeze(-1)).squeeze(-1))
    prior=torch.cat((torch.zeros_like(odd[:,:1]),odd),1)
    even=b[:,::2]+(a[:,::2]@prior[:,: (n+1)//2].unsqueeze(-1)).squeeze(-1)
    out=torch.stack((even[:,:m],odd),2).flatten(1,2)
    return torch.cat((out,even[:,m:]),1) if n%2 else out
