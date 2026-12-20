import torch
from native_mtp import MultiTokenLM
from torch import nn
from torch.nn.functional import cross_entropy


class ConditionalMTP(MultiTokenLM):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.emb.embedding_dim
        self.transition=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,2*d),nn.SiLU(),nn.Linear(2*d,d))
    def advance(self,h,token):
        return h+self.transition(torch.cat((h,self.emb(token)),-1))
    def objective(self,tokens,weight=.3):
        h,a=self.features(tokens[:,:-1])
        losses=[]
        for i in range(1,min(len(self.heads)+2,tokens.size(1))):
            n=tokens.size(1)-i
            if i>1: h=self.advance(h[:,:n],tokens[:,i-1:-1])
            y=h[:,:n]@self.emb.weight.T
            losses.append(cross_entropy(y.flatten(0,1),tokens[:,i:].flatten()))
        return losses[0]+weight*sum(losses[1:])/max(1,len(losses)-1)+.01*a
    @torch.no_grad()
    def draft(self,tokens,depth=4):
        h=self.features(tokens)[0][:,-1:]
        out=[]
        for _ in range(depth):
            token=(h@self.emb.weight.T).argmax(-1)
            out.append(token)
            h=self.advance(h,token)
        return torch.cat(out,1)
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=ConditionalMTP()
    x=torch.randint(256,(2,17))
    m.objective(x).backward()
    for p in m.transition.parameters(): assert p.grad is not None and p.grad.isfinite().all()
    m.eval()
    torch.testing.assert_close(m.draft(x,4)[:,:1],(m.features(x)[0][:,-1:]@m.emb.weight.T).argmax(-1))
    print("PASS conditional MTP")
if __name__=="__main__": smoke()
