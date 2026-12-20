import torch
from torch.nn.functional import normalize


class Memory:
    def __init__(self,d,cap,policy):
        self.p=torch.eye(d,dtype=torch.float64)*10
        self.s=torch.zeros_like(self.p)
        self.cap=cap;self.policy=policy;self.cache=[];self.t=0
    def write(self,k,v):
        self.t+=1
        u=self.p@k
        for i,(x,y,t,score) in enumerate(self.cache):
            if torch.dot(x,k)>1-1e-10:
                self.s+=u[:,None]*(v-y)[None,:]
                self.cache[i]=(k.clone(),v.clone(),self.t,score)
                return
        q=k@u
        e=v-k@self.s
        self.s+=(u/(1+q))[:,None]*e[None,:]
        self.p-=u[:,None]*u[None,:]/(1+q)
        if self.cap:
            score=float(q/(1+q)*e.square().sum())
            self.cache.append((k.clone(),v.clone(),self.t,score))
            if len(self.cache)>self.cap:
                i=min(range(len(self.cache)),key=lambda i:self.cache[i][2 if self.policy=='recent' else 3])
                self.cache.pop(i)
        assert len(self.cache)<=self.cap
    def read(self,k):
        for x,y,_,_ in self.cache:
            if x@k>1-1e-10:return y
        return k@self.s
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            n=128
            k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
            v=normalize(torch.randn_like(k),dim=-1)
            ids=torch.cat((torch.arange(n),torch.randint(n,(512,))))
            vals=torch.cat((v,normalize(torch.randn(512,d,dtype=k.dtype),dim=-1)))
            for cap in (0,16,64):
                for policy in ('recent','utility'):
                    m=Memory(d,cap,policy)
                    target=v.clone()
                    for i,y in zip(ids,vals):
                        m.write(k[i],y);target[i]=y
                    pred=torch.stack([m.read(x) for x in k])
                    acc=(normalize(pred,dim=-1)@target.T).argmax(-1).eq(torch.arange(n)).double().mean()
                    print({'seed': seed,'d': d,'cap': cap,'policy': policy,'accuracy': float(acc),'state': 2*d*d+cap*(2*d+2)},flush=True)
if __name__=='__main__':main()
