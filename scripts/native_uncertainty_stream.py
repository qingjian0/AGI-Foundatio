import torch
from native_rope import rope
from native_uncertainty_lm import LM


def memory(m,x,state=None):
    b,t,d=x.shape
    q,k,v=m.proj(x).chunk(3,-1)
    q,k=torch.nn.functional.normalize(q,dim=-1),torch.nn.functional.normalize(k,dim=-1)
    s,p,h=state if state is not None else (x.new_zeros(b,d,d,dtype=torch.float32),x.new_ones(b,d,dtype=torch.float32),x.new_zeros(b,1,dtype=torch.float32))
    out=[]
    for i in range(t):
        a=k[:,i].float()
        e=v[:,i].float()-torch.einsum('bd,bdv->bv',a,s)
        err=e.square().mean(-1,keepdim=True)
        z=m.ctrl(torch.cat((x[:,i],(err+1e-6).log(),(h+1e-6).log()),-1)).float().clamp(-12,2).exp()
        p=p+(z[:,:1] if m.adaptive else 1e-5)
        u=p*a;den=(u*a).sum(-1,keepdim=True)+(z[:,1:] if m.adaptive else .25)
        s=s+(u/den)[:,:,None]*e[:,None,:]
        p=(p-u.square()/den).clamp_min(1e-8)
        h=.9*h+.1*err
        out.append(torch.einsum('bd,bdv->bv',q[:,i].float(),s))
    return torch.stack(out,1).to(x.dtype),(s,p,h)
def stream(model,tokens,state=None):
    offset,old=state if state is not None else (0,[None]*len(model.blocks))
    x=model.emb(tokens);new=[]
    for block,prev in zip(model.blocks,old):
        z=block.norm(x)
        m,ms=memory(block.mem,z,None if prev is None else prev[0])
        q,k,v=block.qkv(z).chunk(3,-1)
        q,k=rope(q,offset),rope(k,offset)
        if prev is not None:
            k=torch.cat((prev[1],k),1);v=torch.cat((prev[2],v),1)
        past=k.size(1)-q.size(1)
        i=torch.arange(q.size(1),device=x.device)+past
        j=torch.arange(k.size(1),device=x.device)
        mask=(j[None,:]<=i[:,None])&(j[None,:]>i[:,None]-block.window)
        a=torch.nn.functional.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask).squeeze(1)
        x=x+block.out(torch.cat((m,a),-1));x=x+block.ff(x)
        keep=block.window-1
        new.append((ms,k[:, -keep:] if keep else k[:,:0],v[:,-keep:] if keep else v[:,:0]))
    return model.norm(x)@model.emb.weight.T,(offset+tokens.size(1),new)
def main():
    torch.set_num_threads(1)
    for adaptive in (False,True):
        torch.manual_seed(17)
        model=LM(adaptive).eval()
        x=torch.randint(256,(2,65))
        with torch.no_grad():
            ref=model(x)[0]
            for chunk in (1,7,16,32,65):
                state=None;parts=[]
                for z in x.split(chunk,dim=1):
                    y,state=stream(model,z,state);parts.append(y)
                torch.testing.assert_close(torch.cat(parts,1),ref,atol=3e-5,rtol=3e-5)
                assert all(k.size(1)<=15 for _,k,v in state[1])
                print({'adaptive': adaptive,'chunk': chunk,'offset': state[0]},flush=True)
if __name__=='__main__':main()
