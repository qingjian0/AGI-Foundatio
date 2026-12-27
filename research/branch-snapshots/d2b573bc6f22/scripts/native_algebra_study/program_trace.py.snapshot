"""Restricted Python arithmetic trace: direct answers, counterfactual pairs, structural transfer."""
import ast, hashlib, random, json, collections
from pathlib import Path
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def evaluate(src):
    # Never execute arbitrary Python: explicitly interpret a tiny, bounded AST subset.
    tree=ast.parse(src); env={}; output=[]
    if len(list(ast.walk(tree)))>160:raise ValueError('too large')
    def expr(n):
        if isinstance(n,ast.Constant) and type(n.value) is int and 0<=n.value<=20:return n.value
        if isinstance(n,ast.Name) and n.id in env:return env[n.id]
        if isinstance(n,ast.BinOp):
            a,b=expr(n.left),expr(n.right)
            if isinstance(n.op,ast.Add):v=a+b
            elif isinstance(n.op,ast.Mult):v=a*b
            elif isinstance(n.op,ast.Mod) and b>0:v=a%b
            else:raise ValueError('op')
            if abs(v)>10000:raise ValueError('magnitude')
            return v
        if isinstance(n,ast.Compare) and len(n.ops)==1 and isinstance(n.ops[0],ast.Lt):return expr(n.left)<expr(n.comparators[0])
        raise ValueError('expression')
    fuel=100
    def block(nodes):
        nonlocal fuel
        for n in nodes:
            fuel-=1
            if fuel<0:raise ValueError('fuel')
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):env[n.targets[0].id]=expr(n.value)
            elif isinstance(n,ast.If):block(n.body if expr(n.test) else n.orelse)
            elif isinstance(n,ast.For) and isinstance(n.target,ast.Name) and not n.orelse and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and len(n.iter.args)==1 and not n.iter.keywords:
                z=expr(n.iter.args[0])
                if not 0<=z<=12:raise ValueError('range')
                for k in range(z):env[n.target.id]=k;block(n.body)
            elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='print' and len(n.value.args)==1 and not n.value.keywords:
                output.append(expr(n.value.args[0]))
            else:raise ValueError('statement')
    block(tree.body)
    if len(output)!=1 or not 0<=output[0]<=6:raise ValueError('output')
    return output[0]
def make(f,p,x,var='x',index='i',fmt='canonical'):
    a,b,c,d,k,n=p
    lines=[f'{var} = {x}'];y=x
    def aff(a,b):return f'{var} = ({a}*{var} + {b}) % 7'
    def loop(indent=''):
        return [indent+f'for {index} in range({n}):',indent+f'    {var} = ({a}*{var} + {b} + {k}*{index}) % 7']
    def branch(indent=''):
        return [indent+f'if {var} < {c}:',indent+'    '+aff(1,b),indent+'else:',indent+'    '+aff(a,d)]
    def branch_val(z):return (z+b)%7 if z<c else (a*z+d)%7
    if f=='linear':
        lines += [aff(a,b),aff(c,d)];y=((a*y+b)*c+d)%7
    elif f=='loop':
        lines+=loop()
        for t in range(n):y=(a*y+b+k*t)%7
    elif f=='branch':
        lines+=branch();y=branch_val(y)
    elif f=='loop_branch':
        lines += [f'for {index} in range({n}):']+branch('    ')
        for t in range(n):y=branch_val(y)
    elif f=='loop_then_branch':
        lines+=loop()+branch()
        for t in range(n):y=(a*y+b+k*t)%7
        y=branch_val(y)
    else:raise ValueError('family')
    lines += [f'print({var})']
    code='\n'.join(lines)+'\n'
    assert evaluate(code)==y
    if fmt=='canonical':prompt='# What does this print?\n'+code+'# output: '
    else:prompt='# Find the printed integer.\n'+code+'# result: '
    return prompt,y,sha(code)
def key(f,p):
    a,b,c,d,k,n=p
    return (f,)+({'linear':(a,b,c,d),'loop':(a,b,k,n),'branch':(a,b,c,d),'loop_branch':(a,b,c,d,n),'loop_then_branch':(a,b,c,d,k,n)}[f])
def generate():
    rng=random.Random(620241224)
    # Each ordered pair of unequal labels appears equally often in each family/split.
    seen=set();rows={};meta={}
    targets=[(i,j) for i in range(7) for j in range(7) if i!=j]
    def split(name,families,repeat,nrange,fmt='canonical',rename=False):
        pairs=[]
        for f in families:
            counts={t:0 for t in targets};attempt=0
            while min(counts.values())<repeat:
                attempt+=1
                if attempt>500000:raise RuntimeError((f,name,counts,len(seen)))
                p=(rng.randrange(1,7),rng.randrange(7),rng.randrange(1,7),rng.randrange(7),rng.randrange(7),rng.choice(nrange))
                z=key(f,p)
                if z in seen:continue
                x,x2=rng.sample(range(7),2)
                v=rng.choice('xyz') if not rename else rng.choice('uvw')
                i='i' if not rename else 'j'
                q,y,h=make(f,p,x,v,i,fmt);q2,y2,h2=make(f,p,x2,v,i,fmt)
                if y==y2 or counts[y,y2]>=repeat:continue
                assert sum(a!=b for a,b in zip(q,q2))==1 and len(q)==len(q2)
                seen.add(z);counts[y,y2]+=1
                pairs.append(dict(family=f,parameters=list(p),structure_key=list(z),inputs=[x,x2],prompts=[q,q2],answers=[y,y2],code_sha256=[h,h2]))
        rng.shuffle(pairs);rows[name]=pairs
        meta[name]=dict(pairs=len(pairs),examples=2*len(pairs),input_bytes=sum(len(x.encode()) for t in pairs for x in t['prompts']),labels=dict(collections.Counter(y for t in pairs for y in t['answers'])),families=dict(collections.Counter(t['family']for t in pairs)))
    train=('linear','loop','branch')
    # Reserve evaluation configurations before training, never tune from them.
    split('dev',train,2,(1,2,3,4))
    split('renamed',train,2,(1,2,3,4),'alternate',True)
    split('length',('loop',),4,(5,6,7,8))
    split('structure',('loop_branch','loop_then_branch'),4,(1,2,3,4))
    split('train',train,10,(1,2,3,4))
    assert len({tuple(r['structure_key'])for v in rows.values()for r in v})==sum(map(len,rows.values()))
    assert len({q for v in rows.values()for r in v for q in r['prompts']})==2*sum(map(len,rows.values()))
    for n,v in rows.items():
        Path(n+'.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in v))
        meta[n]['sha256']=hashlib.sha256(Path(n+'.jsonl').read_bytes()).hexdigest()
    Path('trace-manifest.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':generate()
