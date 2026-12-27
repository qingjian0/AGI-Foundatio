"""Fresh heldout program traces, all labels from independent bounded interpreter and arithmetic oracle."""
import sys,random,json,hashlib,collections,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import program_trace as old

# Reuse the prior safe AST interpreter after the only change: record every explicit assignment.
def record(src):
    tree=ast.parse(src);env={};trace=[];out=[];fuel=120
    if len(list(ast.walk(tree)))>180:raise ValueError('size')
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
    def block(nodes):
        nonlocal fuel
        for n in nodes:
            fuel-=1
            if fuel<0:raise ValueError('fuel')
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                v=expr(n.value);env[n.targets[0].id]=v;trace.append(v)
            elif isinstance(n,ast.If):block(n.body if expr(n.test) else n.orelse)
            elif isinstance(n,ast.For) and isinstance(n.target,ast.Name) and not n.orelse and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and len(n.iter.args)==1 and not n.iter.keywords:
                k=expr(n.iter.args[0])
                if not 0<=k<=12:raise ValueError('range')
                for i in range(k):env[n.target.id]=i;block(n.body)
            elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='print' and len(n.value.args)==1 and not n.value.keywords:out.append(expr(n.value.args[0]))
            else:raise ValueError('statement')
    block(tree.body)
    if len(out)!=1 or out[0]!=trace[-1] or not all(0<=x<=6 for x in trace):raise ValueError('output')
    assert old.evaluate(src)==out[0]
    return trace

def states(f,p,x):
    a,b,c,d,k,n=p;v=[x]
    def app(z):v.append(z%7)
    def loop():
        for i in range(n):app(a*v[-1]+b+k*i)
    def branch():app(v[-1]+b if v[-1]<c else a*v[-1]+d)
    if f=='linear':app(a*v[-1]+b);app(c*v[-1]+d)
    elif f=='loop':loop()
    elif f=='branch':branch()
    elif f=='loop_branch':
        for i in range(n):branch()
    elif f=='loop_then_branch':loop();branch()
    elif f=='branch_then_loop':branch();loop()
    else:raise ValueError(f)
    return v

def code(f,p,x,v,i):
    if f!='branch_then_loop':
        s,_,_=old.make(f,p,x,v,i);return s.split('\n',1)[1].rsplit('# output: ',1)[0]
    a,b,c,d,k,n=p
    return f'{v} = {x}\nif {v} < {c}:\n    {v} = (1*{v} + {b}) % 7\nelse:\n    {v} = ({a}*{v} + {d}) % 7\nfor {i} in range({n}):\n    {v} = ({a}*{v} + {b} + {k}*{i}) % 7\nprint({v})\n'
def key(f,p):
    return (f,*p) if f=='branch_then_loop' else old.key(f,p)
def row(f,p,xs,rng,shift=False):
    v=rng.choice(('x','y','z') if not shift else ('u','val','total'));i=rng.choice(('i','j') if not shift else ('step','idx'))
    if shift:
        head='\n'*rng.randrange(7,13)+'# Evaluate this program.\n'
    else:
        head='\n'*rng.randrange(5)+rng.choice(('# What does this print?\n','# Run this program.\n','# Calculate the result.\n'))
    # Same cue length across arms; output conventions are specified in trainer.
    qs=[];ts=[]
    for x in xs:
        s=code(f,p,x,v,i);t=states(f,p,x);assert record(s)==t
        qs.append(head+s+'# answer: ');ts.append(''.join(map(str,t)))
    assert len(qs[0])==len(qs[1]) and sum(a!=b for a,b in zip(*qs))==1
    assert ts[0][-1]!=ts[1][-1]
    return dict(family=f,parameters=list(p),inputs=list(xs),structure_key=list(key(f,p)),prompts=qs,traces=ts,answers=[int(t[-1])for t in ts])
def main():
    rng=random.Random(202612241150)
    oldrows={n:[json.loads(x)for x in Path('..',n+'.jsonl').read_text().splitlines()] for n in ('train','dev','renamed','length','structure')}
    seen={tuple(r['structure_key'])for z in oldrows.values()for r in z}
    groups={}
    targets=[(i,j)for i in range(7)for j in range(7)if i!=j]
    def held(name,families,rep,ns):
        result=[]
        for f in families:
            count={t:0 for t in targets};attempt=0
            while min(count.values())<rep:
                attempt+=1
                if attempt>300000:raise RuntimeError((name,f,count))
                p=(rng.randrange(1,7),rng.randrange(7),rng.randrange(1,7),rng.randrange(7),rng.randrange(7),rng.choice(ns))
                k=key(f,p)
                if k in seen:continue
                xs=rng.sample(range(7),2);ys=tuple(states(f,p,x)[-1]for x in xs)
                if ys[0]==ys[1] or count[ys]>=rep:continue
                result.append(row(f,p,xs,rng));seen.add(k);count[ys]+=1
        rng.shuffle(result);groups[name]=result
    held('dev',('linear','loop','branch'),2,(1,2,3,4))
    held('length',('loop',),3,(5,6,7,8))
    held('structure',('loop_branch','loop_then_branch','branch_then_loop'),2,(1,2,3,4))
    groups['format']=[row(r['family'],r['parameters'],r['inputs'],rng,True)for r in groups['dev']]
    groups['train']=[row(r['family'],r['parameters'],r['inputs'],rng)for r in oldrows['train']]
    meta={}
    for n,z in groups.items():
        p=Path(n+'.jsonl');p.write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in z))
        meta[n]=dict(pairs=len(z),labels=dict(collections.Counter(y for r in z for y in r['answers'])),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),prompt_bytes=sum(len(p)for r in z for p in r['prompts']),trace_digits=sum(len(t)for r in z for t in r['traces']))
    Path('stage2-manifest.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':main()
