import json,glob,hashlib,statistics
from pathlib import Path
mean=statistics.mean
def collect(prefix,arms):
    runs={(r['arch'],r['seed'],r['mask'],r['arm']):r for p in Path('.').glob(prefix+'-*.json') for r in [json.loads(p.read_text())]}
    assert len(runs)==36
    for key,r in runs.items():
        path=Path(prefix+'-'+'-'.join(map(str,(r['seed'],r['arch'],r['mask'],r['arm'])))+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['checkpoint_sha']
    out={}
    for arch in ('anc','attention'):
        x={}
        for arm in arms:
            rr=[runs[arch,s,m,arm]for s in (17,29,43)for m in (105,308)]
            def unseen(r):return sum(r['metrics'][o+'unseen']['correct']for o in '+*')/28
            def seen(r):return sum(r['metrics'][o+'observed']['correct']for o in '+*<')/119
            x[arm]=dict(unseen=mean(map(unseen,rr)),seen=mean(map(seen,rr)),
                        add_unseen=mean(r['metrics']['+unseen']['correct']/16 for r in rr),mul_unseen=mean(r['metrics']['*unseen']['correct']/12 for r in rr),
                        per_seed_mask_unseen=[unseen(r)for r in rr],per_seed_mask_seen=[seen(r)for r in rr],
                        trace={n:mean(r['program'][n]['all']['trace']for r in rr)for n in ('train','dev','length','structure','format')},
                        final={n:mean(r['program'][n]['all']['final']for r in rr)for n in ('dev','length','structure','format')},
                        avg_violations=mean(sum(r['violations'].values())for r in rr),total_seconds=sum(r['seconds']for r in rr))
        b=x[arms[0]];c=x[arms[-1] if prefix=='alg' else 'anchored']
        checks=dict(unseen=c['unseen']>=.8,gain=c['unseen']-b['unseen']>=.2,all_nonnegative=all(a>=b for a,b in zip(c['per_seed_mask_unseen'],b['per_seed_mask_unseen'])),seen=c['seen']>=.99,structure_trace=c['trace']['structure']-b['trace']['structure']>=.15)
        out[arch]=dict(arms=x,checks=checks,promoted=all(checks.values()))
    if prefix=='alg':
        for arch in ('anc','attention'):
            for seed in (17,29,43):
                for m in (105,308):
                    group=[runs[arch,seed,m,t]for t in arms]
                    assert len({g['train_label_sha']for g in group})==len({g['input_sha']for g in group})==1
    else:
        for arch in ('anc','attention'):
            for seed in (17,29,43):
                for m in (105,308):
                    group=[runs[arch,seed,m,t]for t in arms]
                    assert len({g['base_sha']for g in group})==1
                    assert group[0]['label_digest']==group[1]['label_digest']
    return dict(runs=36,updates=sum(r['steps']for r in runs.values()),input_bytes=sum(r['input_bytes']for r in runs.values()),supervised_labels=sum(r['supervised_labels']for r in runs.values()),extra_derived_labels=sum(r.get('derived_label_uses',0)for r in runs.values()),arch=out)

out={'initial':collect('alg',('ce','comm','algebra')),'continuation':collect('cont',('ce_continue','anchored','derived'))}
Path('algebra-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(out,indent=2))
