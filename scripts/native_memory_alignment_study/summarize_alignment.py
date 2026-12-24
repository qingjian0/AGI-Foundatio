import json,statistics,hashlib
from pathlib import Path
mean=statistics.mean
arms=('matrix','recurrent','zero')
runs={a:[json.loads(Path(f'align-{s}-{a}.json').read_text())for s in (17,29,43)]for a in arms}
for j,s in enumerate((17,29,43)):
 assert len({runs[a][j]['train_hash']for a in arms})==1
 for a in arms:
  p=Path(f'align-{s}-{a}.pt');assert hashlib.sha256(p.read_bytes()).hexdigest()==runs[a][j]['checkpoint_sha']
out={}
for a,rr in runs.items():
 out[a]={'qa':{k:{f:mean(r['heldout']['qa'][k][f]for r in rr)for f in ('accuracy','both','swap','reset','both_margin')}for k in ('0','64','128','192')},
 'train':{k:mean(r['train']['qa'][k]['accuracy']for r in rr)for k in ('0','64','128','192')},
 'bpb':{k:mean(r['heldout']['bpb'][k]for r in rr)for k in rr[0]['heldout']['bpb']},
 'primary':[mean(r['heldout']['qa'][k]['accuracy']for k in ('64','128'))for r in rr],
 'last100_qa_loss':[mean(v[0]for v in r['losses'][-100:])for r in rr]}
m=out['matrix'];b=out['recurrent'];pri=lambda a,f:mean(out[a]['qa'][k][f]for k in ('64','128'))
gate=dict(accuracy=pri('matrix','accuracy')>=.65,gain=pri('matrix','accuracy')-pri('recurrent','accuracy')>=.1,each=all(x>y for x,y in zip(m['primary'],b['primary'])),both=pri('matrix','both')>=.3,swap=pri('matrix','accuracy')-pri('matrix','swap')>=.2,reset=pri('matrix','reset')<=.55,bpb=mean(m['bpb'].values())-mean(b['bpb'].values())<=.05)
rr=[r for v in runs.values()for r in v]
s=dict(runs=len(rr),updates=sum(x['steps']for x in rr),input_bytes=sum(x['inputs']for x in rr),labels=sum(x['labels']for x in rr),train_pairs=rr[0]['train_pairs'],heldout_pairs=rr[0]['heldout_pairs'],parameters=rr[0]['parameters'],summary=out,gate=gate,passes=all(gate.values()))
Path('align-summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
