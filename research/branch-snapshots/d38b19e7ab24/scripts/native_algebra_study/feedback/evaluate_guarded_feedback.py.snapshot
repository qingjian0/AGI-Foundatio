"""Apply identical publicly visible C evidence to all B/C/D outputs after generation.
No extra model calls, no hidden checker in acceptance decision.
"""
import json,statistics,glob
from pathlib import Path
import native_feedback as f
from guarded_revision import accept_if_public_improves
mean=statistics.mean
data=f.gen();tasks={sp:{t['id']:t for t in rows}for sp,rows in data.items()}
out={}
for path in sorted(Path('.').glob('feedback-[0-9]*-*.json')):
 r=json.loads(path.read_text());res={}
 for sp in ('within','shift','train'):
  rows=r['raw'][sp]
  stats={}
  for arm in 'BCD':
   results=[]
   for a,b,c in zip(rows['A'],rows[arm],rows['C']):
    assert a['id']==b['id']==c['id'];t=tasks[sp][a['id']]
    fb=f.feedback(t,a['guess'],'C');pub=[t['initial'],fb[0]]
    def passes(guess,case):
     arr,th,y=case
     return guess in f.OPS and f.exec_candidate(t['kind'],guess,arr,th)==y
    chosen,accepted=accept_if_public_improves(a['guess'],b['guess'],pub,passes)
    # Hidden grade only after acceptance has concluded.
    final=f.grade(t,chosen);assert not a['correct'] or final
    results.append(dict(id=a['id'],accepted=accepted,final=chosen,correct=final,corrected=final and not a['correct'],spoiled=a['correct']and not final))
   stats[arm]=dict(n=len(results),accuracy=mean(z['correct']for z in results),accepted=sum(z['accepted']for z in results),corrected=sum(z['corrected']for z in results),spoiled=sum(z['spoiled']for z in results),rows=results)
  res[sp]=stats
 out[f"{r['arch']}-{r['seed']}"]=res
Path('guarded-feedback.json').write_text(json.dumps(out))
summary={}
for a in ('anc','attention'):
 rr=[out[f'{a}-{s}']for s in (17,29,43)]
 summary[a]={sp:{arm:{k:mean(r[sp][arm][k]for r in rr)if k=='accuracy'else sum(r[sp][arm][k]for r in rr)for k in ('accuracy','accepted','corrected','spoiled')}for arm in 'BCD'}for sp in ('within','shift','train')}
Path('guarded-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
