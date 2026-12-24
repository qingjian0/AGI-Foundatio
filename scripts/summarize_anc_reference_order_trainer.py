"""Verify exact serial/reference-order study artifacts and timing gates."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('serial',type=Path)
parser.add_argument('reference_order',type=Path)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
r={k:json.loads(getattr(args,k).read_text()) for k in ('serial','reference_order')}
a,b=r.values()
assert a['init']==b['init']
assert a['model_parameters']==b['model_parameters']==99807776
assert a['processed_bytes']==b['processed_bytes']==6144
assert a['held']==b['held']
assert a['before']==b['before']
for x,y in zip(a['rows'],b['rows'],strict=True):
    for k in ('step','source','offset','window_sha','lr','nats','grad_norm','grad_hash'):
        assert x[k]==y[k],(k,x['step'])
assert a['final']==b['final']
assert a['after']==b['after']
out=dict(exact_all_steps=True,gradient_tensors_per_step=len(a['rows'][0]['grad_hash']),
         model_tensors=len(a['final']['weights']),optimizer_tensors=sum(len(v) for v in a['final']['optimizer'].values()),
         updates_per_arm=a['updates'],total_updates=a['updates']+b['updates'],
         processed_target_bytes=a['processed_bytes']+b['processed_bytes'],
         rates={k:v['rate'] for k,v in r.items()},peak_gib={k:v['peak_kib']/1048576 for k,v in r.items()},
         step_peak_gib={k:max(row['peak_kib'] for row in v['rows'])/1048576 for k,v in r.items()},
         speedup_pct=100*(b['rate']/a['rate']-1),peak_change_pct=100*(b['peak_kib']/a['peak_kib']-1),
         before=a['before'],after=a['after'],scope='six sustained 1024-byte FP32 study optimizer steps per arm; exact tensor hashes; no formal training')
out['speed_gate_10pct']=out['speedup_pct']>=10
out['rss_gate_10pct']=out['peak_change_pct']<=10
args.out.write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
