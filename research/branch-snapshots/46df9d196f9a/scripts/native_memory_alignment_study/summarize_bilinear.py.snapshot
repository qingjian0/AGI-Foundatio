"""Aggregate equal-feature frozen-head study, preserve negative results."""
import json
import statistics as st
from pathlib import Path

from full_bilinear import LAGS, PRIMARY, partition
from aligned_readout import batch
from realtext_credit import sha

rows=[json.loads(p.read_text()) for p in sorted(Path(".").glob("bilinear-*-*.json"))]
assert len(rows)==9
assert all(len({r["sampler_sha"] for r in rows if r["seed"]==s})==1 for s in (17,29,43))
assert all(sha(Path(f'bilinear-{r["seed"]}-{r["arm"]}.pt').read_bytes())==r["head_sha"] for r in rows)
groups=partition()
scope={}
for name,rs,lags in zip(("train","dev","hold"),groups,(PRIMARY,PRIMARY,LAGS),strict=True):
    count=0
    for lag in lags:
        for i in range(0,len(rs),48):
            p,w,_=batch(rs[i:i+48],lag,[False]*len(rs[i:i+48]))
            count+=p.numel()+w.numel()
    scope[name]={"pairs":len(rs),"lags":lags,"frozen_model_input_bytes_per_seed":count,
                 "ledger":[{"doc":r[0],"a":[r[2][0],sha(r[2][1]),sha(r[2][2])],
                            "b":[r[3][0],sha(r[3][1]),sha(r[3][2])],
                            "filler":[r[4],sha(r[5])]} for r in rs]}
metrics=("accuracy","both","swap","reset","independent_recall","independent_false_accept","no_answer_false_accept")
means={}
for arm in ("matrix","recurrent","zero"):
    means[arm]={str(lag):{k:st.mean(r["hold"][str(lag)][k] for r in rows if r["arm"]==arm) for k in metrics} for lag in LAGS}
def primary(r,k):return st.mean(r["hold"][str(l)][k] for l in PRIMARY)
def avg(arm,k):return st.mean(primary(r,k) for r in rows if r["arm"]==arm)
matrix=[r for r in rows if r["arm"]=="matrix"]
recurrent=[r for r in rows if r["arm"]=="recurrent"]
gate=dict(accuracy=avg("matrix","accuracy")>=.65,
          gain=avg("matrix","accuracy")-avg("recurrent","accuracy")>=.1,
          each_seed=all(primary(a,"accuracy")>primary(b,"accuracy") for a,b in zip(matrix,recurrent,strict=True)),
          both=avg("matrix","both")>=.30,
          swap=avg("matrix","accuracy")-avg("matrix","swap")>=.20,
          reset=avg("matrix","reset")<=.55,
          independent_false_accept=avg("matrix","independent_false_accept")<=.05,
          no_answer_false_accept=avg("matrix","no_answer_false_accept")<=.05,
          independent_recall=avg("matrix","independent_recall")>=.65)
report=dict(scope="Frozen native model; explicit lexical discriminative head, not native autoregressive recall. No model/LM weights updated.",
            runs=len(rows),head_updates=sum(r["steps"] for r in rows),head_context_exposures=sum(r["pair_context_exposures"] for r in rows),
            binary_labels=sum(r["binary_labels"] for r in rows),frozen_model_input_bytes=3*sum(v["frozen_model_input_bytes_per_seed"] for v in scope.values()),
            scope_ledger=scope,means=means,primary={a:{k:avg(a,k) for k in metrics} for a in means},
            gate=gate,passes=all(gate.values()))
Path("bilinear-summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in report.items() if k not in ("scope_ledger","means")},indent=2))
