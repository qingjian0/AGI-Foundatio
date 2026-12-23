# Donor-free memory initialization competition

[Run 51381621422](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51381621422), head 5dc1b2512d48e83db97816c5c8d18fd3fa8b82b9. All 9 jobs passed. Three fresh seed groups 10107, 20111, 40123; all arms 3,000 updates and 2,512,000 input positions on identical examples and order within each group. Batch RNG ranges start at 36185, 56193 and 96217, respectively, and contain 3,000 seeds each. Independent paired-query panel base seeds recorded in raw records. Control uses the existing random initialization with half-life 32. Aligned copies key projection into query at initialization only; balanced-write uses orthogonal value rows (gain 1/sqrt(3)), zero value bias and zero initial write/erase gate weights and biases. All weights are independently trainable thereafter. No parameter-count change.

|Seed|Probe|Original macro %|Paired query %|Both correct %|
|---:|---|---:|---:|---:|
|10107|aligned|50.00|48.09|27.43|
|10107|balanced-write|19.19|14.54|0.17|
|10107|control|18.72|14.71|0.61|
|20111|aligned|45.76|43.27|21.18|
|20111|balanced-write|51.02|47.14|26.13|
|20111|control|37.84|35.16|14.50|
|40123|aligned|38.98|36.24|14.41|
|40123|balanced-write|35.83|33.25|12.50|
|40123|control|60.91|57.73|37.33|

|Probe|Mean original %|Mean paired query %|Mean both correct %|Worst seed original %|
|---|---:|---:|---:|---:|
|control|39.16|35.87|17.48|18.72|
|aligned|44.91|42.53|21.01|38.98|
|balanced-write|35.35|31.64|12.93|19.19|

Aligned improves the worst observed seed and two of three paired seed comparisons, but regresses strongly at 40123. Balanced-write loses on aggregate. No universal initialization solution or promotion. Paired query both-correct is a direct binding diagnostic; this remains synthetic. Next retain aligned as a candidate for a larger comparison and keep default for language. Pursue a structural separation of key and value encoding, using parameter-matched causal paths and independent delayed binding evaluations. Do not select a lucky seed or move to full-size training on this evidence.

## Raw observations
```json
[
  {
    "mode": "fixed",
    "seed": 20111,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 83.84257661699999,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.7109375,
      "4:8": 0.65625,
      "4:32": 0.60546875,
      "4:128": 0.68359375,
      "4:256": 0.64453125,
      "8:0": 0.42578125,
      "8:8": 0.44921875,
      "8:32": 0.4609375,
      "8:128": 0.4609375,
      "8:256": 0.421875,
      "16:0": 0.30859375,
      "16:8": 0.265625,
      "16:32": 0.28515625,
      "16:128": 0.26171875,
      "16:256": 0.22265625
    },
    "probe": "aligned",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 167,
        "both_correct": 56,
        "prediction_changed": 96
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 179,
        "both_correct": 60,
        "prediction_changed": 109
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 170,
        "both_correct": 54,
        "prediction_changed": 97
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 104,
        "both_correct": 22,
        "prediction_changed": 104
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 98,
        "both_correct": 18,
        "prediction_changed": 97
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 98,
        "both_correct": 16,
        "prediction_changed": 97
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 58,
        "both_correct": 7,
        "prediction_changed": 101
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 70,
        "both_correct": 6,
        "prediction_changed": 101
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 53,
        "both_correct": 5,
        "prediction_changed": 110
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.74881649017334,
        "grad_norm": 2.3030569553375244
      },
      {
        "step": 250,
        "loss": 3.5039315223693848,
        "grad_norm": 1.9696571826934814
      },
      {
        "step": 500,
        "loss": 3.400298595428467,
        "grad_norm": 1.9897778034210205
      },
      {
        "step": 750,
        "loss": 3.4884884357452393,
        "grad_norm": 2.032301902770996
      },
      {
        "step": 1000,
        "loss": 3.502122402191162,
        "grad_norm": 2.541937828063965
      },
      {
        "step": 1250,
        "loss": 2.1133649349212646,
        "grad_norm": 2.201122999191284
      },
      {
        "step": 1500,
        "loss": 2.4284040927886963,
        "grad_norm": 3.249908208847046
      },
      {
        "step": 1750,
        "loss": 1.349006175994873,
        "grad_norm": 4.935156345367432
      },
      {
        "step": 2000,
        "loss": 2.0994150638580322,
        "grad_norm": 3.248638391494751
      },
      {
        "step": 2250,
        "loss": 1.3143556118011475,
        "grad_norm": 3.4305078983306885
      },
      {
        "step": 2500,
        "loss": 0.764881432056427,
        "grad_norm": 2.7881832122802734
      },
      {
        "step": 2750,
        "loss": 1.4284350872039795,
        "grad_norm": 5.032451629638672
      },
      {
        "step": 3000,
        "loss": 2.3325250148773193,
        "grad_norm": 7.082622528076172
      }
    ],
    "paired_eval_seed": 291110000,
    "arm": "data",
    "init_seed": 20111,
    "data_seed": 55193,
    "order_seed": 20111,
    "eval_seed": 20111,
    "macro_accuracy": 0.45755208333333336
  },
  {
    "mode": "fixed",
    "seed": 10107,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 83.43728971499999,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.265625,
      "4:8": 0.26953125,
      "4:32": 0.296875,
      "4:128": 0.28515625,
      "4:256": 0.24609375,
      "8:0": 0.19140625,
      "8:8": 0.19921875,
      "8:32": 0.2421875,
      "8:128": 0.1875,
      "8:256": 0.1796875,
      "16:0": 0.09765625,
      "16:8": 0.1015625,
      "16:32": 0.12109375,
      "16:128": 0.0625,
      "16:256": 0.1328125
    },
    "probe": "balanced-write",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 61,
        "both_correct": 0,
        "prediction_changed": 14
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 64,
        "both_correct": 0,
        "prediction_changed": 8
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 60,
        "both_correct": 2,
        "prediction_changed": 13
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 32,
        "both_correct": 0,
        "prediction_changed": 16
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 39,
        "both_correct": 0,
        "prediction_changed": 15
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 37,
        "both_correct": 0,
        "prediction_changed": 9
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 10,
        "both_correct": 0,
        "prediction_changed": 15
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 17,
        "both_correct": 0,
        "prediction_changed": 19
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 15,
        "both_correct": 0,
        "prediction_changed": 9
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.684973239898682,
        "grad_norm": 2.33461332321167
      },
      {
        "step": 250,
        "loss": 3.4319891929626465,
        "grad_norm": 2.1730668544769287
      },
      {
        "step": 500,
        "loss": 3.407721519470215,
        "grad_norm": 1.7623332738876343
      },
      {
        "step": 750,
        "loss": 3.2545413970947266,
        "grad_norm": 2.2550108432769775
      },
      {
        "step": 1000,
        "loss": 3.2628564834594727,
        "grad_norm": 2.702392816543579
      },
      {
        "step": 1250,
        "loss": 3.2676010131835938,
        "grad_norm": 2.841407060623169
      },
      {
        "step": 1500,
        "loss": 1.6970239877700806,
        "grad_norm": 2.8444390296936035
      },
      {
        "step": 1750,
        "loss": 2.9993138313293457,
        "grad_norm": 3.32063364982605
      },
      {
        "step": 2000,
        "loss": 1.67661452293396,
        "grad_norm": 3.243040084838867
      },
      {
        "step": 2250,
        "loss": 3.1660280227661133,
        "grad_norm": 3.877685308456421
      },
      {
        "step": 2500,
        "loss": 1.147744059562683,
        "grad_norm": 3.191068172454834
      },
      {
        "step": 2750,
        "loss": 3.343027353286743,
        "grad_norm": 5.208192825317383
      },
      {
        "step": 3000,
        "loss": 0.9442742466926575,
        "grad_norm": 2.807675838470459
      }
    ],
    "paired_eval_seed": 191070000,
    "arm": "data",
    "init_seed": 10107,
    "data_seed": 35185,
    "order_seed": 10107,
    "eval_seed": 10107,
    "macro_accuracy": 0.19192708333333333
  },
  {
    "mode": "fixed",
    "seed": 10107,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 44.280331521,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.71875,
      "4:8": 0.70703125,
      "4:32": 0.78125,
      "4:128": 0.71484375,
      "4:256": 0.7421875,
      "8:0": 0.41796875,
      "8:8": 0.48046875,
      "8:32": 0.5078125,
      "8:128": 0.4375,
      "8:256": 0.50390625,
      "16:0": 0.26953125,
      "16:8": 0.328125,
      "16:32": 0.33203125,
      "16:128": 0.25,
      "16:256": 0.30859375
    },
    "probe": "aligned",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 187,
        "both_correct": 70,
        "prediction_changed": 115
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 179,
        "both_correct": 58,
        "prediction_changed": 102
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 196,
        "both_correct": 74,
        "prediction_changed": 113
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 120,
        "both_correct": 34,
        "prediction_changed": 110
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 135,
        "both_correct": 35,
        "prediction_changed": 116
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 104,
        "both_correct": 25,
        "prediction_changed": 107
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 56,
        "both_correct": 5,
        "prediction_changed": 109
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 61,
        "both_correct": 8,
        "prediction_changed": 114
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 70,
        "both_correct": 7,
        "prediction_changed": 115
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.697910308837891,
        "grad_norm": 2.3225913047790527
      },
      {
        "step": 250,
        "loss": 3.4567432403564453,
        "grad_norm": 2.2012271881103516
      },
      {
        "step": 500,
        "loss": 3.403104066848755,
        "grad_norm": 1.7013181447982788
      },
      {
        "step": 750,
        "loss": 3.526319980621338,
        "grad_norm": 2.2643067836761475
      },
      {
        "step": 1000,
        "loss": 3.2529401779174805,
        "grad_norm": 2.3722550868988037
      },
      {
        "step": 1250,
        "loss": 2.8015408515930176,
        "grad_norm": 2.88187575340271
      },
      {
        "step": 1500,
        "loss": 2.093008518218994,
        "grad_norm": 2.9677011966705322
      },
      {
        "step": 1750,
        "loss": 3.2581353187561035,
        "grad_norm": 6.093807697296143
      },
      {
        "step": 2000,
        "loss": 1.3027242422103882,
        "grad_norm": 4.475614547729492
      },
      {
        "step": 2250,
        "loss": 1.646074652671814,
        "grad_norm": 5.600577354431152
      },
      {
        "step": 2500,
        "loss": 0.5608611702919006,
        "grad_norm": 4.0483269691467285
      },
      {
        "step": 2750,
        "loss": 1.6726744174957275,
        "grad_norm": 7.099915981292725
      },
      {
        "step": 3000,
        "loss": 0.18095500767230988,
        "grad_norm": 2.1043550968170166
      }
    ],
    "paired_eval_seed": 191070000,
    "arm": "data",
    "init_seed": 10107,
    "data_seed": 35185,
    "order_seed": 10107,
    "eval_seed": 10107,
    "macro_accuracy": 0.5
  },
  {
    "mode": "fixed",
    "seed": 10107,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 87.190337582,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.28125,
      "4:8": 0.26953125,
      "4:32": 0.28125,
      "4:128": 0.2265625,
      "4:256": 0.24609375,
      "8:0": 0.19140625,
      "8:8": 0.21484375,
      "8:32": 0.203125,
      "8:128": 0.16796875,
      "8:256": 0.1953125,
      "16:0": 0.12109375,
      "16:8": 0.09375,
      "16:32": 0.12890625,
      "16:128": 0.08203125,
      "16:256": 0.10546875
    },
    "probe": "control",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 66,
        "both_correct": 1,
        "prediction_changed": 17
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 66,
        "both_correct": 1,
        "prediction_changed": 13
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 57,
        "both_correct": 0,
        "prediction_changed": 17
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 34,
        "both_correct": 2,
        "prediction_changed": 21
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 34,
        "both_correct": 1,
        "prediction_changed": 18
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 33,
        "both_correct": 1,
        "prediction_changed": 14
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 14,
        "both_correct": 1,
        "prediction_changed": 18
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 19,
        "both_correct": 0,
        "prediction_changed": 16
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 16,
        "both_correct": 0,
        "prediction_changed": 15
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.678952217102051,
        "grad_norm": 2.3196184635162354
      },
      {
        "step": 250,
        "loss": 3.395838499069214,
        "grad_norm": 2.180297613143921
      },
      {
        "step": 500,
        "loss": 3.3634090423583984,
        "grad_norm": 1.792711615562439
      },
      {
        "step": 750,
        "loss": 3.163883924484253,
        "grad_norm": 2.2522220611572266
      },
      {
        "step": 1000,
        "loss": 3.384469509124756,
        "grad_norm": 2.8839495182037354
      },
      {
        "step": 1250,
        "loss": 2.776461362838745,
        "grad_norm": 2.8761425018310547
      },
      {
        "step": 1500,
        "loss": 1.3606010675430298,
        "grad_norm": 2.7796738147735596
      },
      {
        "step": 1750,
        "loss": 3.2419488430023193,
        "grad_norm": 3.6654372215270996
      },
      {
        "step": 2000,
        "loss": 1.2555460929870605,
        "grad_norm": 3.1727702617645264
      },
      {
        "step": 2250,
        "loss": 2.987187385559082,
        "grad_norm": 3.6748008728027344
      },
      {
        "step": 2500,
        "loss": 1.2273342609405518,
        "grad_norm": 3.857631206512451
      },
      {
        "step": 2750,
        "loss": 2.4996120929718018,
        "grad_norm": 3.430616855621338
      },
      {
        "step": 3000,
        "loss": 1.1305129528045654,
        "grad_norm": 3.3669981956481934
      }
    ],
    "paired_eval_seed": 191070000,
    "arm": "data",
    "init_seed": 10107,
    "data_seed": 35185,
    "order_seed": 10107,
    "eval_seed": 10107,
    "macro_accuracy": 0.18723958333333332
  },
  {
    "mode": "fixed",
    "seed": 20111,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 46.34320326000001,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.54296875,
      "4:8": 0.62890625,
      "4:32": 0.62890625,
      "4:128": 0.53515625,
      "4:256": 0.49609375,
      "8:0": 0.36328125,
      "8:8": 0.34765625,
      "8:32": 0.36328125,
      "8:128": 0.34375,
      "8:256": 0.36328125,
      "16:0": 0.23046875,
      "16:8": 0.21484375,
      "16:32": 0.22265625,
      "16:128": 0.19921875,
      "16:256": 0.1953125
    },
    "probe": "control",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 143,
        "both_correct": 39,
        "prediction_changed": 94
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 155,
        "both_correct": 46,
        "prediction_changed": 96
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 149,
        "both_correct": 46,
        "prediction_changed": 98
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 82,
        "both_correct": 13,
        "prediction_changed": 84
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 79,
        "both_correct": 8,
        "prediction_changed": 86
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 82,
        "both_correct": 10,
        "prediction_changed": 87
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 27,
        "both_correct": 1,
        "prediction_changed": 92
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 46,
        "both_correct": 2,
        "prediction_changed": 90
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 47,
        "both_correct": 2,
        "prediction_changed": 98
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.716504096984863,
        "grad_norm": 2.3092751502990723
      },
      {
        "step": 250,
        "loss": 3.5005388259887695,
        "grad_norm": 1.979360818862915
      },
      {
        "step": 500,
        "loss": 3.413252830505371,
        "grad_norm": 2.0913190841674805
      },
      {
        "step": 750,
        "loss": 3.453784465789795,
        "grad_norm": 2.046999454498291
      },
      {
        "step": 1000,
        "loss": 3.356992244720459,
        "grad_norm": 2.7872841358184814
      },
      {
        "step": 1250,
        "loss": 2.356452465057373,
        "grad_norm": 2.4060354232788086
      },
      {
        "step": 1500,
        "loss": 2.3853037357330322,
        "grad_norm": 2.6720497608184814
      },
      {
        "step": 1750,
        "loss": 1.7628313302993774,
        "grad_norm": 2.6718084812164307
      },
      {
        "step": 2000,
        "loss": 2.8489177227020264,
        "grad_norm": 2.7002007961273193
      },
      {
        "step": 2250,
        "loss": 2.6547646522521973,
        "grad_norm": 3.9631569385528564
      },
      {
        "step": 2500,
        "loss": 1.023959994316101,
        "grad_norm": 3.481151819229126
      },
      {
        "step": 2750,
        "loss": 1.4851961135864258,
        "grad_norm": 4.436033725738525
      },
      {
        "step": 3000,
        "loss": 2.560458183288574,
        "grad_norm": 5.751330375671387
      }
    ],
    "paired_eval_seed": 291110000,
    "arm": "data",
    "init_seed": 20111,
    "data_seed": 55193,
    "order_seed": 20111,
    "eval_seed": 20111,
    "macro_accuracy": 0.37838541666666664
  },
  {
    "mode": "fixed",
    "seed": 20111,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 63.371522904,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.75390625,
      "4:8": 0.7265625,
      "4:32": 0.75,
      "4:128": 0.765625,
      "4:256": 0.74609375,
      "8:0": 0.5,
      "8:8": 0.51953125,
      "8:32": 0.54296875,
      "8:128": 0.484375,
      "8:256": 0.4921875,
      "16:0": 0.28515625,
      "16:8": 0.26171875,
      "16:32": 0.3125,
      "16:128": 0.28515625,
      "16:256": 0.2265625
    },
    "probe": "balanced-write",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 189,
        "both_correct": 69,
        "prediction_changed": 112
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 193,
        "both_correct": 76,
        "prediction_changed": 108
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 173,
        "both_correct": 57,
        "prediction_changed": 105
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 126,
        "both_correct": 33,
        "prediction_changed": 112
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 120,
        "both_correct": 26,
        "prediction_changed": 105
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 116,
        "both_correct": 23,
        "prediction_changed": 108
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 56,
        "both_correct": 6,
        "prediction_changed": 114
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 63,
        "both_correct": 7,
        "prediction_changed": 106
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 50,
        "both_correct": 4,
        "prediction_changed": 118
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.705135345458984,
        "grad_norm": 2.3015928268432617
      },
      {
        "step": 250,
        "loss": 3.512590169906616,
        "grad_norm": 1.9939056634902954
      },
      {
        "step": 500,
        "loss": 3.4725637435913086,
        "grad_norm": 2.106132984161377
      },
      {
        "step": 750,
        "loss": 3.5084218978881836,
        "grad_norm": 2.1871373653411865
      },
      {
        "step": 1000,
        "loss": 3.450453519821167,
        "grad_norm": 2.600857734680176
      },
      {
        "step": 1250,
        "loss": 2.1503236293792725,
        "grad_norm": 2.270137071609497
      },
      {
        "step": 1500,
        "loss": 2.439194917678833,
        "grad_norm": 2.3717446327209473
      },
      {
        "step": 1750,
        "loss": 1.4216680526733398,
        "grad_norm": 2.83068585395813
      },
      {
        "step": 2000,
        "loss": 2.4604756832122803,
        "grad_norm": 3.709803342819214
      },
      {
        "step": 2250,
        "loss": 1.6518409252166748,
        "grad_norm": 4.717042446136475
      },
      {
        "step": 2500,
        "loss": 0.6879432201385498,
        "grad_norm": 3.562086820602417
      },
      {
        "step": 2750,
        "loss": 1.3012288808822632,
        "grad_norm": 4.358445644378662
      },
      {
        "step": 3000,
        "loss": 1.8116735219955444,
        "grad_norm": 7.44315242767334
      }
    ],
    "paired_eval_seed": 291110000,
    "arm": "data",
    "init_seed": 20111,
    "data_seed": 55193,
    "order_seed": 20111,
    "eval_seed": 20111,
    "macro_accuracy": 0.51015625
  },
  {
    "mode": "fixed",
    "seed": 40123,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 46.704954442,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.55078125,
      "4:8": 0.6015625,
      "4:32": 0.4765625,
      "4:128": 0.58984375,
      "4:256": 0.48828125,
      "8:0": 0.30078125,
      "8:8": 0.359375,
      "8:32": 0.35546875,
      "8:128": 0.3046875,
      "8:256": 0.33984375,
      "16:0": 0.171875,
      "16:8": 0.2109375,
      "16:32": 0.19921875,
      "16:128": 0.21875,
      "16:256": 0.20703125
    },
    "probe": "balanced-write",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 146,
        "both_correct": 41,
        "prediction_changed": 90
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 128,
        "both_correct": 28,
        "prediction_changed": 86
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 129,
        "both_correct": 30,
        "prediction_changed": 81
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 81,
        "both_correct": 10,
        "prediction_changed": 88
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 72,
        "both_correct": 11,
        "prediction_changed": 86
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 74,
        "both_correct": 9,
        "prediction_changed": 88
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 47,
        "both_correct": 7,
        "prediction_changed": 85
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 46,
        "both_correct": 5,
        "prediction_changed": 99
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 43,
        "both_correct": 3,
        "prediction_changed": 88
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.795490741729736,
        "grad_norm": 2.2824976444244385
      },
      {
        "step": 250,
        "loss": 3.5205025672912598,
        "grad_norm": 2.0739352703094482
      },
      {
        "step": 500,
        "loss": 3.4307780265808105,
        "grad_norm": 1.8655422925949097
      },
      {
        "step": 750,
        "loss": 3.4742255210876465,
        "grad_norm": 2.346334457397461
      },
      {
        "step": 1000,
        "loss": 3.135457754135132,
        "grad_norm": 2.3426995277404785
      },
      {
        "step": 1250,
        "loss": 2.554161787033081,
        "grad_norm": 2.951303720474243
      },
      {
        "step": 1500,
        "loss": 2.9988956451416016,
        "grad_norm": 3.3908286094665527
      },
      {
        "step": 1750,
        "loss": 1.5777393579483032,
        "grad_norm": 3.2968547344207764
      },
      {
        "step": 2000,
        "loss": 2.495927095413208,
        "grad_norm": 3.921776533126831
      },
      {
        "step": 2250,
        "loss": 1.3723094463348389,
        "grad_norm": 4.421520709991455
      },
      {
        "step": 2500,
        "loss": 2.570493221282959,
        "grad_norm": 4.612032413482666
      },
      {
        "step": 2750,
        "loss": 1.622739553451538,
        "grad_norm": 6.271425247192383
      },
      {
        "step": 3000,
        "loss": 0.7146477103233337,
        "grad_norm": 3.0100491046905518
      }
    ],
    "paired_eval_seed": 491230000,
    "arm": "data",
    "init_seed": 40123,
    "data_seed": 95217,
    "order_seed": 40123,
    "eval_seed": 40123,
    "macro_accuracy": 0.35833333333333334
  },
  {
    "mode": "fixed",
    "seed": 40123,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 80.88032544999999,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.62890625,
      "4:8": 0.6015625,
      "4:32": 0.546875,
      "4:128": 0.59765625,
      "4:256": 0.609375,
      "8:0": 0.375,
      "8:8": 0.37890625,
      "8:32": 0.35546875,
      "8:128": 0.33203125,
      "8:256": 0.39453125,
      "16:0": 0.171875,
      "16:8": 0.22265625,
      "16:32": 0.20703125,
      "16:128": 0.2109375,
      "16:256": 0.21484375
    },
    "probe": "aligned",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 157,
        "both_correct": 43,
        "prediction_changed": 92
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 142,
        "both_correct": 37,
        "prediction_changed": 88
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 145,
        "both_correct": 36,
        "prediction_changed": 88
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 103,
        "both_correct": 17,
        "prediction_changed": 101
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 77,
        "both_correct": 9,
        "prediction_changed": 80
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 99,
        "both_correct": 17,
        "prediction_changed": 98
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 35,
        "both_correct": 1,
        "prediction_changed": 104
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 42,
        "both_correct": 3,
        "prediction_changed": 101
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 35,
        "both_correct": 3,
        "prediction_changed": 101
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.81375789642334,
        "grad_norm": 2.281471014022827
      },
      {
        "step": 250,
        "loss": 3.5186305046081543,
        "grad_norm": 2.0944368839263916
      },
      {
        "step": 500,
        "loss": 3.4432835578918457,
        "grad_norm": 1.8722299337387085
      },
      {
        "step": 750,
        "loss": 3.2753677368164062,
        "grad_norm": 2.2215330600738525
      },
      {
        "step": 1000,
        "loss": 3.1268820762634277,
        "grad_norm": 2.4127278327941895
      },
      {
        "step": 1250,
        "loss": 2.737467050552368,
        "grad_norm": 3.3567349910736084
      },
      {
        "step": 1500,
        "loss": 3.0946881771087646,
        "grad_norm": 3.82782244682312
      },
      {
        "step": 1750,
        "loss": 1.5647938251495361,
        "grad_norm": 3.857693672180176
      },
      {
        "step": 2000,
        "loss": 2.400808811187744,
        "grad_norm": 4.138132095336914
      },
      {
        "step": 2250,
        "loss": 0.7652781009674072,
        "grad_norm": 3.7832846641540527
      },
      {
        "step": 2500,
        "loss": 2.4397573471069336,
        "grad_norm": 5.488092422485352
      },
      {
        "step": 2750,
        "loss": 1.7850435972213745,
        "grad_norm": 6.083735942840576
      },
      {
        "step": 3000,
        "loss": 0.7037600874900818,
        "grad_norm": 2.961564779281616
      }
    ],
    "paired_eval_seed": 491230000,
    "arm": "data",
    "init_seed": 40123,
    "data_seed": 95217,
    "order_seed": 40123,
    "eval_seed": 40123,
    "macro_accuracy": 0.38984375
  },
  {
    "mode": "fixed",
    "seed": 40123,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 50.809753933,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.87109375,
      "4:8": 0.83984375,
      "4:32": 0.828125,
      "4:128": 0.859375,
      "4:256": 0.83203125,
      "8:0": 0.6171875,
      "8:8": 0.62109375,
      "8:32": 0.59375,
      "8:128": 0.609375,
      "8:256": 0.6015625,
      "16:0": 0.35546875,
      "16:8": 0.40234375,
      "16:32": 0.359375,
      "16:128": 0.375,
      "16:256": 0.37109375
    },
    "probe": "control",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 221,
        "both_correct": 96,
        "prediction_changed": 119
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 222,
        "both_correct": 99,
        "prediction_changed": 120
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 212,
        "both_correct": 86,
        "prediction_changed": 112
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 152,
        "both_correct": 43,
        "prediction_changed": 114
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 153,
        "both_correct": 38,
        "prediction_changed": 110
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 139,
        "both_correct": 41,
        "prediction_changed": 117
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 66,
        "both_correct": 9,
        "prediction_changed": 125
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 84,
        "both_correct": 10,
        "prediction_changed": 117
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 81,
        "both_correct": 8,
        "prediction_changed": 112
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.7933759689331055,
        "grad_norm": 2.311748743057251
      },
      {
        "step": 250,
        "loss": 3.525019884109497,
        "grad_norm": 2.0744972229003906
      },
      {
        "step": 500,
        "loss": 3.435443639755249,
        "grad_norm": 1.8395698070526123
      },
      {
        "step": 750,
        "loss": 3.380314588546753,
        "grad_norm": 2.1883108615875244
      },
      {
        "step": 1000,
        "loss": 3.4320197105407715,
        "grad_norm": 2.0676846504211426
      },
      {
        "step": 1250,
        "loss": 3.0874996185302734,
        "grad_norm": 2.814256191253662
      },
      {
        "step": 1500,
        "loss": 3.0299878120422363,
        "grad_norm": 4.132758617401123
      },
      {
        "step": 1750,
        "loss": 0.7847975492477417,
        "grad_norm": 3.201073169708252
      },
      {
        "step": 2000,
        "loss": 1.0015385150909424,
        "grad_norm": 3.2875988483428955
      },
      {
        "step": 2250,
        "loss": 0.24145136773586273,
        "grad_norm": 1.640608310699463
      },
      {
        "step": 2500,
        "loss": 1.9091036319732666,
        "grad_norm": 9.587397575378418
      },
      {
        "step": 2750,
        "loss": 0.6740171313285828,
        "grad_norm": 4.270798683166504
      },
      {
        "step": 3000,
        "loss": 0.07635316252708435,
        "grad_norm": 1.3387773036956787
      }
    ],
    "paired_eval_seed": 491230000,
    "arm": "data",
    "init_seed": 40123,
    "data_seed": 95217,
    "order_seed": 40123,
    "eval_seed": 40123,
    "macro_accuracy": 0.6091145833333333
  }
]
```
