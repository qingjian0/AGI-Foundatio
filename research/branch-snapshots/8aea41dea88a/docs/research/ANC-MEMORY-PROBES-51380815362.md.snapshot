# StableMemory initialization decomposition

Run [51380815362](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51380815362), head c3e9f204fb35d6fdd3f160d12cf099efa1a8e912. 3,000 steps per arm, 36,690 parameters. Data seed 15057, order/eval seed 43, recipient 43 and donor 29 except reverse. The control reproduces 18.78% from the prior fresh-data experiment. All parameters train normally. Fixed retention initialization (32,32); only selected initial parameter slices differ. An additional fixed panel has two distinct queries and unique target values per map, shared filler and identical fact prefix. 1,152 maps, 2,304 queries across nine fact/delay conditions, with independent RNG seeds. Both-correct rate rules out a query-blind prediction on that map.

|Probe|Original macro accuracy %|Paired query accuracy %|Both correct %|
|---|---:|---:|---:|
|aligned|41.22|39.15|16.93|
|reverse|20.99|14.84|0.52|
|output|36.12|31.55|10.85|
|zero-bias|37.60|35.37|13.72|
|write|63.15|62.07|42.36|
|project|62.16|60.76|41.67|
|address|55.39|52.78|31.51|
|control|18.78|13.72|0.09|

The write rows (value, write gate, erase gate) and the address rows (key/query) each produce large recoveries in this recipient. The output weights alone produce a smaller recovery. Swapping all memory parameters from 43 into 29 reduces the previous 29 recipient's 61.20% to 20.99%; this is a reverse transplant on the same training stream. Effects are not additive. The zero-address-bias and aligned-address initializations improve 43 without a donor. No inference of universal stability or pretraining quality from this selected pair.

Next experiment: compare baseline, initially aligned key/query, and a normalized value/constant initial write and erase rule on previously unused initializations, independent training RNG ranges, and distinct paired-query panels. No new parameters or frozen weights.

## Raw evaluation and optimization observations
```json
[
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 53.91205861900002,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.68359375,
      "4:8": 0.60546875,
      "4:32": 0.703125,
      "4:128": 0.60546875,
      "4:256": 0.6015625,
      "8:0": 0.39453125,
      "8:8": 0.3828125,
      "8:32": 0.390625,
      "8:128": 0.3984375,
      "8:256": 0.3515625,
      "16:0": 0.234375,
      "16:8": 0.23046875,
      "16:32": 0.23828125,
      "16:128": 0.19140625,
      "16:256": 0.171875
    },
    "probe": "aligned",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 156,
        "both_correct": 46,
        "prediction_changed": 93
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 161,
        "both_correct": 49,
        "prediction_changed": 95
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 155,
        "both_correct": 45,
        "prediction_changed": 102
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 92,
        "both_correct": 12,
        "prediction_changed": 99
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 98,
        "both_correct": 18,
        "prediction_changed": 98
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 88,
        "both_correct": 16,
        "prediction_changed": 94
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 57,
        "both_correct": 3,
        "prediction_changed": 104
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 46,
        "both_correct": 3,
        "prediction_changed": 106
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 49,
        "both_correct": 3,
        "prediction_changed": 113
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.8595662117004395,
        "grad_norm": 2.3051013946533203
      },
      {
        "step": 250,
        "loss": 3.5279171466827393,
        "grad_norm": 2.2483129501342773
      },
      {
        "step": 500,
        "loss": 3.49357533454895,
        "grad_norm": 2.2533411979675293
      },
      {
        "step": 750,
        "loss": 3.4123966693878174,
        "grad_norm": 2.3608922958374023
      },
      {
        "step": 1000,
        "loss": 3.1531999111175537,
        "grad_norm": 2.7623026371002197
      },
      {
        "step": 1250,
        "loss": 2.3784728050231934,
        "grad_norm": 2.2008635997772217
      },
      {
        "step": 1500,
        "loss": 2.3761706352233887,
        "grad_norm": 3.2186131477355957
      },
      {
        "step": 1750,
        "loss": 3.358091115951538,
        "grad_norm": 3.3407678604125977
      },
      {
        "step": 2000,
        "loss": 3.181382179260254,
        "grad_norm": 3.407466411590576
      },
      {
        "step": 2250,
        "loss": 1.9803985357284546,
        "grad_norm": 3.5441958904266357
      },
      {
        "step": 2500,
        "loss": 1.3994600772857666,
        "grad_norm": 4.483098983764648
      },
      {
        "step": 2750,
        "loss": 2.34942364692688,
        "grad_norm": 6.085112571716309
      },
      {
        "step": 3000,
        "loss": 1.5833632946014404,
        "grad_norm": 7.41547155380249
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.4122395833333333
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 59.438340697000015,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.3359375,
      "4:8": 0.25390625,
      "4:32": 0.30078125,
      "4:128": 0.25390625,
      "4:256": 0.3125,
      "8:0": 0.2265625,
      "8:8": 0.1953125,
      "8:32": 0.23046875,
      "8:128": 0.1953125,
      "8:256": 0.19140625,
      "16:0": 0.16015625,
      "16:8": 0.12890625,
      "16:32": 0.125,
      "16:128": 0.1171875,
      "16:256": 0.12109375
    },
    "probe": "reverse",
    "donor_seed": 43,
    "copied": [
      "blocks.0.memory.project.weight",
      "blocks.0.memory.project.bias",
      "blocks.0.memory.output.weight",
      "blocks.1.memory.project.weight",
      "blocks.1.memory.project.bias",
      "blocks.1.memory.output.weight"
    ],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 67,
        "both_correct": 2,
        "prediction_changed": 11
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 61,
        "both_correct": 1,
        "prediction_changed": 12
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 63,
        "both_correct": 0,
        "prediction_changed": 14
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 32,
        "both_correct": 0,
        "prediction_changed": 11
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 34,
        "both_correct": 3,
        "prediction_changed": 12
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 37,
        "both_correct": 0,
        "prediction_changed": 5
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 19,
        "both_correct": 0,
        "prediction_changed": 15
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 16,
        "both_correct": 0,
        "prediction_changed": 15
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 13,
        "both_correct": 0,
        "prediction_changed": 18
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.956829071044922,
        "grad_norm": 2.4013190269470215
      },
      {
        "step": 250,
        "loss": 3.6112706661224365,
        "grad_norm": 2.3153443336486816
      },
      {
        "step": 500,
        "loss": 3.34232497215271,
        "grad_norm": 2.364143133163452
      },
      {
        "step": 750,
        "loss": 3.5333967208862305,
        "grad_norm": 3.3212203979492188
      },
      {
        "step": 1000,
        "loss": 2.312223434448242,
        "grad_norm": 2.577517032623291
      },
      {
        "step": 1250,
        "loss": 1.4758285284042358,
        "grad_norm": 2.470963954925537
      },
      {
        "step": 1500,
        "loss": 2.2086942195892334,
        "grad_norm": 3.156306266784668
      },
      {
        "step": 1750,
        "loss": 2.270084857940674,
        "grad_norm": 3.1163666248321533
      },
      {
        "step": 2000,
        "loss": 3.0312137603759766,
        "grad_norm": 3.4445438385009766
      },
      {
        "step": 2250,
        "loss": 2.151822328567505,
        "grad_norm": 2.9875121116638184
      },
      {
        "step": 2500,
        "loss": 2.1064884662628174,
        "grad_norm": 3.773081064224243
      },
      {
        "step": 2750,
        "loss": 3.118852376937866,
        "grad_norm": 3.533846855163574
      },
      {
        "step": 3000,
        "loss": 2.717660665512085,
        "grad_norm": 3.9179627895355225
      }
    ],
    "arm": "data",
    "init_seed": 29,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.20989583333333334
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 59.042969682,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.60546875,
      "4:8": 0.57421875,
      "4:32": 0.6015625,
      "4:128": 0.5078125,
      "4:256": 0.46484375,
      "8:0": 0.36328125,
      "8:8": 0.2890625,
      "8:32": 0.35546875,
      "8:128": 0.36328125,
      "8:256": 0.34375,
      "16:0": 0.2109375,
      "16:8": 0.15234375,
      "16:32": 0.2109375,
      "16:128": 0.1953125,
      "16:256": 0.1796875
    },
    "probe": "output",
    "donor_seed": 29,
    "copied": [
      "blocks.0.memory.output.weight",
      "blocks.1.memory.output.weight"
    ],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 129,
        "both_correct": 30,
        "prediction_changed": 89
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 136,
        "both_correct": 33,
        "prediction_changed": 91
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 126,
        "both_correct": 29,
        "prediction_changed": 88
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 76,
        "both_correct": 13,
        "prediction_changed": 98
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 70,
        "both_correct": 4,
        "prediction_changed": 96
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 74,
        "both_correct": 11,
        "prediction_changed": 91
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 39,
        "both_correct": 2,
        "prediction_changed": 97
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 37,
        "both_correct": 2,
        "prediction_changed": 92
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 40,
        "both_correct": 1,
        "prediction_changed": 101
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.841306686401367,
        "grad_norm": 2.3469865322113037
      },
      {
        "step": 250,
        "loss": 3.5410537719726562,
        "grad_norm": 2.2320077419281006
      },
      {
        "step": 500,
        "loss": 3.440129518508911,
        "grad_norm": 2.1851918697357178
      },
      {
        "step": 750,
        "loss": 3.3977301120758057,
        "grad_norm": 2.4110727310180664
      },
      {
        "step": 1000,
        "loss": 3.190541982650757,
        "grad_norm": 2.4929778575897217
      },
      {
        "step": 1250,
        "loss": 1.8490864038467407,
        "grad_norm": 2.3208374977111816
      },
      {
        "step": 1500,
        "loss": 2.456336498260498,
        "grad_norm": 3.0393214225769043
      },
      {
        "step": 1750,
        "loss": 3.298858642578125,
        "grad_norm": 3.1536383628845215
      },
      {
        "step": 2000,
        "loss": 2.866354465484619,
        "grad_norm": 3.3449478149414062
      },
      {
        "step": 2250,
        "loss": 2.0818581581115723,
        "grad_norm": 3.6713762283325195
      },
      {
        "step": 2500,
        "loss": 1.6096361875534058,
        "grad_norm": 5.7154107093811035
      },
      {
        "step": 2750,
        "loss": 2.07595157623291,
        "grad_norm": 4.781421661376953
      },
      {
        "step": 3000,
        "loss": 1.6889605522155762,
        "grad_norm": 7.200084686279297
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.3611979166666667
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 47.507968672000004,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.54296875,
      "4:8": 0.59375,
      "4:32": 0.578125,
      "4:128": 0.5859375,
      "4:256": 0.57421875,
      "8:0": 0.3515625,
      "8:8": 0.33984375,
      "8:32": 0.35546875,
      "8:128": 0.328125,
      "8:256": 0.34765625,
      "16:0": 0.23828125,
      "16:8": 0.171875,
      "16:32": 0.2421875,
      "16:128": 0.21484375,
      "16:256": 0.17578125
    },
    "probe": "zero-bias",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 139,
        "both_correct": 34,
        "prediction_changed": 90
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 153,
        "both_correct": 43,
        "prediction_changed": 86
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 153,
        "both_correct": 46,
        "prediction_changed": 90
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 82,
        "both_correct": 7,
        "prediction_changed": 93
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 76,
        "both_correct": 11,
        "prediction_changed": 92
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 89,
        "both_correct": 11,
        "prediction_changed": 86
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 42,
        "both_correct": 0,
        "prediction_changed": 105
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 44,
        "both_correct": 3,
        "prediction_changed": 102
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 37,
        "both_correct": 3,
        "prediction_changed": 110
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.848669528961182,
        "grad_norm": 2.3572332859039307
      },
      {
        "step": 250,
        "loss": 3.538381338119507,
        "grad_norm": 2.2719180583953857
      },
      {
        "step": 500,
        "loss": 3.466355562210083,
        "grad_norm": 2.2500171661376953
      },
      {
        "step": 750,
        "loss": 3.5548620223999023,
        "grad_norm": 2.958376407623291
      },
      {
        "step": 1000,
        "loss": 3.0842394828796387,
        "grad_norm": 2.6633975505828857
      },
      {
        "step": 1250,
        "loss": 2.0453004837036133,
        "grad_norm": 2.5449776649475098
      },
      {
        "step": 1500,
        "loss": 2.793776512145996,
        "grad_norm": 3.192556858062744
      },
      {
        "step": 1750,
        "loss": 2.662943124771118,
        "grad_norm": 3.48121976852417
      },
      {
        "step": 2000,
        "loss": 3.224600076675415,
        "grad_norm": 3.548030138015747
      },
      {
        "step": 2250,
        "loss": 2.0671045780181885,
        "grad_norm": 3.505727529525757
      },
      {
        "step": 2500,
        "loss": 1.3961968421936035,
        "grad_norm": 3.9041099548339844
      },
      {
        "step": 2750,
        "loss": 2.8699722290039062,
        "grad_norm": 7.664746284484863
      },
      {
        "step": 3000,
        "loss": 1.7591626644134521,
        "grad_norm": 6.520912170410156
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.37604166666666666
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 88.40452537299998,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.875,
      "4:8": 0.890625,
      "4:32": 0.85546875,
      "4:128": 0.87890625,
      "4:256": 0.86328125,
      "8:0": 0.66015625,
      "8:8": 0.62890625,
      "8:32": 0.6171875,
      "8:128": 0.63671875,
      "8:256": 0.66015625,
      "16:0": 0.39453125,
      "16:8": 0.40234375,
      "16:32": 0.41796875,
      "16:128": 0.36328125,
      "16:256": 0.328125
    },
    "probe": "write",
    "donor_seed": 29,
    "copied": [
      "blocks.0.memory.project.weight[24:None]",
      "blocks.0.memory.project.bias[24:None]",
      "blocks.1.memory.project.weight[24:None]",
      "blocks.1.memory.project.bias[24:None]"
    ],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 226,
        "both_correct": 101,
        "prediction_changed": 120
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 233,
        "both_correct": 106,
        "prediction_changed": 121
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 218,
        "both_correct": 92,
        "prediction_changed": 120
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 171,
        "both_correct": 52,
        "prediction_changed": 112
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 176,
        "both_correct": 59,
        "prediction_changed": 115
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 159,
        "both_correct": 45,
        "prediction_changed": 120
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 88,
        "both_correct": 16,
        "prediction_changed": 117
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 82,
        "both_correct": 12,
        "prediction_changed": 113
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 77,
        "both_correct": 5,
        "prediction_changed": 116
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.8212385177612305,
        "grad_norm": 2.3275985717773438
      },
      {
        "step": 250,
        "loss": 3.556338310241699,
        "grad_norm": 2.2767856121063232
      },
      {
        "step": 500,
        "loss": 3.4514319896698,
        "grad_norm": 2.189862012863159
      },
      {
        "step": 750,
        "loss": 3.547948122024536,
        "grad_norm": 2.676410675048828
      },
      {
        "step": 1000,
        "loss": 2.713810920715332,
        "grad_norm": 2.6483592987060547
      },
      {
        "step": 1250,
        "loss": 1.6511545181274414,
        "grad_norm": 2.5554656982421875
      },
      {
        "step": 1500,
        "loss": 1.7880271673202515,
        "grad_norm": 4.117996692657471
      },
      {
        "step": 1750,
        "loss": 2.253572463989258,
        "grad_norm": 7.252397060394287
      },
      {
        "step": 2000,
        "loss": 2.0567452907562256,
        "grad_norm": 10.618071556091309
      },
      {
        "step": 2250,
        "loss": 0.5407782793045044,
        "grad_norm": 4.752121448516846
      },
      {
        "step": 2500,
        "loss": 0.7620186805725098,
        "grad_norm": 8.039740562438965
      },
      {
        "step": 2750,
        "loss": 1.3640315532684326,
        "grad_norm": 7.941637992858887
      },
      {
        "step": 3000,
        "loss": 0.36508047580718994,
        "grad_norm": 5.2478156089782715
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.6315104166666666
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 64.22903672000001,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.859375,
      "4:8": 0.87890625,
      "4:32": 0.84375,
      "4:128": 0.83984375,
      "4:256": 0.85546875,
      "8:0": 0.6328125,
      "8:8": 0.57421875,
      "8:32": 0.625,
      "8:128": 0.5859375,
      "8:256": 0.65625,
      "16:0": 0.3828125,
      "16:8": 0.45703125,
      "16:32": 0.41015625,
      "16:128": 0.36328125,
      "16:256": 0.359375
    },
    "probe": "project",
    "donor_seed": 29,
    "copied": [
      "blocks.0.memory.project.weight",
      "blocks.0.memory.project.bias",
      "blocks.1.memory.project.weight",
      "blocks.1.memory.project.bias"
    ],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 211,
        "both_correct": 90,
        "prediction_changed": 118
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 230,
        "both_correct": 103,
        "prediction_changed": 119
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 222,
        "both_correct": 95,
        "prediction_changed": 118
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 153,
        "both_correct": 42,
        "prediction_changed": 118
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 165,
        "both_correct": 54,
        "prediction_changed": 119
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 157,
        "both_correct": 48,
        "prediction_changed": 121
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 85,
        "both_correct": 16,
        "prediction_changed": 119
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 94,
        "both_correct": 19,
        "prediction_changed": 119
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 83,
        "both_correct": 13,
        "prediction_changed": 119
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.826378345489502,
        "grad_norm": 2.311911106109619
      },
      {
        "step": 250,
        "loss": 3.563645362854004,
        "grad_norm": 2.266646385192871
      },
      {
        "step": 500,
        "loss": 3.4016799926757812,
        "grad_norm": 2.2541344165802
      },
      {
        "step": 750,
        "loss": 3.3871498107910156,
        "grad_norm": 3.2316319942474365
      },
      {
        "step": 1000,
        "loss": 2.4342808723449707,
        "grad_norm": 2.6784074306488037
      },
      {
        "step": 1250,
        "loss": 1.5802829265594482,
        "grad_norm": 2.5579614639282227
      },
      {
        "step": 1500,
        "loss": 1.8034180402755737,
        "grad_norm": 4.894474983215332
      },
      {
        "step": 1750,
        "loss": 2.435424566268921,
        "grad_norm": 7.637367248535156
      },
      {
        "step": 2000,
        "loss": 1.7904726266860962,
        "grad_norm": 9.5980224609375
      },
      {
        "step": 2250,
        "loss": 0.824463427066803,
        "grad_norm": 8.381009101867676
      },
      {
        "step": 2500,
        "loss": 0.6478009223937988,
        "grad_norm": 5.0474853515625
      },
      {
        "step": 2750,
        "loss": 1.4994993209838867,
        "grad_norm": 10.304866790771484
      },
      {
        "step": 3000,
        "loss": 0.7949488759040833,
        "grad_norm": 8.221650123596191
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.6216145833333333
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 87.81223855799999,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.8046875,
      "4:8": 0.80859375,
      "4:32": 0.81640625,
      "4:128": 0.8046875,
      "4:256": 0.828125,
      "8:0": 0.60546875,
      "8:8": 0.5546875,
      "8:32": 0.52734375,
      "8:128": 0.52734375,
      "8:256": 0.51171875,
      "16:0": 0.30078125,
      "16:8": 0.29296875,
      "16:32": 0.328125,
      "16:128": 0.34375,
      "16:256": 0.25390625
    },
    "probe": "address",
    "donor_seed": 29,
    "copied": [
      "blocks.0.memory.project.weight[0:16]",
      "blocks.0.memory.project.bias[0:16]",
      "blocks.1.memory.project.weight[0:16]",
      "blocks.1.memory.project.bias[0:16]"
    ],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 212,
        "both_correct": 90,
        "prediction_changed": 117
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 194,
        "both_correct": 72,
        "prediction_changed": 105
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 209,
        "both_correct": 86,
        "prediction_changed": 111
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 118,
        "both_correct": 26,
        "prediction_changed": 113
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 141,
        "both_correct": 36,
        "prediction_changed": 112
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 132,
        "both_correct": 29,
        "prediction_changed": 116
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 75,
        "both_correct": 8,
        "prediction_changed": 115
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 75,
        "both_correct": 9,
        "prediction_changed": 120
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 60,
        "both_correct": 7,
        "prediction_changed": 113
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.829526424407959,
        "grad_norm": 2.3190863132476807
      },
      {
        "step": 250,
        "loss": 3.525926351547241,
        "grad_norm": 2.272631883621216
      },
      {
        "step": 500,
        "loss": 3.4685709476470947,
        "grad_norm": 2.235016107559204
      },
      {
        "step": 750,
        "loss": 3.467252254486084,
        "grad_norm": 2.500880718231201
      },
      {
        "step": 1000,
        "loss": 2.928956985473633,
        "grad_norm": 2.4066851139068604
      },
      {
        "step": 1250,
        "loss": 2.0820767879486084,
        "grad_norm": 2.450648307800293
      },
      {
        "step": 1500,
        "loss": 2.4730939865112305,
        "grad_norm": 3.853485345840454
      },
      {
        "step": 1750,
        "loss": 3.078859329223633,
        "grad_norm": 5.40952730178833
      },
      {
        "step": 2000,
        "loss": 2.0127949714660645,
        "grad_norm": 5.61079216003418
      },
      {
        "step": 2250,
        "loss": 1.3404349088668823,
        "grad_norm": 4.996369361877441
      },
      {
        "step": 2500,
        "loss": 0.6840209364891052,
        "grad_norm": 6.389199256896973
      },
      {
        "step": 2750,
        "loss": 1.6725417375564575,
        "grad_norm": 8.119772911071777
      },
      {
        "step": 3000,
        "loss": 0.49614807963371277,
        "grad_norm": 4.392513751983643
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.55390625
  },
  {
    "mode": "fixed",
    "seed": 43,
    "steps": 3000,
    "parameters": 36690,
    "seconds": 79.663949073,
    "curriculum": false,
    "matched_mixture": true,
    "training_positions": 2512000,
    "accuracy": {
      "4:0": 0.27734375,
      "4:8": 0.2578125,
      "4:32": 0.33203125,
      "4:128": 0.21875,
      "4:256": 0.26953125,
      "8:0": 0.14453125,
      "8:8": 0.171875,
      "8:32": 0.21484375,
      "8:128": 0.19140625,
      "8:256": 0.1640625,
      "16:0": 0.1328125,
      "16:8": 0.09765625,
      "16:32": 0.14453125,
      "16:128": 0.1015625,
      "16:256": 0.09765625
    },
    "probe": "control",
    "donor_seed": 29,
    "copied": [],
    "paired_query": {
      "4:0": {
        "queries": 256,
        "maps": 128,
        "hits": 49,
        "both_correct": 0,
        "prediction_changed": 16
      },
      "4:128": {
        "queries": 256,
        "maps": 128,
        "hits": 63,
        "both_correct": 0,
        "prediction_changed": 13
      },
      "4:256": {
        "queries": 256,
        "maps": 128,
        "hits": 59,
        "both_correct": 0,
        "prediction_changed": 13
      },
      "8:0": {
        "queries": 256,
        "maps": 128,
        "hits": 30,
        "both_correct": 0,
        "prediction_changed": 17
      },
      "8:128": {
        "queries": 256,
        "maps": 128,
        "hits": 34,
        "both_correct": 0,
        "prediction_changed": 12
      },
      "8:256": {
        "queries": 256,
        "maps": 128,
        "hits": 31,
        "both_correct": 1,
        "prediction_changed": 16
      },
      "16:0": {
        "queries": 256,
        "maps": 128,
        "hits": 18,
        "both_correct": 0,
        "prediction_changed": 18
      },
      "16:128": {
        "queries": 256,
        "maps": 128,
        "hits": 16,
        "both_correct": 0,
        "prediction_changed": 8
      },
      "16:256": {
        "queries": 256,
        "maps": 128,
        "hits": 16,
        "both_correct": 0,
        "prediction_changed": 17
      }
    },
    "curve": [
      {
        "step": 1,
        "loss": 4.845032691955566,
        "grad_norm": 2.345853090286255
      },
      {
        "step": 250,
        "loss": 3.5361196994781494,
        "grad_norm": 2.2894325256347656
      },
      {
        "step": 500,
        "loss": 3.4644248485565186,
        "grad_norm": 2.249825954437256
      },
      {
        "step": 750,
        "loss": 3.3119843006134033,
        "grad_norm": 3.314854383468628
      },
      {
        "step": 1000,
        "loss": 2.846456527709961,
        "grad_norm": 3.0195484161376953
      },
      {
        "step": 1250,
        "loss": 1.7702014446258545,
        "grad_norm": 2.5895214080810547
      },
      {
        "step": 1500,
        "loss": 2.3915812969207764,
        "grad_norm": 2.9692206382751465
      },
      {
        "step": 1750,
        "loss": 2.8903403282165527,
        "grad_norm": 3.724453926086426
      },
      {
        "step": 2000,
        "loss": 2.8968632221221924,
        "grad_norm": 3.335606336593628
      },
      {
        "step": 2250,
        "loss": 2.463397264480591,
        "grad_norm": 3.469115972518921
      },
      {
        "step": 2500,
        "loss": 1.4442362785339355,
        "grad_norm": 3.243738889694214
      },
      {
        "step": 2750,
        "loss": 3.1493782997131348,
        "grad_norm": 3.1506340503692627
      },
      {
        "step": 3000,
        "loss": 2.613529920578003,
        "grad_norm": 4.2022833824157715
      }
    ],
    "arm": "data",
    "init_seed": 43,
    "data_seed": 15057,
    "order_seed": 43,
    "eval_seed": 43,
    "macro_accuracy": 0.18776041666666668
  }
]
```
