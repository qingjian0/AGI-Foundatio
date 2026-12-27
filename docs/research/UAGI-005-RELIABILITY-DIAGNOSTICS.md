# UAGI-005: Calibration drift and common-mode failure diagnostics

## Research questions

UAGI-004 assumes a stable calibration channel and independent sampling within
each stream. UAGI-005 adds two diagnostics:

1. Can time-separated trusted calibration samples show evidence that sensor
   sensitivity or false-positive rates have shifted?
2. Do paired component failures co-occur more often than an independence
   baseline would predict?

## Calibration drift

The detector divides time-ordered known-on and known-off calibration sequences
into early and late windows. It computes four Hoeffding intervals: early and
late sensitivity, and early and late false-positive rate. A Bonferroni allocation
controls the family-wise error target across these four comparisons under
independent bounded samples within each window.

Non-overlap is treated as evidence of a rate change. Overlap is not evidence that
the sensor is stable: the samples may be too small or the change too subtle.
The split is a diagnostic design choice, not an automatically optimized change
point detector. Abrupt, gradual, cyclic, and context-dependent drift require
separate evaluation.

## Common-mode failure association

For paired binary failure streams A and B, the diagnostic reports:

- observed joint failure rate P(A=1, B=1);
- independence baseline P(A=1)P(B=1);
- excess joint failure rate;
- joint-failure lift; and
- phi correlation.

These are descriptive dependence measures. They do not prove a common root cause:
shared load, common environment, reporting artifacts, selection effects, or
unobserved confounders may create the same association. Causal diagnosis needs
controlled interventions or additional validated telemetry.

## Falsification and limitations

The tests include large synthetic drift, stable synthetic windows, perfectly
correlated failures, and an exactly balanced independent failure table. They are
logic checks, not field validation.

The drift interval guarantee assumes independent bounded observations within
each window and a stable mean inside each window. Serial dependence, clustering,
delayed labels, biased intervention channels, adaptive split selection, or
multiple unreported change-point searches invalidate the simple guarantee.
Future work should add sequentially valid change detection and coverage tests
under autocorrelation and realistic drift processes.

The common-mode metrics require correctly paired records and do not estimate
causal direction. No autonomous mechanism discovery or AGI capability is
claimed.
