# MGLaDDR

Single-core comparison with LaDDR fae1b0d on 48 tracks and 14 genes.

| Workload | Speedup | Peak RSS vs. baseline |
| --- | ---: | ---: |
| Stepwise outputs | 7.34× | 68.9% lower |
| Paired final tables only | 20.01× | 68.6% lower |

The stepwise outputs matched. Paired mode produced the same final tables while skipping intermediate models.
