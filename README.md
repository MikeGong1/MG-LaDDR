# MGLaDDR

Latent RNA phenotyping based on LaDDR. Streams BigWig coverage and reuses genomic bins across paired phenotype calculations.

This repository builds on [PejLab/LaDDR](https://github.com/PejLab/LaDDR). See the [baseline documentation](https://github.com/MikeGong1/MGLaDDR/blob/fae1b0d7d1e95f6148cba1cdd852891cce6ec8e6/README.md) and the [MG source revision](https://github.com/MikeGong1/MGLaDDR/tree/aaa575e20ef699d3b3277f74ef04648ab7b92909) for the two code snapshots.

## What changed

- [src/laddr/coverage.py](src/laddr/coverage.py) — Processes coverage in tiles with a configurable scratch budget. The --scratch-mib option governs the working area for coverage, not total process RSS.
- [src/laddr/_runs.pyx](src/laddr/_runs.pyx) — Moves coverage accumulation into a compiled loop while preserving double-precision reduction order.
- [src/laddr/paired.py](src/laddr/paired.py) — Reuses the same bins for DDP and residual DDP. Calling paired_phenotypes avoids persisting models when only the two final tables are needed.

## Performance and memory

Two reversed-order comparisons on one Xeon Gold 6330 logical CPU. The baseline is upstream fae1b0d, which differs from the 1.0.0 tag. The test used 48 BigWig tracks, 14 genes, 64 bins per gene and at most four PCs. The candidate included a tuned decompression library. For each run the stage times are summed and the largest stage RSS is retained.

These measurements come from development builds. Unless specified otherwise, elapsed time and peak RSS are medians across runs. A fresh build can differ with the compiler, linked libraries and input. Times are wall-clock seconds. Speedup is baseline time divided by MG time. Peak RSS is in MiB. Negative RSS changes indicate savings.

| Workload | Baseline (s) | MG (s) | Speedup | Baseline RSS | MG RSS | RSS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stepwise outputs | 58.005621 | 7.90117 | 7.34× | 410.47 | 127.69 | -68.9% |
| Paired final tables only | 58.005621 | 2.898685 | 20.01× | 410.47 | 128.83 | -68.6% |

## Result agreement and limits

The stepwise run matched 16 files covering two matrices, 2,098 bins, 28 models and 98 phenotype rows. Checks included decoded text, array layouts, FP64 bits and PCA features. The paired path matched the final tables, binning and metadata but omits intermediate artifacts. Neither comparison reached the track subsampling threshold.

## Quick start

Run these commands in an environment with the [upstream prerequisites](https://github.com/MikeGong1/MGLaDDR/blob/fae1b0d7d1e95f6148cba1cdd852891cce6ec8e6/README.md). Replace example paths with your own.

```bash
git clone --branch mg-optimized https://github.com/MikeGong1/MGLaDDR.git
cd MGLaDDR
python -m pip install .
laddr init myproject
laddr coverage --help
```

[Build and usage notes](MG.md) · [Source changes](https://github.com/MikeGong1/MGLaDDR/compare/fae1b0d7d1e95f6148cba1cdd852891cce6ec8e6...aaa575e20ef699d3b3277f74ef04648ab7b92909)

## License

See the [upstream license](LICENSE). MITNC applies only to separately licensable original MG contributions, including the new documentation and benchmark commentary. Upstream materials, third-party components, and rights already granted remain governed by their existing terms. See [MIT + NO CLAUDE (MITNC-1.0)](LICENSE-MG.txt) for the exclusion and its scope.

## Citation

Please cite the original method and identify the software revision used in your analysis. For this MG source snapshot, cite [MikeGong1, MGLaDDR (2026), aaa575e20ef6](https://github.com/MikeGong1/MGLaDDR/tree/aaa575e20ef699d3b3277f74ef04648ab7b92909). [CITATION.cff](CITATION.cff) contains the software citation.

- [Data-driven RNA phenotyping captures genetically regulated dimensions of the transcriptome. American Journal of Human Genetics, 2026](https://doi.org/10.1016/j.ajhg.2026.06.005)
