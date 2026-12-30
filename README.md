# MG-LaDDR

Single-core comparison with LaDDR fae1b0d on 48 tracks and 14 genes.

| Workload | Speedup | Peak RSS vs. baseline |
| --- | ---: | ---: |
| Stepwise outputs | 7.34× | 68.9% lower |
| Paired final tables only | 20.01× | 68.6% lower |

The stepwise outputs matched. Paired mode produced the same final tables while skipping intermediate models.

## Quick start

Download the Linux x86-64 archive and its SHA-256 file from [v1.0.0](https://github.com/MikeGong1/MG-LaDDR/releases/tag/v1.0.0). Run these commands in the download directory, replacing the example inputs with your own.

```bash
sha256sum -c MG-LaDDR-v1.0.0-linux-x86_64.tar.gz.sha256
tar -xzf MG-LaDDR-v1.0.0-linux-x86_64.tar.gz
export PATH="$PWD/MG-LaDDR-v1.0.0-linux-x86_64/bin:$PATH"
laddr init myproject
laddr setup --help
```

Edit the generated configuration and coverage manifest before running setup. [Upstream documentation](https://github.com/PejLab/LaDDR).

## Citation and license

Cite [MikeGong1, MG-LaDDR v1.0.0](https://github.com/MikeGong1/MG-LaDDR/releases/tag/v1.0.0) and the original research listed in [CITATION.cff](CITATION.cff).

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE-MG.txt) covers separately licensable original MG contributions. Upstream and third-party licenses remain in effect.
