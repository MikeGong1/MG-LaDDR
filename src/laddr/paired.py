"""在同一批已确定的箱上生成 配对的 DDP 和 rDDP，不持久化中间模型。"""
from pathlib import Path
import numpy as np
import pandas as pd

from .cli import phenotype_writer
from .coverage import DEFAULT_SCRATCH_MIB, _coverage_batches, _adjust_gene, _residual_order, is_expressed
from .models import Model


def _gene_blocks(tiles, manifest, bins, order, groups):
    """按输入基因次序拼齐跨块的行，保持排序后矩阵的内存布局。"""
    samples = pd.Index(manifest['sample'].tolist())
    block = next(tiles)
    offset = 0
    for gene, ids in groups.items():
        n = len(ids)
        values = np.empty((n, len(manifest)), order=order)
        pos = 0
        while pos < n:
            if offset == len(block):
                block = next(tiles)
                offset = 0
            length = min(n - pos, len(block) - offset)
            values[pos:pos + length] = block[offset:offset + length]
            offset += length
            pos += length
        assert not np.isnan(values).any()
        values += 8
        np.log2(values, out=values)
        yield gene, pd.DataFrame(values, index=bins.index[ids], columns=samples)


def _project(frame, config, writer):
    if not is_expressed(frame, config.input.min_samples_expressed):
        return
    params = config.model
    model = Model(params.use_fpca, params.fpca.x_values, params.fpca.basis)
    model.fit(frame, params.var_explained_max, params.n_pcs_max)
    if model.model is not None:
        writer(model.transform(frame))


def paired_phenotypes(project: Path, config, manifest, phenos, outdir: Path, threads=1,
                      scratch_mib=DEFAULT_SCRATCH_MIB):
    """共用覆盖。两种表型在各自的矩阵上判断表达、拟合并投影。"""
    median = float((project / 'info/median_coverage.txt').read_text())
    batches = int((project / 'info/n_batches.txt').read_text())
    with (phenotype_writer(outdir / 'DDP.tsv.gz') as ddp,
          phenotype_writer(outdir / 'rDDP.tsv.gz') as rddp):
        groups = _coverage_batches(project / 'gene_bins', range(batches), manifest, median, threads,
                                   scratch_mib)
        for batch, bins, order, tiles in groups:
            print(f'Processing DDP and rDDP batch {batch}', flush=True)
            genes = bins.groupby('gene_id').indices
            matched = {g for g in genes if g in phenos.groups}
            output_order = _residual_order(order, genes, matched)
            for gene, frame in _gene_blocks(tiles('C'), manifest, bins, order, genes):
                _project(frame, config, ddp)
                if gene in matched:
                    _adjust_gene(frame.to_numpy(), phenos.get_group(gene).to_numpy().T,
                                 strided=order == 'F' and len(bins) > 1)
                if output_order != order:
                    frame = pd.DataFrame(frame.to_numpy().copy('C'), index=frame.index,
                                         columns=frame.columns)
                _project(frame, config, rddp)
