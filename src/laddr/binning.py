"""Get gene feature bins from GTF file

Extract exons from annotation, add noncoding regions, and split into bins for
computing latent features.
"""

from collections import defaultdict
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor
import pyBigWig
from pathlib import Path
from heapq import heappop, heappush
from typing import Iterator, Optional
from bx.intervals.intersection import IntervalTree
import numpy as np
import pandas as pd
from tqdm import tqdm
from .coverage import _sample_paths, _scale, base_covg_from_bigwigs
from ._runs import Cursor, boundaries, read_block, log_columns, window_edges

class AdaptiveBin:
    """Used for the adaptive_covgcorr binning method"""
    __slots__ = ('pos_start', 'pos_end', '_coverage', 'gene_covg', 'left', 'right',
                 'mean_total_covg', 'corr_w_right')

    def __init__(self, pos_start, pos_end, coverage, gene_covg, left=None, *, mean=None):
        """
        Start and end are BED-style 0-based, e.g. for the first base of the
        genome, start=0, end=1. `gene_covg` is the sum of coverage across all
        bases in the gene for each sample, used for normalization.
        """
        self.pos_start = pos_start
        self.pos_end = pos_end
        self._coverage = coverage
        self.gene_covg = gene_covg
        self.left = left
        if left is not None:
            left.right = self
        self.right = None
        self.mean_total_covg = np.mean(coverage) if mean is None else mean
        self.corr_w_right = None

    @property
    def coverage(self):
        # Initial bins share the input matrix. Only merged bins own a vector.
        values = self._coverage
        return values[self.pos_start] if isinstance(values, np.ndarray) and values.ndim == 2 else values

    @coverage.setter
    def coverage(self, values):
        self._coverage = values

    def norm_coverage(self):
        return np.log2(self.coverage / self.gene_covg + 1)

    def get_corr_w_right(self):
        if self.right is not None:
            # The inputs are exactly two real, unweighted rows. Keep
            # NumPy's 2x2 product and both ordered divisions, including
            # NaN for a constant row, without constructing weight metadata.
            pair = np.asarray([self.norm_coverage(), self.right.norm_coverage()], dtype=float)
            pair -= pair.sum(axis=1, keepdims=True) / pair.shape[1]
            covariance = np.dot(pair, pair.T)
            covariance *= np.true_divide(1, pair.shape[1] - 1)
            sd = np.sqrt(covariance.diagonal())
            r = covariance[0, 1] / sd[0] / sd[1]
            self.corr_w_right = min(max(r, -1.), 1.)
        else:
            self.corr_w_right = 0

    def merge_with_right(self):
        self.pos_end = self.right.pos_end
        right = self.right
        a, b = self.coverage, right.coverage
        # NumPy promotes integer reductions, but floating coverage retains
        # its dtype and needs only one addition per sample.
        self._coverage = a + b if isinstance(a, np.ndarray) and a.dtype.kind == 'f' else np.sum([a, b], axis=0)
        self.right = right.right
        if self.right is not None:
            self.right.left = self
        self.mean_total_covg = self._coverage.mean()
        if self.corr_w_right is not None:
            self.get_corr_w_right()

    def __lt__(self, other):
        return self.mean_total_covg < other.mean_total_covg


def _correlation_heap(start):
    """Center adjacent rows once, retaining the original ordered 2x2 products."""
    q = []
    limit = max(2, 131072 // max(1, len(start.gene_covg)))
    current = start
    while True:
        nodes = [current]
        while current.right is not None and len(nodes) < limit:
            current = current.right
            nodes.append(current)
        if len(nodes) > 1:
            data = np.empty((len(nodes), len(start.gene_covg)))
            for i, node in enumerate(nodes):
                data[i] = node.norm_coverage()
            data -= data.mean(axis=1, keepdims=True)
            cov = np.empty((len(nodes) - 1, 2, 2))
            for i, out in enumerate(cov):
                pair = data[i:i+2]
                np.dot(pair, pair.T, out=out)
            cov *= np.true_divide(1, data.shape[1] - 1)
            sd = np.sqrt(cov.diagonal(axis1=1, axis2=2))
            corr = np.clip(cov[:, 0, 1] / sd[:, 0] / sd[:, 1], -1., 1.)
            for node, r in zip(nodes, corr):
                node.corr_w_right = r
                heappush(q, (-r, node))
        # The final row of this chunk is the first row in the next pair.
        if current.right is None:
            current.corr_w_right = 0
            heappush(q, (0, current))
            return q


def get_adaptive_bins_covgcorr(covg: np.ndarray, min_mean_total_covg: float, max_corr: float) -> tuple:
    """Get adaptive bins for a single gene using method "adaptive_covgcorr"
    
    Args:
        covg: Coverage data for the gene, shape (n_bins, n_samples)
        min_mean_total_covg: Minimum allowed mean total coverage per sample for
          a bin
        max_corr: Maximum allowed correlation between normalized coverage of
          adjacent bins

    Returns:
        Tuple of start and end positions of bins
    """
    q = []
    # For normalization, set floor to 1 to avoid division by zero
    gene_covg = np.maximum(np.sum(covg, axis=0), 1)
    means = covg.mean(axis=1) if covg.flags.c_contiguous else [row.mean() for row in covg]
    for i in range(covg.shape[0]):
        left = b if i > 0 else None
        b = AdaptiveBin(i, i + 1, covg, gene_covg, left, mean=means[i])
        if i == 0:
            start = b
        heappush(q, (b.mean_total_covg, b))

    del means
    ## Merge low-coverage bins
    # Positions are dense and immutable. Preserve stale entries and
    # tie-breaking in exactly the original heap insertion/removal order.
    removed = bytearray(covg.shape[0])
    while True:
        lowest_covg_bin = heappop(q)[1]
        if removed[lowest_covg_bin.pos_start]:
            continue
        if lowest_covg_bin.mean_total_covg >= min_mean_total_covg:
            break
        left, right = lowest_covg_bin.left, lowest_covg_bin.right
        if (left is not None) and (right is None or left.mean_total_covg < right.mean_total_covg):
            left.merge_with_right()
        elif right is not None:
            removed[right.pos_start] = 1
            lowest_covg_bin.merge_with_right()
            heappush(q, (lowest_covg_bin.mean_total_covg, lowest_covg_bin))
        else:
            break

    ## Normalize coverage and calculate bin correlations
    q = _correlation_heap(start)

    while True:
        highest_corr_bin = heappop(q)[1]
        if highest_corr_bin.corr_w_right <= max_corr:
            break
        highest_corr_bin.merge_with_right()
        heappush(q, (-highest_corr_bin.corr_w_right, highest_corr_bin))

    starts, ends = [], []
    current = start
    while current is not None:
        starts.append(current.pos_start)
        ends.append(current.pos_end)
        current.left = None
        current = current.right
    return starts, ends

def get_adaptive_bins_covgcorr_batch(
        genes: pd.DataFrame,
        bigwig_paths: list[Path],
        min_mean_total_covg: float,
        max_corr: float
) -> pd.DataFrame:
    """Get adaptive bins for each gene in the annotation using method "adaptive_covgcorr"
    
    Args:
        genes: DataFrame with index 'gene_id' and columns 'seqname',
          'window_start', 'window_end', 'strand'
        bigwig_paths: List of paths to bigWig files to use for coverage data
        min_mean_total_covg: Minimum allowed mean total coverage per sample for
          a bin
        max_corr: Maximum allowed correlation between normalized coverage of
          adjacent bins

    Returns:
        DataFrame with columns 'gene_id', 'seqname', 'start', 'end', 'strand', 'feature'
    """
    def get_adaptive_bins_gene(gene: pd.DataFrame) -> pd.DataFrame:
        seqname, window_start, window_end, strand = gene[['seqname', 'window_start', 'window_end', 'strand']].iloc[0]
        covg = base_covg_from_bigwigs(bigwig_paths, seqname, window_start, window_end, strand=strand)
        starts, ends = get_adaptive_bins_covgcorr(covg, min_mean_total_covg, max_corr)
        bins = pd.DataFrame({
            'seqname': seqname,
            'start': starts,
            'end': ends,
            'strand': strand,
            'feature': 'adaptive',
        })
        bins['start'] = window_start + bins['start']
        bins['end'] = window_start + bins['end']
        assert bins.iloc[0].start == window_start 
        assert bins.iloc[-1].end == window_end
        assert bins.start.unique().shape[0] == bins.shape[0]
        return bins
    
    # Add tqdm progress indicator for gene processing
    gene_groups = list(genes.groupby('gene_id'))
    all_bins = []
    
    for gene_id, gene_data in tqdm(gene_groups, desc="Processing genes"):
        bins = get_adaptive_bins_gene(gene_data)
        bins['gene_id'] = gene_id
        all_bins.append(bins)
    
    if all_bins:
        bins = pd.concat(all_bins, ignore_index=True)
    else:
        bins = pd.DataFrame(columns=['gene_id', 'seqname', 'start', 'end', 'strand', 'feature'])
    
    return bins

@contextmanager
def _open_tracks(paths, median_coverage=None, threads=1):
    # Only the selected sample columns are open during adaptive binning.
    with ExitStack() as stack:
        tracks = []
        for sample in _sample_paths(paths):
            handles = {s: stack.enter_context(pyBigWig.open(str(p))) for s, p in sample.items()}
            scale = _scale(handles, median_coverage)
            tracks.append({s: (bw, scale, bw.chroms(), sample[s]) for s, bw in handles.items()})
        # Close the pool before its handles. Results are always read in
        # manifest order, including after sample_table.sample().
        mapper = map if threads == 1 else stack.enter_context(ThreadPoolExecutor(threads)).map
        yield tracks, mapper


def _base_variance(tracks, gene, covg_diff, pseudocount, *, calibrate=False):
    chrom, start, end = str(gene.seqname), int(gene.window_start), int(gene.window_end)
    samples, mapper = tracks
    name = chrom.encode()
    # Group sequential reads on a single core too. Keep the existing
    # bound on total prefetched blocks across open tracks.
    blocks = max(1, min(8, 512 // len(samples)))

    def open_cursor(sample):
        bw, scale, chroms, path = sample[None if None in sample else gene.strand]
        if chrom not in chroms:
            raise ValueError(f"Chromosome '{chrom}' not found in bigWig file {path}.\n"
                             f"Available chromosomes: {list(chroms)}")
        if start < 0 or end > chroms[chrom] or end <= start:
            raise RuntimeError("Invalid interval bounds!")
        return Cursor(bw, name, start, end, blocks), scale

    sources = list(mapper(open_cursor, samples))

    # Preserve both the position of each zero and the original reduction
    # order. Calibration counts bins on unscaled coverage, even when the
    # initial threshold comes from depth-normalized coverage.
    count = 2 if calibrate else 1
    width = min(end - start, max(1, 2**19 // len(sources)))
    # At most one full-resolution run per base per track, plus lookahead.
    # Bounds and row slots are relative to this block, at most 2**19 bases.
    capacity = (width + 1) * len(sources)
    bounds = np.empty((capacity, 2), dtype=np.int32)
    values = np.empty((count, capacity))
    offsets = np.empty(len(sources) + 1, dtype=np.int64)
    variance = np.zeros((count, end - start))
    data = np.empty((width, len(sources)))
    slots = np.empty(width, dtype=np.int32)
    positions = np.empty_like(slots)
    base = np.log2(pseudocount)
    for left in range(start, end, width):
        right = min(left + width, end)
        stop = right + int(covg_diff and right < end)
        size = right - left
        n = read_block(sources, left, right, stop, bounds, values, offsets)
        for k in range(count):
            x = values[k, :n]
            x += pseudocount
            np.log2(x, out=x)
            if covg_diff:
                slots[:size].fill(-1)
            used = log_columns(bounds, x, offsets, data[:size], slots, positions,
                               covg_diff, right == end, base)
            dest = variance[k, left-start:right-start]
            # This workspace is fully rewritten at the next call. Preserve
            # NumPy's two-pass FP64 variance without a second dense array.
            rows = data[:used if covg_diff else size]
            rows -= rows.mean(axis=1, keepdims=True)
            np.multiply(rows, rows, out=rows)
            dest[positions[:used] if covg_diff else slice(None)] = rows.mean(axis=1)
    return variance if calibrate else variance[0]


def estimate_var_sum_per_gene(
        genes: pd.DataFrame,
        bigwig_paths: list[Path],
        median_coverage: Optional[float] = None,
        covg_diff: bool = False,
        pseudocount: float = 8
) -> float:
    """Use a subsample of genes to estimate mean sum of variance across a gene

    This uses either the variance of log-coverage, or the variance of the diff
    in log-coverage between adjacent positions. By dividing this by the desired
    number of bins per gene, we can estimate the cumulative variance threshold
    per bin that produces the desired number of bins on average.
    
    Args:
        genes: DataFrame with index 'gene_id' and columns 'seqname',
          'window_start', 'window_end', 'strand',
        bigwig_paths: List of paths to bigWig files to use for coverage data
        median_coverage: Median of sumData across all samples. If provided,
          coverage values will be scaled by sumData/median_coverage to normalize
          for sequencing depth. If None, no scaling is applied.
        covg_diff: If True, use the difference in coverage between adjacent bins
        pseudocount: Pseudocount to add to coverage values (mean coverage per
          bp for each bin)

    Returns:
        Mean sum of variance per bin across all genes
    """
    total = 0
    with _open_tracks(bigwig_paths, median_coverage) as tracks:
        for gene in tqdm(genes.itertuples(index=False), total=len(genes), desc="Calculating variance per gene"):
            total += np.sum(_base_variance(tracks, gene, covg_diff, pseudocount))
    return total / genes.shape[0]

def variance_threshold(
        genes: pd.DataFrame,
        bigwig_paths: list[Path],
        bins_per_gene: int,
        median_coverage: Optional[float] = None,
        covg_diff: bool = False,
        pseudocount: float = 8,
        threads: int = 1,
) -> float:
    """Estimate the variance threshold needed per bin

    Due to spikes in variance, especially for diff of log-coverage, a basic
    threshold calculation based on total cumulative variance per gene and
    desired number of bins per gene will produce too few bins. This function
    calculates an initial threshold, calculates bins on the sample of genes, and
    then calibrates the threshold based on the actual number of bins produced.

    Args:
        genes: DataFrame with index 'gene_id' and columns 'seqname',
          'window_start', 'window_end', 'strand',
        bigwig_paths: List of paths to bigWig files to use for coverage data
        bins_per_gene: Desired number of bins per gene on average
        median_coverage: Median of sumData across all samples. If provided,
          coverage values will be scaled by sumData/median_coverage to normalize
          for sequencing depth. If None, no scaling is applied.
        covg_diff: If True, use the difference in coverage between adjacent bins
        pseudocount: Pseudocount to add to coverage values (mean coverage per
          bp for each bin)

    Returns:
        Calibrated variance threshold per bin
    """
    n_genes = min(128, genes.shape[0])
    sub_genes = genes.sample(n_genes, random_state=603)
    raw = []
    total = 0
    with _open_tracks(bigwig_paths, median_coverage, threads) as tracks:
        for gene in tqdm(sub_genes.itertuples(index=False), total=n_genes, desc="Calculating variance per gene"):
            scaled, unscaled = _base_variance(tracks, gene, covg_diff, pseudocount, calibrate=True)
            total += np.sum(scaled)
            # One bit per position plus nonzero values. Restore all zeros
            # before the threshold scan, including when the threshold is 0.
            keep = unscaled.view(np.uint64) != 0
            raw.append((len(unscaled), np.packbits(keep), unscaled[keep]))
    initial_threshold = (total / n_genes) / bins_per_gene
    print(f'Initial threshold: {initial_threshold}')
    bin_count = 0
    for length, mask, nonzero in raw:
        variance = np.zeros(length)
        variance[np.unpackbits(mask, count=length).view(bool)] = nonzero
        bin_count += boundaries(variance, initial_threshold, count_only=True)
    actual_bins_per_gene = bin_count / n_genes
    new_threshold = initial_threshold * actual_bins_per_gene / bins_per_gene
    print(f'Adjusted threshold: {new_threshold}')
    return new_threshold

def get_adaptive_bins_var_batch(
        genes: pd.DataFrame,
        bigwig_paths: list[Path],
        var_per_bin: float,
        covg_diff: bool = False,
        pseudocount: float = 8
) -> pd.DataFrame:
    """Get adaptive bins for all genes based on coverage variance
    
    Args:
        genes: DataFrame with index 'gene_id' and columns 'seqname',
          'window_start', 'window_end', 'strand',
        bigwig_paths: List of paths to bigWig files to use for coverage data
        var_per_bin: Approximate sum of per-bp variance of log-coverage across
          samples for each bin
        covg_diff: If True, use the difference in coverage between adjacent bins
        pseudocount: Pseudocount to add to coverage values (mean coverage per
          bp for each bin)

    Returns:
        DataFrame with columns 'gene_id', 'seqname', 'start', 'end', 'strand', 'feature'
    """
    with _open_tracks(bigwig_paths) as tracks:
        if 'gene_id' in genes.columns:
            genes = genes.set_index('gene_id')
        genes = genes.groupby('gene_id').head(1).sort_index()
        cuts = _variance_cuts(genes, tracks, var_per_bin, covg_diff, pseudocount)
        return _variance_bins(genes, cuts)


def _variance_cuts(genes, tracks, var_per_bin, covg_diff, pseudocount=8):
    """Share decoded windows only during binning, never during calibration."""
    keys = 'seqname' if None in tracks[0][0] else ['seqname', 'strand']
    cuts = {}
    for _, group in genes.groupby(keys, sort=False, observed=True, dropna=False):
        group = group.sort_values(['window_start', 'window_end'])
        coords = np.ascontiguousarray(group[['window_start', 'window_end']], dtype=np.int64)
        if np.any(coords[:, 1] <= coords[:, 0]):
            raise RuntimeError("Invalid interval bounds!")
        rows = list(group.itertuples())
        for i, j, stop in window_edges(coords, 65536, 1048576):
            region = rows[i]._replace(window_end=stop)
            variance = _base_variance(tracks, region, covg_diff, pseudocount)
            # The last difference of a subregion may point outside that gene.
            # boundaries scans only variance[:-1] and resets at each gene.
            for gene in rows[i:j]:
                a = gene.window_start - region.window_start
                b = gene.window_end - region.window_start
                cuts[gene.Index] = boundaries(variance[a:b], var_per_bin) + gene.window_start
            del variance
    return cuts


def _variance_bins(genes, cuts):
    if genes.empty:
        return pd.DataFrame(columns=['gene_id', 'seqname', 'start', 'end', 'strand', 'feature'])
    edges = [cuts[g] for g in genes.index]
    idx = np.repeat(np.arange(len(genes)), [len(v) - 1 for v in edges])
    return pd.DataFrame({
        'seqname': genes.seqname.to_numpy()[idx],
        'start': np.concatenate([v[:-1] for v in edges]),
        'end': np.concatenate([v[1:] for v in edges]),
        'strand': genes.strand.to_numpy()[idx],
        'feature': 'adaptive',
        'gene_id': genes.index.to_numpy()[idx],
    })

def add_noncoding_regions(anno: pd.DataFrame, gene: pd.DataFrame) -> pd.DataFrame:
    """Add noncoding regions to the annotations for one gene
    
    Inserts an intron between each pair of consecutive exons, and adds up to 1kb
    upstream and downstream regions.

    Args:
        anno: DataFrame with columns 'seqname', 'start', 'end', 'strand',
          and 'feature'. Each row represents an exonic region.
        gene: DataFrame with one row and columns 'seqname', 'window_start',
          'window_end', 'strand'. Start and end give the range to be binned, which includes
          the upstream and downstream regions.

    Returns:
        DataFrame that is the input DataFrame with additional rows for noncoding
        regions
    """
    seqname, window_start, window_end, strand = gene[['seqname', 'window_start', 'window_end', 'strand']]
    assert strand in {'+', '-'}
    assert anno.start.unique().shape[0] == anno.shape[0]
    assert (anno.feature == 'exon').all()
    exon_start = anno['start'].to_numpy()
    exon_end = anno['end'].to_numpy()
    gaps = exon_start[1:] > exon_end[:-1]
    starts = exon_end[:-1][gaps].tolist()
    ends = exon_start[1:][gaps].tolist()
    features = ['intron'] * len(starts)
    if exon_start[0] > window_start:
        features.insert(0, 'upstream' if strand == '+' else 'downstream')
        starts.insert(0, window_start)
        ends.insert(0, exon_start[0])
    if exon_end[-1] < window_end:
        features.append('downstream' if strand == '+' else 'upstream')
        starts.append(exon_end[-1])
        ends.append(window_end)
    nc = pd.DataFrame({
        'seqname': seqname,
        'start': starts,
        'end': ends,
        'strand': strand,
        'feature': features,
    })
    anno = pd.concat([anno, nc])
    return anno

def split_region_bin_width(region: pd.DataFrame, bin_width_coding: int, bin_width_noncoding: int) -> pd.DataFrame:
    """Split a region into a fixed number of equal-sized bins
    
    Args:
        region: DataFrame with one row representing the region to split. Must
          have columns 'seqname', 'start', 'end', 'strand', 'feature'.
        bin_width_coding: Width of bins for coding regions (feature == 'exon')
        bin_width_noncoding: Width of bins for noncoding regions (feature !=
          'exon')

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature'
    """
    assert region.shape[0] == 1
    reg = list(region.itertuples(index=False))[0]
    bin_width = bin_width_coding if reg.feature == 'exon' else bin_width_noncoding
    starts = np.arange(reg.start, reg.end, bin_width)
    ends = starts + bin_width
    ends[-1] = reg.end
    bins = pd.DataFrame({
        'seqname': reg.seqname,
        'start': starts,
        'end': ends,
        'strand': reg.strand,
        'feature': reg.feature,
    })
    assert bins.iloc[0].start == reg.start
    assert bins.iloc[-1].end == reg.end
    assert bins.start.unique().shape[0] == bins.shape[0]
    return bins

def split_region_n_bins(region: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    """Split a region into a fixed number of equal-sized bins

    Args:
        region: DataFrame with one row representing the region to split
        n_bins: Number of bins to split the region into

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature'
    """
    assert region.shape[0] == 1
    reg = list(region.itertuples(index=False))[0]
    if reg.end - reg.start < n_bins:
        # If too small to split, do one bin per base and return fewer than n_bins bins
        starts = np.arange(reg.start, reg.end)
        bins = pd.DataFrame({
            'seqname': reg.seqname,
            'start': starts,
            'end': starts + 1,
            'strand': reg.strand,
            'feature': reg.feature,
        })
    else:
        posns = np.linspace(reg.start, reg.end, n_bins + 1, dtype=int)
        bins = pd.DataFrame({
            'seqname': reg.seqname,
            'start': posns[:-1],
            'end': posns[1:],
            'strand': reg.strand,
            'feature': reg.feature,
        })
    assert bins.iloc[0].start == reg.start
    assert bins.iloc[-1].end == reg.end
    assert bins.start.unique().shape[0] == bins.shape[0]
    return bins

def split_regions_bin_width(anno: pd.DataFrame, bin_width_coding: int, bin_width_noncoding: int) -> pd.DataFrame:
    """Split each region into bins of a certain width
    
    Args:
        anno: DataFrame with columns 'gene_id', 'seqname', 'start', 'end',
          'strand', and 'feature'.
        bin_width_coding: Width of bins for coding regions (feature == 'exon')
        bin_width_noncoding: Width of bins for noncoding regions (feature !=
          'exon')

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature'
    """
    ordered = _ordered_regions(anno)
    widths = np.where(ordered['feature'] == 'exon', bin_width_coding, bin_width_noncoding)
    starts, ends = ordered['start'].to_numpy(), ordered['end'].to_numpy()
    counts = (ends - starts + widths - 1) // widths
    idx = np.repeat(np.arange(len(ordered)), counts)
    within = np.arange(len(idx)) - (counts.cumsum() - counts)[idx]
    begin = starts[idx] + within * widths[idx]
    finish = np.minimum(begin + widths[idx], ends[idx])
    return _expanded_regions(ordered, idx, begin, finish)


def split_regions_n_bins(anno: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    """Split each region into a fixed number of equal-sized bins
    
    Args:
        anno: DataFrame with columns 'gene_id', 'seqname', 'start', 'end',
          'strand', and 'feature'.
        n_bins: Number of bins to split each region into

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature'
    """
    ordered = _ordered_regions(anno)
    lengths = ordered['end'].to_numpy() - ordered['start'].to_numpy()
    return _equal_bins(ordered, np.minimum(lengths, n_bins))


def split_large_bins(anno: pd.DataFrame, max_bin_width: int) -> pd.DataFrame:
    """Split large bins into smaller bins
    
    Args:
        anno: DataFrame representing the bins to split. Must have columns
          'seqname', 'start', 'end', 'strand', 'feature'.
        max_bin_width: Maximum allowed width for a bin

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature'
    """
    ordered = _ordered_regions(anno)
    lengths = ordered['end'].to_numpy() - ordered['start'].to_numpy()
    return _equal_bins(ordered, (lengths + max_bin_width - 1) // max_bin_width)


def _ordered_regions(anno):
    # Match the old sorted groupby, including its one-row-per-key invariant.
    assert not anno.duplicated(['gene_id', 'start']).any()
    return anno.sort_values(['gene_id', 'start'])


def _expanded_regions(ordered, idx, starts, ends):
    bins = ordered[['gene_id', 'seqname', 'start', 'end', 'strand', 'feature']].iloc[idx]
    bins.index = pd.RangeIndex(len(bins))
    bins['start'], bins['end'] = starts, ends
    return bins


def _equal_bins(ordered, counts):
    # Keep integer linspace rounding for uneven splits. Short regions that
    # receive exactly one bin per base have integral endpoints.
    starts = ordered['start'].to_numpy()
    ends = ordered['end'].to_numpy()
    idx = np.repeat(np.arange(len(ordered)), counts)
    out_start, out_end = starts[idx], ends[idx]
    offsets = counts.cumsum() - counts
    for i in np.flatnonzero(counts > 1):
        pos = np.linspace(starts[i], ends[i], counts[i] + 1, dtype=int)
        part = slice(offsets[i], offsets[i] + counts[i])
        out_start[part], out_end[part] = pos[:-1], pos[1:]
    return _expanded_regions(ordered, idx, out_start, out_end)


def bins_overlap_exons(bins: pd.DataFrame, exons: pd.DataFrame) -> Iterator[bool]:
    """Check if each bin overlaps with an exon of another gene
    
    Args:
        bins: DataFrame with columns 'seqname', 'start', 'end', 'strand',
          'feature', and 'gene_id'.
        exons: DataFrame with columns 'gene_id', 'seqname', 'start', and 'end'.

    Returns:
        Iterator of booleans indicating whether each bin overlaps with an exon
        of another gene
    """
    yield from _overlaps(bins, _index_exons(exons))


def _index_exons(exons):
    trees = defaultdict(IntervalTree)
    for exon in exons.itertuples(index=False):
        trees[exon.seqname].add(exon.start, exon.end, exon.gene_id)
    return trees


def _overlaps(bins, trees):
    for row in bins.itertuples(index=False):
        yield any(gene != row.gene_id for gene in trees[row.seqname].find(row.start, row.end))


def remove_bins_overlapping_exon(bins: pd.DataFrame, exons: pd.DataFrame) -> pd.DataFrame:
    """Remove bins that overlap with an exon of another gene
    
    Args:
        bins: DataFrame with columns 'seqname', 'start', 'end', 'strand',
          'feature', and 'gene_id'.
        exons: DataFrame with columns 'gene_id', 'seqname', 'start', and 'end'.

    Returns:
        DataFrame of filtered bins
    """
    return _remove_overlaps(bins, _index_exons(exons))


def _remove_overlaps(bins, trees):
    overlap = np.fromiter(_overlaps(bins, trees), dtype=bool, count=len(bins))
    removed = int(overlap.sum())
    percentage = 100 * removed / len(overlap)
    print(f'Removed {removed} bins ({percentage:.6}%) that overlapped with an exon of another gene')
    return bins.loc[~overlap, :].copy()


def name_bins_with_gene_coords(bins: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Name bins with gene-relative coordinates
    
    Args:
        bins: DataFrame with columns 'seqname', 'start', 'end', 'strand',
          'feature', and 'gene_id'.
        genes: DataFrame with columns 'gene_id', 'seqname', 'window_start',
          'window_end', 'strand', and 'batch'.

    Returns:
        DataFrame with one row per bin, with columns 'seqname', 'start', 'end',
        'strand', 'feature', 'gene_id', and 'name'.
    """
    assert bins['gene_id'].nunique() == 1
    # assert 'exon' in bins['feature'].values
    gene_id = bins['gene_id'].iloc[0]
    tss = genes.at[gene_id, 'tss']
    # Using strand to orient correctly, define gene start as the start of the first exon
    if bins.iloc[0].strand == '+':
        starts = bins['start'] - tss
        ends = bins['end'] - tss
    else:
        starts = tss - bins['end']
        ends = tss - bins['start']
    bins['name'] = bins['gene_id'] + '_' + starts.astype(str) + '_' + ends.astype(str)
    return bins

def save_bed(bins: pd.DataFrame, chromosomes: list, genes: pd.DataFrame, outfile: Path):
    """Prepare BED format for a batch of bins
    
    Args:
        bins: DataFrame with columns 'seqname', 'start', 'end', 'strand',
          'feature', and 'gene_id'.
        chromosomes: List of chromosome names
        genes: DataFrame with columns 'gene_id', 'seqname', 'window_start',
          'window_end', 'strand', and 'batch'.
        outfile: Path to save the BED file
    """
    # Match the gene order of groupby.apply before the stable genomic sort.
    bins = bins.sort_values('gene_id', kind='stable')
    tss = genes.loc[bins['gene_id'], 'tss'].to_numpy()
    # The reference uses the first row, even when fixed-width exon
    # records have no strand. groupby.first() would skip a missing value.
    first = bins.drop_duplicates('gene_id').set_index('gene_id')['strand']
    plus = bins['gene_id'].map(first.eq('+')).to_numpy()
    a, b = bins['start'].to_numpy(), bins['end'].to_numpy()
    starts = np.where(plus, a - tss, tss - b)
    ends = np.where(plus, b - tss, tss - a)
    bins['name'] = [f'{g}_{x}_{y}' for g, x, y in zip(bins['gene_id'], starts, ends)]
    bins = bins[['seqname', 'start', 'end', 'name', 'feature', 'strand']]
    bins['seqname'] = pd.Categorical(bins['seqname'], categories=chromosomes, ordered=True)
    bins = bins.sort_values(by=['seqname', 'start'])
    compression = {'method': 'gzip', 'compresslevel': 1} if str(outfile).endswith('.gz') else 'infer'
    bins.to_csv(outfile, sep='\t', index=False, header=False, compression=compression)

def adaptive_binning(
    gene_file: Path,
    exon_file: Path,
    outdir: Path,
    bigwig_paths: list[Path],
    batch: Optional[int] = None,
    binning_method: str = 'adaptive_diffvar',
    var_threshold: Optional[float] = None,
    min_mean_total_covg: Optional[float] = None,
    max_corr: Optional[float] = None,
    max_bin_width: Optional[int] = None,
    threads: int = 1,
):
    """Adaptive binning based on RNA-seq coverage patterns

    Writes a BED file to `outdir`/`batch_id`.bed.gz for one or more batches.
    
    Args:
        gene_file: Path to a tab-delimited file with columns 'gene_id',
          'seqname', 'window_start', 'window_end', 'strand', and 'batch'.
        exon_file: Path to a tab-delimited file with columns 'gene_id',
          'seqname', 'start', and 'end'. Additional columns are ignored.
        outdir: Directory to save output BED files
        batch: Batch number to run, or None to run all batches
        bigwig_paths: List of paths to bigWig files
        binning_method: Either 'adaptive_covgcorr', 'adaptive_covgvar', or
          'adaptive_diffvar'
        var_threshold: For 'adaptive_covgvar' or 'adaptive_diffvar', the
          variance threshold for determining bin boundaries, computed to produce
          an approximate desired number of bins per gene.
        min_mean_total_covg: For 'adaptive_covgcorr', minimum allowed mean total
          coverage per sample for a bin.
        max_corr: For 'adaptive_covgcorr', maximum allowed correlation between
          normalized coverage of adjacent bins.
        max_bin_width: Maximum allowed width for a bin
    """
    genes = pd.read_csv(gene_file, sep='\t', index_col=0, dtype={'seqname': str})
    exons = pd.read_csv(exon_file, sep='\t', dtype={'seqname': str})
    chromosomes = list(exons['seqname'].unique())

    if binning_method in {'adaptive_covgvar', 'adaptive_diffvar'}:
        assert var_threshold is not None

    outdir.mkdir(exist_ok=True)
    batches = sorted(genes['batch'].unique()) if batch is None else [batch]
    grouped = genes.groupby('batch')
    trees = _index_exons(exons)
    with ExitStack() as stack:
        if binning_method in {'adaptive_covgvar', 'adaptive_diffvar'}:
            tracks = stack.enter_context(_open_tracks(bigwig_paths, threads=threads))
        for pos, batch_id in enumerate(batches):
            batch_genes = grouped.get_group(batch_id).sort_index()
            if binning_method == 'adaptive_covgcorr':
                assert min_mean_total_covg is not None
                assert max_corr is not None
                batch_bins = get_adaptive_bins_covgcorr_batch(batch_genes, bigwig_paths, min_mean_total_covg, max_corr)
            elif binning_method in {'adaptive_covgvar', 'adaptive_diffvar'}:
                # Bound the lifetime of the cut arrays. Output batches, exon
                # exclusions and gene-local coordinates are unchanged.
                if pos % 32 == 0:
                    nearby = genes[genes.batch.isin(batches[pos:pos+32])]
                    cuts = _variance_cuts(nearby, tracks, var_threshold,
                                          binning_method == 'adaptive_diffvar')
                batch_bins = _variance_bins(batch_genes, cuts)
            else:
                raise ValueError(f'Invalid binning method: {binning_method}. Expected one of: adaptive_covgcorr, adaptive_covgvar, adaptive_diffvar')
            if max_bin_width is not None:
                batch_bins = split_large_bins(batch_bins, max_bin_width)
            batch_bins = _remove_overlaps(batch_bins, trees)
            outfile = outdir / f'batch_{batch_id}.bed.gz'
            save_bed(batch_bins, chromosomes, batch_genes, outfile)
            print(f'Saved batch {batch_id} to {outfile}')


def fixed_binning(
    gene_file: Path,
    exon_file: Path,
    outdir: Path,
    batch: Optional[int] = None,
    binning_method: Optional[str] = 'fixed_width',
    max_bin_width: Optional[int] = None,
    bin_width_coding: Optional[int] = None,
    bin_width_noncoding: Optional[int] = None,
    n_bins_per_region: Optional[int] = None,
):
    """Binning based on annotated regions

    Writes a BED file to `outdir`/`batch_id`.bed.gz for one or more batches.
    
    Args:
        gene_file: Path to a tab-delimited file with columns 'gene_id', 'seqname',
          'window_start', 'window_end', 'strand', and 'batch'.
        exon_file: Path to a tab-delimited file with columns 'gene_id', 'seqname',
          'start', and 'end'. Additional columns are ignored.
        outdir: Directory to save output BED files
        batch: Batch number to run, or None to run all batches
        binning_method: Either 'fixed_width' or 'fixed_count'
        max_bin_width: Maximum allowed width for a bin
        bin_width_coding: For 'fixed_width', width of bins for coding (exonic)
          regions of the genes.
        bin_width_noncoding: For 'fixed_width', width of bins for noncoding
          (non-exonic) regions of the genes.
        n_bins_per_region: For 'fixed_count', number of bins to create per
          region.
    """
    genes = pd.read_csv(gene_file, sep='\t', index_col=0, dtype={'seqname': str})
    exons = pd.read_csv(exon_file, sep='\t', dtype={'seqname': str})
    chromosomes = list(exons['seqname'].unique())

    exons['feature'] = 'exon'
    exons['batch'] = exons['gene_id'].map(genes['batch'])
    exons_grp = exons.groupby('batch')
    trees = _index_exons(exons)

    outdir.mkdir(exist_ok=True)
    genes_removed = 0
    batches = range(genes['batch'].nunique()) if batch is None else [batch]
    for batch_id in batches:
        batch_genes = genes.groupby('batch').get_group(batch_id)
        batch_exons = exons_grp.get_group(batch_id)
        # For each gene, add introns, upstream, and downstream regions:
        batch_exons = batch_exons.groupby('gene_id').apply(
            lambda x: add_noncoding_regions(x, batch_genes.loc[x.name]),
            include_groups=False
        )
        batch_exons = batch_exons.reset_index(level='gene_id')
        batch_exons = batch_exons.sort_values(by=['gene_id', 'start'])
        if binning_method == 'fixed_width':
            assert bin_width_coding is not None
            assert bin_width_noncoding is not None
            batch_bins = split_regions_bin_width(batch_exons, bin_width_coding, bin_width_noncoding)
        else:
            assert n_bins_per_region is not None
            batch_bins = split_regions_n_bins(batch_exons, n_bins_per_region)
        if max_bin_width is not None:
            batch_bins = split_large_bins(batch_bins, max_bin_width)
        batch_bins = _remove_overlaps(batch_bins, trees)

        # Remove any genes with no exon regions remaining:
        n_genes_before = batch_bins['gene_id'].nunique()
        batch_bins = batch_bins.groupby('gene_id').filter(lambda x: 'exon' in x['feature'].values)
        genes_removed += n_genes_before - batch_bins['gene_id'].nunique()
        outfile = outdir / f'batch_{batch_id}.bed.gz'
        save_bed(batch_bins, chromosomes, batch_genes, outfile)
        print(f'Saved batch {batch_id} to {outfile}')
    if genes_removed > 0:
        print(f'Removed {genes_removed} genes with no unique exonic regions')
