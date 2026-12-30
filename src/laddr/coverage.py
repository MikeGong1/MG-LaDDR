from collections import deque
from contextlib import ExitStack, contextmanager
from functools import cached_property, partial
from itertools import islice
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile, NamedTemporaryFile
from ._runs import Intervals, bin_means, window_edges
import numpy as np
import pandas as pd
from pathlib import Path
import pyBigWig
from typing import Iterator, Optional, Sequence, Tuple
from tqdm import tqdm
from pandas.core import nanops
from pandas.core.groupby import DataFrameGroupBy

class CoverageData:
    def __init__(self, norm_covg_dirs: list, batch_id: int, min_samples_expressed: float = 0.5,
                 *, stream: bool = False):
        """Load normalized coverage data for one batch

        Args:
            norm_covg_dirs: List of directories containing normalized coverage
              data, e.g. to train models on multiple datasets. To load a single
              dataset, pass a list with one directory.
            batch_id: ID of the batch to load.
            min_samples_expressed: Minimum proportion of samples that must have
              non-zero coverage for a gene to include it in the output.
        """
        # The public in-memory frame stays writable. Model stages only
        # read it and can load one contiguous gene at a time.
        self.samples = []
        for d in norm_covg_dirs:
            with open(d / 'samples.txt') as f:
                self.samples.extend([l.strip() for l in f])
        if len(norm_covg_dirs) > 1:
            # Make sample IDs unique for concatenation, and ID won't be saved in the models anyway.
            self.samples = [f'S{i + 1}' for i in range(len(self.samples))]
        self._parts = None
        self._columns = pd.Index(self.samples)
        if stream:
            self._parts, self.bins = self._load_parts(norm_covg_dirs, batch_id, 'r')
        else:
            self.coverage, self.bins = self.load_coverage(norm_covg_dirs, batch_id)
        self._groups = self.bins.groupby('gene_id').indices
        self.genes = list(self._groups)
        self.min_samples_expressed = min_samples_expressed

    def load_coverage(self, norm_covg_dirs: list, batch_id: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load normalized coverage data for one batch
        
        Args:
            norm_covg_dirs: List of directories containing normalized coverage
              data.
            batch_id: ID of the batch to load.

        Returns:
            Tuple of coverage DataFrame and bins DataFrame.
        """
        parts, bins = self._load_parts(norm_covg_dirs, batch_id, None)
        return self._frame(parts, bins.index), bins

    def _load_parts(self, dirs, batch_id, mode):
        parts = [np.load(d / f'batch_{batch_id}.npy', mmap_mode=mode) for d in dirs]
        bins = pd.read_csv(dirs[0] / f'batch_{batch_id}.bins.tsv.gz', sep='\t', index_col=[0, 1])
        assert all(part.shape[0] == len(bins) for part in parts)
        assert sum(part.shape[1] for part in parts) == len(self.samples)
        return parts, bins

    def _frame(self, parts, index):
        values = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        return pd.DataFrame(values, index=index, columns=self._columns.copy())

    @cached_property
    def coverage(self):
        return self._frame(self._parts, self.bins.index)

    @staticmethod
    def _gene_rows(source, idx, file):
        if idx[-1] - idx[0] != len(idx) - 1:
            # Fancy indexing always produces C order. A column-major NPY
            # needs column-major groups to keep PCA centering reproducible.
            return source[idx] if source.flags.c_contiguous else np.asfortranarray(source[idx])
        if not source.flags.c_contiguous:
            return source[idx[0]:idx[-1] + 1]
        # Each C-order gene is a single contiguous span.
        width = source.shape[1]
        arr = np.empty((len(idx), width), dtype=source.dtype)
        file.seek(int(source.offset + idx[0] * source.strides[0]))
        if file.readinto(arr) != arr.nbytes:
            raise EOFError("Incomplete coverage array")
        return arr

    def by_gene(self) -> Iterator[Tuple[str, pd.DataFrame]]:
        """Iterate over coverage data for each gene
        
        Genes with too few samples having non-zero coverage are skipped.
        
        Yields:
            Tuple of gene ID and coverage DataFrame for the gene
        """
        groups = self._stream_groups() if self._parts is not None else self.coverage.groupby('gene_id')
        for gene_id, df in groups:
            if is_expressed(df, self.min_samples_expressed):
                yield str(gene_id), df

    def _stream_groups(self):
        # Concatenate only the current gene, in dataset/sample order.
        # Reuse the C-order file handles for one traversal. Bound GPFS
        # buffering independently of its multi-MiB filesystem block size.
        with ExitStack() as stack:
            files = [(src, stack.enter_context(open(src.filename, 'rb', buffering=65536))
                      if src.flags.c_contiguous else None) for src in self._parts]
            for gene_id, idx in self._groups.items():
                yield gene_id, self._frame([self._gene_rows(src, idx, f) for src, f in files],
                                           self.bins.index[idx])


def is_expressed(df, min_samples_expressed):
    # Use the same pandas reduction on the columns-by-bins block. Avoid
    # creating two indexed Series per gene just to count the strict ties.
    gene_total = nanops.nansum(df.to_numpy().T, axis=1)
    n_expressed = np.count_nonzero(gene_total > nanops.nanmin(gene_total))
    return n_expressed >= int(len(gene_total) * min_samples_expressed)


def _is_stranded_manifest(bigwig_manifest: pd.DataFrame) -> bool:
    return {'plus_path', 'minus_path'}.issubset(bigwig_manifest.columns)

def _path_for_strand(row: pd.Series, strand: str) -> Path:
    if strand == '+':
        return Path(row['plus_path'])
    if strand == '-':
        return Path(row['minus_path'])
    raise ValueError(f"Invalid strand: {strand}. Expected '+' or '-'")

def _bigwig_sum_data(path: Path) -> float:
    with pyBigWig.open(str(path)) as bw:
        return bw.header()['sumData']

def bigwig_sample_depths(bigwig_manifest: pd.DataFrame) -> list[float]:
    """Get sample-level total coverage from bigWig headers"""
    if _is_stranded_manifest(bigwig_manifest):
        return [
            _bigwig_sum_data(Path(row['plus_path'])) + _bigwig_sum_data(Path(row['minus_path']))
            for _, row in bigwig_manifest.iterrows()
        ]
    return [_bigwig_sum_data(Path(path)) for path in bigwig_manifest['path']]

def load_bins(binfile: Path) -> pd.DataFrame:
    """Load bin information from a BED file

    The genomic coordinates will be used to extract mean coverage per bin from
    bigWig files. The gene-relative positions encoded in the bin IDs will be
    used for normalization and modeling.

    Args:
        binfile: Path to the BED file containing bin information. The 4th column
          (bin ID) will be parsed, and must contain gene ID, start (relative to
          gene start), and end separated by underscores.

    Returns:
        The DataFrame containing bin information. Rows are bins and are indexed
        by gene_id and pos (of bin center, relative to gene start), and columns
        are chrom, chrom_start, chrom_end, and strand if the BED file includes
        a strand column.
    """
    bins = pd.read_csv(binfile, sep="\t", header=None)
    columns = ["chrom", "chrom_start", "chrom_end", "bin", "score", "strand"]
    bins = bins.iloc[:, :min(bins.shape[1], len(columns))]
    bins.columns = columns[:bins.shape[1]]
    keep_cols = ["chrom", "chrom_start", "chrom_end"]
    if "strand" in bins.columns:
        keep_cols.append("strand")
    # Parse the two trailing coordinates without factorizing start and end
    # as string index levels. Only the final gene and midpoint form an index.
    parts = bins['bin'].str.rsplit('_', n=2, expand=True)
    starts = parts[1].to_numpy(dtype=np.int64)
    ends = parts[2].to_numpy(dtype=np.int64)
    bins = bins[keep_cols].copy()
    bins['chrom'] = bins['chrom'].astype(str)
    bins.index = pd.MultiIndex.from_arrays([parts[0], starts + (ends - starts) // 2],
                                           names=['gene_id', 'pos'])
    return bins

def _sample_paths(manifest):
    if isinstance(manifest, pd.DataFrame):
        if _is_stranded_manifest(manifest):
            for plus, minus in zip(manifest['plus_path'], manifest['minus_path']):
                yield {'+': Path(plus), '-': Path(minus)}
            return
        manifest = manifest['path']
    for path in manifest:
        yield {None: Path(path)}


def _scale(handles, median_coverage):
    if median_coverage is None:
        return 1.0
    depth = sum(bw.header()['sumData'] for bw in handles.values())
    return depth / median_coverage if depth > 0 else 1.0


def _check_chromosomes(bw, path, required_chroms):
    chroms = bw.chroms()
    missing_chroms = [c for c in required_chroms if str(c) not in chroms]
    if missing_chroms:
        raise ValueError(
            f"Chromosomes {missing_chroms} not found in bigWig file {path}.\n"
            f"Available chromosomes: {list(chroms)}"
        )
    return chroms


def _bin_windows(bins, stranded):
    # Coordinate order is independent of batch, orientation and output order.
    starts = bins['chrom_start'].to_numpy()
    ends = bins['chrom_end'].to_numpy()
    if np.any(starts < 0) or np.any(ends <= starts):
        raise RuntimeError("Invalid interval bounds!")
    keys = ['chrom', 'strand'] if stranded else 'chrom'
    windows = []
    for key, idx in bins.groupby(keys, sort=False, dropna=False).indices.items():
        chrom, strand = key if stranded else (key, None)
        ix = idx[np.lexsort((ends[idx], starts[idx]))]
        coords = np.column_stack((starts[ix], ends[ix], ix)).astype(np.int64, copy=False)
        # Bound the uncovered gap and decoded span; no bin is truncated.
        for i, j, stop in window_edges(coords, 65536, 1048576):
            windows.append((strand, str(chrom), int(coords[i, 0]), stop, coords[i:j]))
    return windows


class _BinReader:
    """Reuse the sorted window plan across samples, never a mutable file handle."""
    def __init__(self, manifest, bins, median_coverage):
        stranded = _is_stranded_manifest(manifest)
        if stranded and 'strand' not in bins.columns:
            raise ValueError("Stranded bigWig manifest requires bins with a strand column")
        self.plan = _bin_windows(bins, stranded)
        self.chroms = set(bins['chrom'].unique())
        self.extents = bins.groupby('chrom')['chrom_end'].max().to_dict()
        self.n = len(bins)
        self.median = median_coverage

    def column(self, paths):
        values = np.empty(self.n)
        with ExitStack() as stack:
            handles = {s: stack.enter_context(pyBigWig.open(str(p))) for s, p in paths.items()}
            for key, bw in handles.items():
                lengths = _check_chromosomes(bw, paths[key], self.chroms)
                if any(self.extents[c] > lengths[str(c)] for c in self.chroms):
                    raise RuntimeError("Invalid interval bounds!")
            scale = _scale(handles, self.median)
            for strand, chrom, start, end, intervals in self.plan:
                bw = handles[strand]
                if len(intervals) == 1:
                    value = bw.stats(chrom, start, end, type='mean', exact=True)[0]
                    values[intervals[0, 2]] = value if value is not None else 0
                else:
                    bin_means(Intervals(bw, chrom.encode(), start, end), intervals, values)
        values /= scale
        return values

    def blocks(self, manifest, width, order, threads):
        with ExitStack() as stack:
            paths = _sample_paths(manifest)
            if threads != 1:
                # Keep readers busy across transpose tiles. Submit only a
                # bounded number of columns and consume them in manifest order.
                pool = stack.enter_context(ThreadPoolExecutor(threads))
                pending = deque(pool.submit(self.column, p) for p in islice(paths, threads + 1))
            progress = stack.enter_context(tqdm(total=len(manifest), desc="Processing bigWig files"))
            for first in range(0, len(manifest), width):
                size = min(width, len(manifest) - first)
                block = np.empty((self.n, size), order=order)
                for i in range(size):
                    if threads == 1:
                        values = self.column(next(paths))
                    else:
                        values = pending.popleft().result()
                        path = next(paths, None)
                        if path is not None:
                            pending.append(pool.submit(self.column, path))
                    block[:, i] = values
                    del values
                    progress.update()
                yield block
                del block


def bin_covg_from_bigwigs(bigwig_manifest: pd.DataFrame, bins: pd.DataFrame, median_coverage: Optional[float] = None) -> pd.DataFrame:
    """Load binned coverage data from bigWig files and scale by sequencing depth
    
    Args:
        bigwig_manifest: DataFrame containing bigWig manifest. Must have columns
          sample and path, or sample, plus_path, and minus_path for stranded
          coverage.
        bins: DataFrame containing bin information. Rows are bins, indexed by
          gene_id and pos, and columns include chrom, chrom_start, and
          chrom_end.
        median_coverage: Median of sumData across all samples. If provided,
          coverage values will be scaled by sumData/median_coverage to normalize
          for sequencing depth. If None, no scaling is applied.

    Returns:
        The coverage DataFrame. Rows are bins and columns are sample IDs.

    Raises:
        ValueError: If any chromosome in the bins is not found in any bigWig file
    """
    reader = _BinReader(bigwig_manifest, bins, median_coverage)
    covg = np.empty((len(bins), len(bigwig_manifest)))
    for i, paths in enumerate(tqdm(_sample_paths(bigwig_manifest), total=len(bigwig_manifest),
                                   desc="Processing bigWig files")):
        covg[:, i] = reader.column(paths)
    return pd.DataFrame(covg, index=bins.index, columns=bigwig_manifest['sample'].tolist())

def base_covg_from_bigwigs(
        bigwig_paths: Sequence[Path] | pd.DataFrame,
        seqname: str,
        start: int,
        end: int,
        median_coverage: Optional[float] = None,
        strand: Optional[str] = None
) -> np.ndarray:
    """Load base-level coverage data for one region from bigWig files

    Args:
        bigwig_paths: List of paths to bigWig files to load, or a bigWig
          manifest DataFrame with path or plus_path/minus_path columns.
        seqname: Chromosome name
        start: Start position (0-based)
        end: End position (0-based)
        median_coverage: Median of sumData across all samples. If provided,
          coverage values will be scaled by sumData/median_coverage to normalize
          for sequencing depth. If None, no scaling is applied.
        strand: Gene strand. Required when bigwig_paths is a stranded manifest.

    Returns:
        Array of shape (end - start, len(bigwig_paths)) with coverage data

    Raises:
        ValueError: If seqname is not found in any of the bigWig files
    """
    if isinstance(bigwig_paths, pd.DataFrame):
        manifest = bigwig_paths
        stranded = _is_stranded_manifest(manifest)
        if stranded and strand is None:
            raise ValueError("strand is required when loading from a stranded bigWig manifest")
        rows = list(manifest.iterrows())
    else:
        manifest = None
        stranded = False
        rows = list(enumerate(bigwig_paths))
    covg = np.zeros((end - start, len(rows)))
    for i, (_, row_data) in enumerate(rows):
        if manifest is None:
            path = Path(row_data)
            sample_depth = None
        else:
            row = row_data
            path = _path_for_strand(row, strand) if stranded else Path(row['path'])
            sample_depth = None
            if median_coverage is not None and stranded:
                sample_depth = _bigwig_sum_data(Path(row['plus_path'])) + _bigwig_sum_data(Path(row['minus_path']))
        with pyBigWig.open(str(path)) as bw:
            chroms = bw.chroms()
            if str(seqname) not in chroms:
                available_chroms = list(chroms.keys())
                raise ValueError(
                    f"Chromosome '{seqname}' not found in bigWig file {path}.\n"
                    f"Available chromosomes: {available_chroms}"
                )
            
            # Get scaling factor based on bigWig header
            scaling_factor = 1.0
            if median_coverage is not None:
                total_coverage = sample_depth if stranded else bw.header()['sumData']
                if total_coverage > 0:
                    scaling_factor = total_coverage / median_coverage
                    
            try: # Print interval, then throw error
                values = bw.values(str(seqname), start, end)
                covg[:, i] = np.array(values) / scaling_factor if values is not None else 0
            except RuntimeError as e:
                print(f"RuntimeError for {seqname}:{start}-{end} in file {path}: {e}", flush=True)
                raise e
    return covg

def validate_chromosomes(bigwig_path: Path, required_chroms: set[str]) -> None:
    """Validate that a bigWig file contains all required chromosomes

    One issue this checks for is mismatched chromosome formats between the
    bigWig file and the annotations used for binning.

    Args:
        bigwig_path: Path to a bigWig file
        required_chroms: Set of chromosome names that must be present

    Raises:
        ValueError: If any required chromosome is not found in the bigWig file
    """
    with pyBigWig.open(str(bigwig_path)) as bw:
        _check_chromosomes(bw, bigwig_path, required_chroms)

def load_phenotypes(pheno_file: Path, samples: list) -> pd.DataFrame:
    """Load phenotype table in BED format
    
    Gene IDs are parsed from the 4th column from the start up to the first
    double underscore. Chromosome, start, and end columns are ignored.

    Args:
        pheno_file: Path to the phenotype table file in BED format.
        samples: List of sample IDs.

    Returns:
        The phenotype table DataFrame. Rows are phenotypes and columns are
        samples in the same order as the input list.
    
    Raises:
        AssertionError: If the phenotype table is missing any samples
    """
    df = pd.read_csv(pheno_file, sep='\t', index_col=3, dtype={0: str, 1: str, 2: str})
    df = df.drop(df.columns[:3], axis=1)
    df.index.name = 'phenotype_id'
    # Check that all samples are present:
    missing = set(samples) - set(df.columns)
    assert len(missing) == 0, f'Phenotype table is missing samples: {missing}'
    df = df[samples]
    return df

def load_and_prepare_phenos(pheno_files: list, samples: list, n_pcs: int) -> DataFrameGroupBy:
    """Load explicit phenotype tables and prepare for regression

    Load phenotype tables, remove principal components, and group by gene ID.
    Zero-variance phenotypes are filtered out before grouping by gene.
    Phenotype IDs must begin with the gene ID followed by two underscores. A
    period and subsequent characters in a gene ID are assumed to be version
    information and are removed, e.g. `ENSG00000000457.14__ENST00000367771.11`
    will be matched with latent phenotypes for gene ENSG00000000457.

    Args:
        pheno_files: List of paths to phenotype tables.
        samples: List of sample IDs to filter phenotypes by.
        n_pcs: Number of principal components to remove.

    Returns:
        The prepared phenotype DataFrame grouped by gene ID. Rows are phenotypes
        and columns are samples.
    """
    print(f'Loading phenotypes from {len(pheno_files)} file{"" if len(pheno_files) == 1 else "s"} to regress out...', flush=True)
    phenos = [load_phenotypes(f, samples).reset_index() for f in pheno_files]
    phenos = pd.concat(phenos, axis=0)
    # Parse gene IDs from phenotype IDs
    pheno_genes = phenos['phenotype_id'].str.split('__').str[0]
    # Remove version information from gene IDs
    pheno_genes = pheno_genes.str.split('.').str[0]
    # Phenotype IDs can't be used as index due to duplicates across files
    phenos = phenos.drop('phenotype_id', axis=1)
    # Remove covariates using PCA
    if n_pcs > 0:
        phenos = remove_pcs_from_phenos(phenos, n_pcs)
    # Filter out zero-variance features (rows)
    nonzero_var = phenos.var(axis=1) > 0
    phenos = phenos.loc[nonzero_var]
    pheno_genes = pheno_genes[nonzero_var]
    phenos = phenos.groupby(pheno_genes)
    return phenos

def regress_out_phenos_single(y: pd.Series, x: np.ndarray) -> pd.Series:
    """Regress out phenotypes from one feature (bin)

    Run regression in two stages:
    1. Identify nominally significant regression features (p < 0.01) using all
      phenotypes.
    2. Run regression using only the nominally significant features.
    
    Args:
        y: The input Series containing coverage values for one bin.
        x: The input array containing phenotypes for the gene.

    Returns:
        The residuals of the regression.
    """
    from sklearn.linear_model import LinearRegression
    import statsmodels.api as sm
    # Subset to nominally significant regression features
    x_const = sm.add_constant(x, has_constant='add')
    model_all = sm.OLS(y, x_const).fit()
    assert model_all.pvalues.index[0] == 'const'
    x_sig = x[:, model_all.pvalues[1:] < 0.01] # exclude intercept
    if x_sig.shape[1] == 0:
        return y
    model = LinearRegression().fit(x_sig, y)
    resid = y - model.predict(x_sig)
    return pd.Series(resid, index=y.index)

def _regression_pvalues(x, rows):
    """Reuse the OLS factorization, keeping statsmodels' per-bin dot products."""
    from scipy.stats import t
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant

    fit = OLS(rows[0], add_constant(x, has_constant='add')).fit()
    inverse = fit.model.pinv_wexog
    diagonal = np.diag(fit.normalized_cov_params)[1:]
    tvalues = np.empty((len(rows), len(diagonal)))
    # A matrix-matrix product here would change the rounding of small
    # residuals and could change the feature masks at p = 0.01.
    scales = np.empty((len(rows), 1))
    for i, y in enumerate(rows):
        beta = np.dot(inverse, y)
        r = y - np.dot(fit.model.wexog, beta)
        scales[i, 0] = np.dot(r, r) / fit.df_resid
        tvalues[i] = beta[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        tvalues /= np.sqrt(diagonal * scales)
    return t.sf(np.abs(tvalues), fit.df_resid) * 2


def _adjust_gene(rows, x, *, strided=False):
    """Write residuals in place, preserving the input row layout for OLS."""
    from scipy.linalg.lapack import get_lapack_funcs, _compute_lwork

    # Non-unit BLAS increments can change significance for nearly exact
    # fits. Even a one-row tile from a column-major batch has strided rows.
    responses = rows
    if strided and rows.strides[1] == rows.itemsize:
        responses = np.empty((max(2, len(rows)), rows.shape[1]),
                             dtype=rows.dtype, order='F')[:len(rows)]
        responses[:] = rows
    selected = _regression_pvalues(x, responses) < 0.01
    groups = {}
    for i, mask in enumerate(selected):
        if mask.any():
            groups.setdefault(mask.tobytes(), []).append(i)
    for group in groups.values():
        # Reuse only the GELSD workspace sizes. The condition threshold and
        # one-response solve match scipy.linalg.lstsq in sklearn 1.5.2.
        design = x[:, selected[group[0]]]
        offset = np.average(design, axis=0)
        centered = np.asarray_chkfinite(design - offset)
        m, n = centered.shape
        solve, query = get_lapack_funcs(('gelsd', 'gelsd_lwork'), (centered,))
        cond = np.finfo(solve.dtype).eps
        lwork, iwork = _compute_lwork(query, m, n, 1, cond)
        for i in group:
            y = np.asarray(responses[i], dtype=centered.dtype)
            mean = np.average(y)
            rhs = np.asarray_chkfinite(y - mean)
            if m < n:
                rhs = np.pad(rhs, (0, n - m))
            sol, _, _, info = solve(centered, rhs, lwork, iwork, cond, overwrite_b=True)
            if info > 0:
                raise np.linalg.LinAlgError("SVD did not converge in Linear Least Squares")
            if info < 0:
                raise ValueError(f"illegal value in {-info}-th argument of internal gelsd")
            coef = sol[:n]
            intercept = mean - offset @ coef
            rows[i] -= design @ coef + intercept


def regress_out_phenos_gene(df: pd.DataFrame, phenos: DataFrameGroupBy, gene_id: str) -> pd.DataFrame:
    """Regress out phenotypes per gene
    
    Args:
        df: The input DataFrame containing normalized coverage per bin per
          sample for one gene.
        phenos: The input DataFrameGroupBy containing phenotypes to regress out.
          Rows are phenotypes and columns are samples.
        gene_id: The gene ID to process.

    Returns:
        The DataFrame of residuals after regressing out phenotypes.
    """
    if gene_id not in phenos.groups:
        return df
    x = phenos.get_group(gene_id).to_numpy().T
    source = df.to_numpy()
    result = np.array(source, copy=True, order='C')
    _adjust_gene(result, x, strided=source.strides[1] != source.itemsize)
    return pd.DataFrame(result, index=df.index, columns=df.columns)

def remove_pcs_from_phenos(phenos: pd.DataFrame, n_pcs: int) -> pd.DataFrame:
    """Remove principal components from phenotype data

    This corrects for technical covariates and other confounding factors
    across phenotypes, and keeping more gene-specific variation, before
    regressing the phenotypes out of the coverage data.
    
    Args:
        phenos: DataFrame of phenotypes (rows) x samples (columns)
        n_pcs: Number of principal components to remove. If 0, no PCs are removed.
        
    Returns:
        DataFrame of corrected phenotype values with same dimensions as input
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    print(f'Removing {n_pcs} principal components from phenotype data...', flush=True)
        
    # If we have fewer samples than PCs, reduce the number of PCs
    if phenos.shape[1] < n_pcs:
        n_pcs = phenos.shape[1] - 1
        print(f"Warning: Reducing n_pcs to {n_pcs} because we have only {phenos.shape[1]} samples", flush=True)
        if n_pcs <= 0:
            print("Cannot perform PCA with too few samples. Returning original data.", flush=True)
            return phenos

    # Perform PCA on samples
    pca = PCA(n_components=n_pcs)
    pc_matrix = pca.fit_transform(phenos.T)  # samples × n_pcs
    
    # For each phenotype, regress out the PCs
    corrected_phenos = phenos.copy()
    
    # This approach regresses each phenotype separately against the PCs
    for i in range(phenos.shape[0]):
        # Get phenotype values across all samples (should be 1D array with length = number of samples)
        y = phenos.iloc[i].values
        
        # Safety check: ensure dimensions match
        if len(y) != pc_matrix.shape[0]:
            print(f"Warning: Dimension mismatch for phenotype {i}. " 
                  f"Phenotype values: {len(y)}, PC matrix rows: {pc_matrix.shape[0]}")
            
        # Fit linear model: phenotype ~ PCs
        model = LinearRegression().fit(pc_matrix, y)
        
        # Calculate residuals (phenotype values after removing PC effect)
        pc_effects = model.predict(pc_matrix)
        corrected_phenos.iloc[i] = y - pc_effects
    
    print(f'Removed {n_pcs} PCs explaining {pca.explained_variance_ratio_.sum():.2%} of variance', flush=True)
    
    return corrected_phenos

def regress_out_phenos(covg: pd.DataFrame, phenos: DataFrameGroupBy) -> pd.DataFrame:
    """Regress out phenotypes from coverage data
    
    Args:
        covg: The input DataFrame containing normalized coverage per bin per
          sample for multiple genes.
        phenos: DataFrameGroupBy of phenotypes (rows) x samples (columns),
          grouped by gene ID.
    Returns:
        The DataFrame of residuals after regressing out phenotypes.
    """
    groups = covg.groupby('gene_id').indices
    matched = [gene for gene in groups if gene in phenos.groups]
    # groupby.apply builds a list of separate frames and then copies them
    # into another full batch. Only one output buffer is needed here.
    source = covg.to_numpy()
    strided = source.strides[1] != source.itemsize
    order = _residual_order('F' if strided else 'C', groups, matched)
    result = np.array(source, copy=True, order=order)
    for gene in matched:
        idx = groups[gene]
        x = phenos.get_group(gene).to_numpy().T
        if idx[-1] - idx[0] == len(idx) - 1:
            _adjust_gene(result[idx[0]:idx[-1] + 1], x, strided=strided)
        else:
            rows = result[idx]
            _adjust_gene(rows, x, strided=strided)
            result[idx] = rows
    _report_regression(len(matched), len(groups))
    return pd.DataFrame(result, index=covg.index, columns=covg.columns)


def _residual_order(order, groups, matched):
    # pandas 2.2 concatenates the returned groups. An adjusted multi-row
    # group forces C order. Single-row groups alone have no preferred order.
    if order == 'C' or any(len(groups[g]) > 1 for g in matched):
        return 'C'
    return 'F' if any(len(ids) > 1 for ids in groups.values()) else 'C'


def _report_regression(hits, total):
    print(f"Regression statistics: {hits} out of {total} genes ({hits/total:.1%}) had explicit phenotypes to regress out", flush=True)


# Limit read planning by both coordinate count and scratch size. A single
# original batch is indivisible here, but its values still move in tiles.
_TILE_VALUES = 2**21
_PLAN_ROWS = 2**18
DEFAULT_SCRATCH_MIB = 2048


def _batch_groups(bins_dir, batches, n_samples, scratch_mib):
    limit = min(_PLAN_ROWS, scratch_mib * 2**20 // (8 * n_samples))
    rows, group = 0, []
    for batch in batches:
        bins = load_bins(bins_dir / f'batch_{batch}.bed.gz')
        # Reproduce the memory order of the upstream pandas sort_index.
        order = 'F' if bins.index.is_monotonic_increasing else 'C'
        if group and rows + len(bins) > limit:
            yield group
            rows, group = 0, []
        group.append((batch, bins.sort_index(), order))
        rows += len(bins)
    if group:
        yield group


def _disk_tiles(file, shape, width, start, stop, order):
    n, m = shape
    if order == 'F':
        # A Fortran-order NPY accepts complete sample columns in sequence.
        for col in range(0, m, width):
            span = min(width, m - col)
            file.seek(8 * (n * col + start * span))
            data = np.fromfile(file, dtype=np.float64, count=(stop-start) * span)
            yield np.asfortranarray(data.reshape(stop-start, span))
        return

    # Regroup whole sample vectors in bounded row tiles. No per-cell seeks.
    height = min(stop-start, max(1, _TILE_VALUES // m))
    rows = np.empty((height, m))
    buffer = np.empty(height * min(width, m))
    for first in range(start, stop, height):
        size = min(height, stop - first)
        for col in range(0, m, width):
            span = min(width, m - col)
            file.seek((n * col + first * span) * rows.itemsize)
            data = buffer[:size * span]
            if file.readinto(data) != data.nbytes:
                raise EOFError("Incomplete coverage tile")
            rows[:size, col:col+span] = data.reshape(size, span)
        yield rows[:size]


def _memory_tiles(matrix, start, stop, order):
    yield np.asarray(matrix[start:stop], order=order)


def _coverage_batches(bins_dir, batches, manifest, median, threads, scratch_mib=DEFAULT_SCRATCH_MIB):
    """Read nearby bins together, then expose the original logical batches."""
    m = len(manifest)
    for group in _batch_groups(bins_dir, batches, m, scratch_mib):
        coords = pd.concat([bins for _, bins, _ in group], ignore_index=True)
        reader = _BinReader(manifest, coords, median)
        del coords
        n = reader.n
        width = max(1, _TILE_VALUES // n)
        blocks = reader.blocks(manifest, width, 'C', threads)
        with ExitStack() as stack:
            if width >= m:
                matrix, = blocks
                tiles = partial(_memory_tiles, matrix)
                del matrix
            else:
                file = stack.enter_context(TemporaryFile())
                for block in blocks:
                    file.write(block)
                    del block
                tiles = partial(_disk_tiles, file, (n, m), width)
            first = 0
            for batch, bins, order in group:
                stop = first + len(bins)
                yield batch, bins, order, partial(tiles, first, stop)
                first = stop


@contextmanager
def _output_stream(outfile):
    # Readers must not observe a partial matrix or a truncated phenotype
    # table if a later batch fails.
    with NamedTemporaryFile(dir=outfile.parent, prefix='.' + outfile.name + '-', delete=False) as stream:
        yield stream
    Path(stream.name).replace(outfile)


def _write_coverage(outfile, tiles, manifest, bins, order, phenos):
    shape = (len(bins), len(manifest))
    strided = order == 'F' and len(bins) > 1
    matched = []
    if phenos is not None:
        groups = bins.groupby('gene_id').indices
        matched = [gene for gene in groups if gene in phenos.groups]
        order = _residual_order(order, groups, matched)
    with _output_stream(outfile) as out:
        header = dict(descr=np.dtype('d').str, shape=shape,
                      fortran_order=order == 'F' and min(shape) > 1)
        np.lib.format.write_array_header_1_0(out, header)
        start = out.tell()
        offset = 0
        for rows in tiles('C' if matched else order):
            assert not np.isnan(rows).any()
            rows += 8
            np.log2(rows, out=rows)
            if matched:
                for gene in matched:
                    idx = groups[gene]
                    a, b = max(idx[0] - offset, 0), min(idx[-1] + 1 - offset, len(rows))
                    if a < b:
                        _adjust_gene(rows[a:b], phenos.get_group(gene).to_numpy().T,
                                     strided=strided)
                if order == 'F':
                    # Only single-bin genes matched. Reassemble full columns
                    # from the complete response vectors used for regression.
                    for col, values in enumerate(rows.T):
                        out.seek(start + (col * len(bins) + offset) * rows.itemsize)
                        out.write(np.ascontiguousarray(values))
                offset += len(rows)
            if not matched or order == 'C':
                out.write(rows.T if order == 'F' else rows)
            del rows
    if phenos is not None:
        _report_regression(len(matched), len(groups))


def prepare_coverage(
        bigwig_manifest: pd.DataFrame,
        bins_dir: Path,
        batches: list,
        pheno_files: list,
        outdir: Path,
        median_coverage: Optional[float] = None,
        n_pcs: int = 4,
        threads: int = 1,
        scratch_mib: int = DEFAULT_SCRATCH_MIB,
) -> None:
    """Assemble per-sample coverage, split into batches, and save to numpy binary files
    
    Args:
        bigwig_manifest: DataFrame containing bigWig manifest. Must have columns
          sample and path.
        bins_dir: Directory of per-batch BED files containing bin regions. Must
          have start, end and bin ID in 2nd, 3rd, and 4th columns. Rows must
          correspond to rows of corresponding input coverage file.
        batches: List of batch IDs to process. Batch IDs are integers starting
          from 0.
        pheno_files: List of paths to phenotype tables to regress out of the
          coverage data per gene prior to model input.
        outdir: Directory where per-batch numpy binary files with normalized
          coverage will be written.
        median_coverage: Median of sumData across all samples. If provided,
          coverage values will be scaled by sumData/median_coverage to normalize
          for sequencing depth. If None, no scaling is applied.
        n_pcs: Number of principal components to remove from phenotype data to
          account for technical covariates. If 0, no PCs are removed.
        scratch_mib: Temporary disk budget for grouping adjacent batches.
          A single batch is always read in full. Zero disables grouping.
    """
    samples = bigwig_manifest['sample'].tolist()
    phenos = load_and_prepare_phenos(pheno_files, samples, n_pcs) if pheno_files else None
    groups = _coverage_batches(bins_dir, batches, bigwig_manifest, median_coverage, threads, scratch_mib)
    for batch, bins, order, tiles in groups:
        print(f'=== Preparing coverage for batch {batch} ===', flush=True)
        outdir.mkdir(exist_ok=True)
        _write_coverage(outdir / f'batch_{batch}.npy', tiles, bigwig_manifest,
                        bins, order, phenos)
        bins.to_csv(outdir / f'batch_{batch}.bins.tsv.gz', sep='\t',
                    compression={'method': 'gzip', 'compresslevel': 1})
        if not (outdir / 'samples.txt').exists():
            (outdir / 'samples.txt').write_text('\n'.join(samples) + '\n')
        print(f'Coverage saved in {outdir}', flush=True)
