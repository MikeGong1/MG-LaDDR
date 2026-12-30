"""Operations on full-resolution bigWig intervals; all reductions use double."""
from libc.string cimport memset
from libc.math cimport isnan, isfinite, NAN
from libc.stdint cimport int32_t, int64_t, uint32_t, uint64_t, uintptr_t
import ctypes
import pyBigWig as _pybw
import numpy as np

# pyBigWig 0.3.22 pyBigWig.h and libBigWig/bigWig.h (MIT, see LICENSE).
# Cython checks the Python object size. The library owns both allocation
# and destruction. Never close or share the input handle during a query.

cdef extern class pyBigWig.pyBigWig [object PyBw, check_size error]:
    cdef void *bw
    cdef int lastTid
    cdef uint32_t lastSpan, lastStep, lastStart
    cdef int lastType

cdef struct Runs:
    uint32_t n
    uint32_t capacity
    uint32_t *start
    uint32_t *end
    float *value

cdef object lib = ctypes.CDLL(_pybw.__file__)
ctypedef Runs *(*get_ptr)(void *, const char *, uint32_t, uint32_t) noexcept nogil
ctypedef void (*free_ptr)(Runs *) noexcept nogil
ctypedef int (*check_ptr)(void *) noexcept nogil
cdef get_ptr get_runs = <get_ptr><uintptr_t>ctypes.cast(lib.bwGetOverlappingIntervals, ctypes.c_void_p).value
cdef free_ptr free_runs = <free_ptr><uintptr_t>ctypes.cast(lib.bwDestroyOverlappingIntervals, ctypes.c_void_p).value
cdef check_ptr has_entries = <check_ptr><uintptr_t>ctypes.cast(lib.hasEntries, ctypes.c_void_p).value


cdef class Intervals:
    cdef Runs *records

    def __cinit__(self, pyBigWig handle not None, bytes name, uint32_t start, uint32_t end):
        cdef const char *chrom = name
        if handle.bw == NULL:
            raise RuntimeError("The bigWig file handle is not opened!")
        if has_entries(handle.bw):
            with nogil:
                self.records = get_runs(handle.bw, chrom, start, end)
            if self.records == NULL:
                raise RuntimeError("An error occurred while fetching the overlapping intervals!")

    def __dealloc__(self):
        if self.records != NULL:
            free_runs(self.records)


def window_edges(const int64_t[:, ::1] bins, int64_t gap, int64_t span):
    """Partition sorted coordinates into bounded full-resolution queries."""
    cdef Py_ssize_t i, first = 0
    cdef int64_t stop = bins[0, 1]
    windows = []
    for i in range(1, bins.shape[0]):
        if bins[i, 0] > stop + gap or bins[i, 1] - bins[first, 0] > span:
            windows.append((first, i, stop))
            first, stop = i, bins[i, 1]
        stop = max(stop, bins[i, 1])
    windows.append((first, bins.shape[0], stop))
    return windows


def bin_means(Intervals runs not None, const int64_t[:, ::1] bins, double[::1] out):
    """Intersect start-sorted bins and records, retaining input record order."""
    cdef Py_ssize_t i, j, first = 0, count = runs.records.n if runs.records != NULL else 0
    cdef int64_t left, right, a, b, covered
    cdef double total, value
    with nogil:
        for i in range(bins.shape[0]):
            left, right = bins[i, 0], bins[i, 1]
            while first < count and runs.records.end[first] <= left:
                first += 1
            total, covered = 0., 0
            for j in range(first, count):
                a = runs.records.start[j]
                if a >= right:
                    break
                b = runs.records.end[j]
                if b > left:
                    a = max(a, left)
                    b = min(b, right)
                    value = runs.records.value[j]
                    total += (b - a) * value
                    covered += b - a
            # pyBigWig.stats returns None for both empty intervals and NaN means.
            out[bins[i, 2]] = total / covered if covered and not isnan(total) else 0.


# Keep a bounded number of decoded blocks per track, independent of gene length.
# Query offsets advance only after all records in the block are consumed.
cdef struct Iterator:
    void *bw
    uint32_t tid, start, end
    uint64_t offset
    uint32_t blocksPerIteration
    int withString
    void *blocks
    Runs *intervals
    void *entries
    void *data

ctypedef Iterator *(*iter_ptr)(void *, const char *, uint32_t, uint32_t, uint32_t) noexcept nogil
ctypedef Iterator *(*next_ptr)(Iterator *) noexcept nogil
ctypedef void (*destroy_ptr)(Iterator *) noexcept nogil
cdef iter_ptr iter_runs = <iter_ptr><uintptr_t>ctypes.cast(lib.bwOverlappingIntervalsIterator, ctypes.c_void_p).value
cdef next_ptr advance = <next_ptr><uintptr_t>ctypes.cast(lib.bwIteratorNext, ctypes.c_void_p).value
cdef destroy_ptr destroy = <destroy_ptr><uintptr_t>ctypes.cast(lib.bwIteratorDestroy, ctypes.c_void_p).value


cdef class Cursor:
    cdef Iterator *it
    cdef uint32_t index
    cdef pyBigWig source

    def __cinit__(self, pyBigWig handle not None, bytes name, uint32_t start, uint32_t end,
                  uint32_t blocks=1):
        cdef const char *chrom = name
        if handle.bw == NULL:
            raise RuntimeError("The bigWig file handle is not opened!")
        if not has_entries(handle.bw):
            raise ValueError(f"could not broadcast input array from shape (0,) into shape ({end-start},)")
        self.source = handle
        with nogil:
            self.it = iter_runs(handle.bw, chrom, start, end, blocks)
        if self.it == NULL or self.it.intervals == NULL:
            raise RuntimeError("An error occurred while fetching values!")

    def __dealloc__(self):
        if self.it != NULL:
            destroy(self.it)

    cdef Py_ssize_t read(self, int64_t left, int64_t right, int64_t stop,
                         int32_t[:, ::1] bounds, double[:, ::1] values,
                         Py_ssize_t count, double scale):
        cdef double v
        cdef Runs *runs
        cdef int64_t start, end
        while self.it.intervals != NULL:
            runs = self.it.intervals
            if self.index == runs.n:
                with nogil:
                    self.it = advance(self.it)
                if self.it == NULL:
                    raise RuntimeError("An error occurred while fetching values!")
                self.index = 0
                continue
            start = runs.start[self.index]
            if start >= stop:
                break
            end = runs.end[self.index]
            if end > left:
                bounds[count, 0] = max(start, left) - left
                bounds[count, 1] = min(end, stop) - left
                v = runs.value[self.index]
                values[0, count] = v / scale
                if values.shape[0] == 2:
                    values[1, count] = v
                count += 1
            # The first base of the next block can belong to this record.
            if end > right:
                break
            self.index += 1
        return count


def read_block(list sources, int64_t left, int64_t right, int64_t stop,
               int32_t[:, ::1] bounds, double[:, ::1] values, int64_t[::1] offsets):
    """Pack all run values in one vector for each normalization."""
    cdef Cursor cursor
    cdef double scale
    cdef Py_ssize_t i, n = 0
    offsets[0] = 0
    for i in range(len(sources)):
        cursor, scale = sources[i]
        n = cursor.read(left, right, stop, bounds, values, n, scale)
        offsets[i+1] = n
    return n


cdef inline Py_ssize_t _store_value(double[:, ::1] data, int32_t[::1] slots,
                           int32_t[::1] positions, Py_ssize_t used, Py_ssize_t row,
                           Py_ssize_t col, double value, bint diff) except -1:
    cdef int32_t slot
    if not diff:
        data[row, col] = value
        return used
    # Materialize a sample vector only for a position that changed.
    # Write its variance back to the genomic coordinate before summation.
    slot = slots[row]
    if slot < 0:
        slot = used
        slots[row] = slot
        positions[slot] = row
        memset(&data[slot, 0], 0, sizeof(double) * data.shape[1])
        used += 1
    data[slot, col] = value
    return used


def log_columns(const int32_t[:, ::1] bounds, const double[::1] values,
                const int64_t[::1] offsets, double[:, ::1] data, int32_t[::1] slots, int32_t[::1] positions,
                bint diff, bint last, double base):
    """Only differences at run boundaries can have non-zero variance.

    The query includes the first base after the block, except at gene end.
    Gaps in values() are NaN. Their internal differences are also NaN.
    """
    cdef Py_ssize_t k, i, col, n = data.shape[0], used = 0
    cdef int64_t a, b, prev_end, stop = n + (diff and not last)
    cdef double v, prev
    for col in range(data.shape[1]):
        prev, prev_end = NAN, 0
        for k in range(offsets[col], offsets[col+1]):
            a, b, v = bounds[k, 0], bounds[k, 1], values[k]
            if a > prev_end:
                for i in range(max(0, prev_end - diff), a):
                    used = _store_value(data, slots, positions, used, i, col, NAN, diff)
                prev = NAN
            if diff:
                if a and (prev != v or not isfinite(v)):
                    used = _store_value(data, slots, positions, used, a - 1, col, v - prev, diff)
                if not isfinite(v):
                    for i in range(a, b - 1):
                        used = _store_value(data, slots, positions, used, i, col, NAN, diff)
            else:
                for i in range(a, b):
                    data[i, col] = v
            prev = v
            prev_end = b
        if prev_end < stop:
            for i in range(max(0, prev_end - diff), n):
                used = _store_value(data, slots, positions, used, i, col, NAN, diff)
        elif diff and last:
            used = _store_value(data, slots, positions, used, n - 1, col, base - prev, diff)

    return used


def boundaries(const double[::1] variance, double threshold, bint count_only=False):
    """Reset after every cut. Prefix subtraction would change rounding."""
    cdef double running = 0.
    cdef Py_ssize_t i, bins = 1
    cuts = [0]
    for i in range(variance.shape[0] - 1):
        running += variance[i]
        if running >= threshold:
            bins += 1
            if not count_only:
                cuts.append(i + 1)
            running = 0.
    if count_only:
        return bins
    cuts.append(variance.shape[0])
    return np.asarray(cuts, dtype=np.int64)
