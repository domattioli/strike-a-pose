"""Train images in a packed file, read per batch (spec 031).

With ``train_images: disk`` the train split's uint8 images ``[n, 1, H, W]`` are written, in
dataset order, to ``<run_dir>/train_images.u8`` by the same ``load_split`` pass that otherwise
fills a tensor (once per session), and read back row by row with ``os.preadv``. No memory map:
rows read this way sit in the page cache, not in the process's resident set (``peak_rss_mb``).
Indexing returns the bytes the in-memory tensor would, so training is bit-identical.
"""

import os
from pathlib import Path

import numpy as np
import torch

PACKED = "train_images.u8"  # spec 031: per-session pack in the run directory


class DiskImages:
    """uint8 rows ``[n, *row]`` in a file. ``x[i:j]`` (step 1) and ``x[idx]`` (1-D integer
    tensor, any order, repeats allowed) return new uint8 tensors equal to the same indexing of
    the in-memory tensor; ``x[i:j] = t`` writes rows; ``x.reshape(n, -1)`` is a flat-row view
    for slices (``image_mean``)."""

    dtype = torch.uint8

    def __init__(self, path: str | Path, shape: tuple[int, ...], create: bool = False):
        self._fd = -1
        self.path = Path(path)
        self.shape = torch.Size(shape)
        self._row = tuple(self.shape[1:])
        self._row_bytes = int(np.prod(self._row, dtype=np.int64))
        size = self.shape[0] * self._row_bytes
        flags = os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0)
        self._fd = os.open(self.path, flags, 0o644)
        if create:
            os.ftruncate(self._fd, size)
        elif os.fstat(self._fd).st_size != size:
            self.close()
            raise ValueError(f"{self.path}: size is not {size} bytes ({tuple(self.shape)} uint8)")

    @classmethod
    def create(cls, path: str | Path, shape: tuple[int, ...]) -> "DiskImages":
        """A new (or truncated) file of ``shape`` uint8 rows, to be filled by slices."""
        return cls(path, shape, create=True)

    def _range(self, key: slice) -> tuple[int, int]:
        start, stop, step = key.indices(self.shape[0])
        if step != 1:
            raise ValueError("DiskImages: slices must have step 1")
        return start, max(start, stop)

    def _pread_all(self, out: np.ndarray, row: int) -> None:
        buf, off, got = memoryview(out.reshape(-1)), row * self._row_bytes, 0
        while got < len(buf):
            k = os.preadv(self._fd, [buf[got:]], off + got)
            if k == 0:
                raise OSError(f"{self.path}: short read at row {row}")
            got += k

    def __getitem__(self, key) -> torch.Tensor:
        if isinstance(key, slice):
            start, stop = self._range(key)
            out = np.empty((stop - start, *self._row), dtype=np.uint8)
            self._pread_all(out, start)
            return torch.from_numpy(out)
        idx = torch.as_tensor(key)
        if idx.dim() != 1 or idx.dtype.is_floating_point or idx.dtype == torch.bool:
            raise TypeError("DiskImages: index with a slice or a 1-D integer tensor")
        rows = idx.tolist()
        out = np.empty((len(rows), *self._row), dtype=np.uint8)
        for j, k in enumerate(rows):
            if not 0 <= k < self.shape[0]:
                raise IndexError(f"DiskImages: row {k} outside [0, {self.shape[0]})")
            self._pread_all(out[j], k)
        return torch.from_numpy(out)

    def __setitem__(self, key: slice, value: torch.Tensor) -> None:
        start, stop = self._range(key)
        a = np.ascontiguousarray(value.detach().cpu().numpy())
        if a.dtype != np.uint8 or a.shape != (stop - start, *self._row):
            raise ValueError(f"DiskImages: expected uint8 {(stop - start, *self._row)}")
        buf, off, put = memoryview(a.reshape(-1)), start * self._row_bytes, 0
        while put < len(buf):
            put += os.pwrite(self._fd, buf[put:], off + put)

    def reshape(self, n: int, cols: int) -> "_Rows":
        if n != self.shape[0] or cols not in (-1, self._row_bytes):
            raise ValueError("DiskImages: only reshape(n, -1) (flat rows)")
        return _Rows(self)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __del__(self) -> None:
        self.close()


class _Rows:
    """``DiskImages.reshape(n, -1)``: rows flattened to ``[n, H*W]``, read by slices."""

    dtype = torch.uint8

    def __init__(self, images: DiskImages):
        self.images = images
        self.shape = torch.Size((images.shape[0], images._row_bytes))

    def __getitem__(self, key: slice) -> torch.Tensor:
        return self.images[key].reshape(-1, self.shape[1])
