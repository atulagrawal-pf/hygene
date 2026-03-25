"""Fortran unformatted binary file reader.

GENE legacy output uses Fortran unformatted sequential access files. These have record
markers (4 or 8 byte integers) surrounding each WRITE statement's data.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Literal

import numpy as np


class FortranBinaryReader:
    """Reader for Fortran unformatted sequential access files.

    Handles:
    - 4-byte and 8-byte record markers
    - Endianness swapping
    - Single and double precision data

    Parameters
    ----------
    filepath : path to binary file
    swap_endian : whether to swap byte order
    marker_size : record marker size in bytes (4 or 8)
    """

    def __init__(
        self,
        filepath: str | Path,
        swap_endian: bool = False,
        marker_size: int = 4,
    ):
        self.filepath = Path(filepath)
        self.swap_endian = swap_endian
        self.marker_size = marker_size
        self._file: IO[bytes] | None = None
        self._endian: Literal["<", ">"] = "<" if not swap_endian else ">"
        self._marker_dtype = np.dtype(f"{self._endian}i{marker_size}")

    def open(self) -> None:
        """Open the binary file."""
        self._file = open(self.filepath, "rb")

    def close(self) -> None:
        """Close the binary file."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def position(self) -> int:
        """Current file position."""
        assert self._file is not None
        return self._file.tell()

    @property
    def eof(self) -> bool:
        """Check if at end of file."""
        assert self._file is not None
        pos = self._file.tell()
        self._file.seek(0, 2)
        end = self._file.tell()
        self._file.seek(pos)
        return pos >= end

    def read_record(self, dtype: np.dtype | str = "f8") -> np.ndarray:
        """Read a single Fortran record.

        Reads the leading record marker, data, and trailing record marker.
        Validates that markers match.

        Parameters
        ----------
        dtype : numpy dtype for the data

        Returns
        -------
        numpy array with record contents
        """
        assert self._file is not None
        if isinstance(dtype, str):
            dtype = np.dtype(f"{self._endian}{dtype}")
        elif self.swap_endian:
            dtype = dtype.newbyteorder(self._endian)

        # Read leading marker
        marker_bytes = self._file.read(self.marker_size)
        if len(marker_bytes) < self.marker_size:
            raise EOFError("Unexpected end of file reading record marker")
        leading = np.frombuffer(marker_bytes, dtype=self._marker_dtype)[0]

        # Read data
        nbytes = int(leading)
        raw = self._file.read(nbytes)
        if len(raw) < nbytes:
            raise EOFError(
                f"Unexpected end of file: expected {nbytes} bytes, got {len(raw)}"
            )

        # Read trailing marker
        marker_bytes = self._file.read(self.marker_size)
        trailing = np.frombuffer(marker_bytes, dtype=self._marker_dtype)[0]

        if leading != trailing:
            raise ValueError(
                f"Record marker mismatch: leading={leading}, trailing={trailing}"
            )

        return np.frombuffer(raw, dtype=dtype)

    def read_real_record(self, single: bool = False) -> np.ndarray:
        """Read a record of real (float) values.

        Parameters
        ----------
        single : if True, read as single precision (float32)
        """
        dtype = "f4" if single else "f8"
        return self.read_record(dtype)

    def read_complex_record(self, single: bool = False) -> np.ndarray:
        """Read a record of complex values.

        Parameters
        ----------
        single : if True, read as single precision (complex64)
        """
        dtype = "c8" if single else "c16"
        return self.read_record(dtype)

    def read_int_record(self) -> np.ndarray:
        """Read a record of integer values."""
        return self.read_record("i4")

    def skip_record(self) -> int:
        """Skip a record without reading data.

        Returns record size.
        """
        assert self._file is not None
        marker_bytes = self._file.read(self.marker_size)
        if len(marker_bytes) < self.marker_size:
            raise EOFError("Unexpected end of file")
        leading = np.frombuffer(marker_bytes, dtype=self._marker_dtype)[0]
        nbytes = int(leading)
        self._file.seek(nbytes, 1)
        self._file.read(self.marker_size)  # trailing marker
        return nbytes

    def seek(self, offset: int, whence: int = 0) -> int:
        """Seek to a position in the file."""
        assert self._file is not None
        return self._file.seek(offset, whence)

    def read_field_binary(
        self,
        nkx0: int,
        nky0: int,
        nz0: int,
        n_fields: int,
        single: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Read one time step of field data from binary file.

        Returns
        -------
        (data, time) where data has shape (n_fields, nz0, nky0, nkx0)
        as complex array
        """
        # Time record
        time = float(self.read_real_record(single=single)[0])

        # Field data
        ctype = "c8" if single else "c16"
        total = nkx0 * nky0 * nz0 * n_fields
        data = self.read_record(ctype)

        if data.size != total:
            raise ValueError(
                f"Field data size mismatch: expected {total}, got {data.size}"
            )

        # Reshape: Fortran order (nkx0, nky0, nz0, n_fields)
        data = data.reshape((n_fields, nz0, nky0, nkx0), order="F")
        return data, time

    def read_mom_binary(
        self,
        nkx0: int,
        nky0: int,
        nz0: int,
        n_moms: int,
        single: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Read one time step of moment data from binary file.

        Returns
        -------
        (data, time) where data has shape (n_moms, nz0, nky0, nkx0)
        as complex array
        """
        return self.read_field_binary(nkx0, nky0, nz0, n_moms, single)

    def read_nrg_step(
        self,
        n_spec: int,
        nrgcols: int,
    ) -> tuple[np.ndarray, float]:
        """Read one time step of nrg (energy) data.

        nrg files have a different format: time followed by
        n_spec rows of nrgcols floats, not wrapped in Fortran records.

        Returns
        -------
        (data, time) where data has shape (n_spec, nrgcols)
        """
        # nrg files are typically plain ASCII or have a simple format
        # This handles the binary format
        time_data = self.read_real_record()
        time = float(time_data[0])

        data = np.zeros((n_spec, nrgcols))
        for s in range(n_spec):
            row = self.read_real_record()
            data[s, :nrgcols] = row[:nrgcols]

        return data, time
