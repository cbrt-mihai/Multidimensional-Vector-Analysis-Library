# ═══════════════════════════════════════════════════════════════════════════════
# TEE WRITER — mirrors stdout to a file simultaneously
# ═══════════════════════════════════════════════════════════════════════════════

import io
import os
import sys
from typing import Optional


class _TeeWriter:
    """
    Context manager that transparently duplicates all stdout writes to a file.
    Use as::

        with _TeeWriter(filepath):
            print("hello")   # appears on console AND in the file
    """

    def __init__(self, filepath: str, encoding: str = 'utf-8') -> None:
        self._filepath = filepath
        self._encoding = encoding
        self._file: Optional[io.TextIOWrapper] = None
        self._original_stdout = None

    # noinspection PyAttributeOutsideInit
    def __enter__(self) -> '_TeeWriter':
        os.makedirs(os.path.dirname(self._filepath) or '.', exist_ok=True)
        self._file = open(self._filepath, 'w', encoding=self._encoding)
        self._original_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._original_stdout
        if self._file:
            self._file.close()
            self._file = None

    # --- file-like interface (required by sys.stdout replacement) -------------

    def write(self, text: str) -> int:
        self._original_stdout.write(text)
        if self._file:
            self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._original_stdout.flush()
        if self._file:
            self._file.flush()

    @property
    def encoding(self) -> str:
        return self._encoding