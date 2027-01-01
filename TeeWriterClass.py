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


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION TEE WRITER — additionally mirrors a section to its own file
# ═══════════════════════════════════════════════════════════════════════════════

class _SectionTeeWriter:
    """
    Context manager that, while active, additionally mirrors all stdout (which
    is already being tee'd to the main report by an outer ``_TeeWriter``) to a
    dedicated per-section file.

    The outer ``_TeeWriter`` must already be installed as ``sys.stdout`` before
    this context manager is entered.  This class simply adds an extra file
    target by wrapping the current ``sys.stdout``.

    Usage::

        with _TeeWriter(report_path):
            with _SectionTeeWriter(section_path):
                print("goes to console + main report + section file")
    """

    def __init__(self, filepath: str, encoding: str = 'utf-8') -> None:
        self._filepath = filepath
        self._encoding = encoding
        self._file: Optional[io.TextIOWrapper] = None
        self._previous_stdout = None  # the _TeeWriter instance

    def __enter__(self) -> '_SectionTeeWriter':
        os.makedirs(os.path.dirname(self._filepath) or '.', exist_ok=True)
        self._file = open(self._filepath, 'w', encoding=self._encoding)
        self._previous_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._previous_stdout
        if self._file:
            self._file.close()
            self._file = None

    # --- file-like interface --------------------------------------------------

    def write(self, text: str) -> int:
        # Forward to the outer tee (which writes to console + main report)
        self._previous_stdout.write(text)
        # Also write to this section's own file
        if self._file:
            self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._previous_stdout.flush()
        if self._file:
            self._file.flush()

    @property
    def encoding(self) -> str:
        return self._encoding


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION TEE WRITER — additionally mirrors one section to its own file
# ═══════════════════════════════════════════════════════════════════════════════

class _SectionTeeWriter:
    """
    Context manager that, while nested inside a ``_TeeWriter``, additionally
    writes one analysis section to its own dedicated text file.

    The current ``sys.stdout`` (which is already a ``_TeeWriter`` writing to the
    main report) is wrapped so that every write also goes to the per-section file.

    Usage::

        with _TeeWriter(main_report_path):
            with _SectionTeeWriter(section_file_path):
                print("hello")   # → console, main report AND section file
    """

    def __init__(self, filepath: str, encoding: str = 'utf-8') -> None:
        self._filepath = filepath
        self._encoding = encoding
        self._file: Optional[io.TextIOWrapper] = None
        self._previous_stdout = None

    def __enter__(self) -> '_SectionTeeWriter':
        os.makedirs(os.path.dirname(self._filepath) or '.', exist_ok=True)
        self._file = open(self._filepath, 'w', encoding=self._encoding)
        self._previous_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._previous_stdout
        if self._file:
            self._file.close()
            self._file = None

    # --- file-like interface --------------------------------------------------

    def write(self, text: str) -> int:
        # Forward to whatever was stdout before us (the _TeeWriter, which handles
        # both console and main report).
        self._previous_stdout.write(text)
        if self._file:
            self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._previous_stdout.flush()
        if self._file:
            self._file.flush()

    @property
    def encoding(self) -> str:
        return self._encoding