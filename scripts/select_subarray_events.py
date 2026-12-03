"""Backward-compatible wrapper for ``ctlearn.tools.select_subarray_events``."""

from ctlearn.tools.select_subarray_events import SelectSubarrayEvents, main

__all__ = [
    "SelectSubarrayEvents",
    "main",
]

if __name__ == "__main__":
    main()
