"""Carry the error limits of an object detector over to its successor.

The new threshold is chosen without labels: it keeps the number of boxes. A short audit then proves with few
labelled images that the limits still hold.
"""

from .audit import Audit, audit
from .boxes import errors_of_image, overlap, read_results, read_truth
from .rule import corrected_number, middle_of_window, number_of_boxes, safe_window, same_number

__version__ = "1.0.0"
__all__ = [
    "Audit",
    "audit",
    "corrected_number",
    "errors_of_image",
    "middle_of_window",
    "number_of_boxes",
    "overlap",
    "read_results",
    "read_truth",
    "safe_window",
    "same_number",
]
