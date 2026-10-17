"""Data preparation for CariesXrays: archive parsing, extraction, patient grouping and splits.

The archives in ``base2/`` are read in place and never extracted by member path. Everything
this package writes goes to ``data/cariesxrays/``, the only contract shared with the annotator.
"""
