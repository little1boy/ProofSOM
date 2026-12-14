# -*- coding: utf-8 -*-
"""nsl_lib.py — shared helpers for the NSL-KDD line.

The three-dataset evaluation imports this module for load_examples_from_file.
The remaining entries belong to the NSL-KDD experiments and are not used by the
IoT pipeline; they raise NotImplementedError when called.
"""

import json


def load_examples_from_file(path):
    """Read the reference example file.

    Returns a list whose entries look like {"values": [...], "category": "DoS"}.
    A dict of the form {"examples": [...]} is accepted as well. Missing fields
    raise ValueError rather than being silently repaired.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("examples", [])
    if not isinstance(data, list):
        raise ValueError("example file should hold a list, got %s" % type(data).__name__)
    for i, e in enumerate(data):
        if not isinstance(e, dict) or "values" not in e or "category" not in e:
            raise ValueError("entry %d lacks values or category" % i)
    return data


def _missing(name):
    raise NotImplementedError(
        "nsl_lib.%s belongs to the NSL-KDD experiments and is not used by the "
        "IoT pipeline" % name
    )


# ---- NSL-KDD experiments ----
FEATURES = []


def load_nsl(*a, **k):
    _missing("load_nsl")


def sample_eval(*a, **k):
    _missing("sample_eval")


def sample_examples(*a, **k):
    _missing("sample_examples")


def build_request(*a, **k):
    _missing("build_request")


def build_request_qev(*a, **k):
    _missing("build_request_qev")


def compute_novel(*a, **k):
    _missing("compute_novel")


def ece_from(*a, **k):
    _missing("ece_from")
