"""Convert the PEDANTIC dataset pickle into plain JSONL without executing arbitrary code.

The upstream file is a pickle of pydantic models. Unpickling normally imports and calls whatever
the stream names, so we use a restricted Unpickler: every class from the `pedantic` package is
mapped to an inert attribute bag, and only a short allow-list of stdlib callables is permitted.

Usage: python -I scripts/convert_pedantic.py data/raw/pedantic/dataset.pkl data/processed/pedantic.jsonl
"""

import copyreg
import datetime
import json
import pickle
import sys
from pathlib import Path


class Bag:
    """Stand-in for any pedantic class: stores state, never runs upstream code."""

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        obj._args = args
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self._state = state


def bag_factory(name):
    # Enum members are pickled as a call cls(value): return the value itself.
    if name.endswith("Enum"):
        return lambda value: value
    return type(name, (Bag,), {})


ALLOWED = {
    ("copyreg", "_reconstructor"): copyreg._reconstructor,
    ("copyreg", "__newobj__"): copyreg.__newobj__,
    ("builtins", "object"): object,
    ("builtins", "set"): set,
    ("builtins", "frozenset"): frozenset,
    ("builtins", "dict"): dict,
    ("builtins", "list"): list,
    ("datetime", "datetime"): datetime.datetime,
    ("datetime", "date"): datetime.date,
    ("datetime", "timezone"): datetime.timezone,
    ("datetime", "timedelta"): datetime.timedelta,
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pedantic"):
            return bag_factory(name)
        if (module, name) in ALLOWED:
            return ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def plain(obj):
    if isinstance(obj, Bag):
        state = getattr(obj, "_state", None)
        if isinstance(state, dict) and "__dict__" in state:
            state = state["__dict__"]
        if isinstance(state, tuple) and state and isinstance(state[0], dict):
            state = state[0].get("__dict__", state[0])
        return plain(state)
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [plain(v) for v in obj]
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    return obj


def main(src, dst):
    with open(src, "rb") as fp:
        samples = SafeUnpickler(fp).load()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    apps = {}
    for sample in samples.values():
        s = plain(sample)
        app = s["application"]
        apps.setdefault(app["number"], app)
    with open(dst, "w") as out:
        for app in apps.values():
            out.write(json.dumps(app) + "\n")
    print(f"samples={len(samples)} applications={len(apps)} -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
