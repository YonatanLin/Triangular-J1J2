"""Restart checkpoints of the factorized projection: the stages before the variational fit (the sector Slater
(i)MPS and the fit's starting state) are pickled to a directory as they finish. A rerun with the same inputs (a
cluster job that was held and restarted) loads them instead of rebuilding them, and gives the same projected state:
the pickled tensors are exact and the fit is deterministic (seeded starting environments).

Each stage is one file ``factorized_checkpoint_<stage>.pkl`` holding ``{"key": ..., "payload": ...}``. The key
lists the inputs the stage depends on, with a fingerprint of the correlation matrices (``matrix_fingerprint``,
compared to a relative tolerance, so rounding differences between machines do not invalidate it). A file whose key
does not match is ignored (and overwritten when the stage is rebuilt). Files are written to a temporary name and
renamed, so a job killed while writing leaves no truncated checkpoint.
"""
from __future__ import annotations

import glob
import os
import pickle

import numpy as np

CHECKPOINT_PREFIX = "factorized_checkpoint_"


def matrix_fingerprint(C):
    """Shape and a few rounding-robust invariants of a correlation matrix: trace, sum |C|^2 and a fixed random
    projection of the diagonal (what distinguishes fluxes, fillings and lattices)."""
    C = np.asarray(C)
    d = np.real(np.diag(C))
    w = np.random.default_rng(12345).standard_normal(d.size)
    return {"shape": list(C.shape), "trace": float(np.real(np.trace(C))), "norm2": float(np.sum(np.abs(C) ** 2)),
            "diag_proj": float(w @ d), "offdiag_proj": float(np.real(w @ (C @ w)))}


def _keys_match(a, b, rtol=1e-8, atol=1e-10):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_keys_match(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_keys_match(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))
        except (TypeError, ValueError):
            return False
    return a == b


class StageCheckpoint:
    """Pickled stages of one run in ``directory`` (None: checkpointing off, every load misses and saves do
    nothing)."""

    def __init__(self, directory):
        self.directory = directory
        self.loaded = []   # the stages taken from a checkpoint, for the diagnostics

    def path(self, stage):
        return os.path.join(self.directory, f"{CHECKPOINT_PREFIX}{stage}.pkl")

    def load(self, stage, key):
        """The payload saved for ``stage`` under a matching key, else None."""
        if self.directory is None or not os.path.exists(self.path(stage)):
            return None
        try:
            with open(self.path(stage), "rb") as f:
                saved = pickle.load(f)
        except Exception as error:   # a file from an incompatible version: rebuild the stage
            print(f"factorized checkpoint {self.path(stage)} unreadable ({error!r}), rebuilding the stage")
            return None
        if not _keys_match(saved.get("key"), key):
            print(f"factorized checkpoint {self.path(stage)} is of other inputs, rebuilding the stage "
                  f"(saved {saved.get('key')}, now {key})")
            return None
        print(f"factorized checkpoint: {stage} loaded from {self.path(stage)}", flush=True)
        self.loaded.append(stage)
        return saved["payload"]

    def save(self, stage, key, payload):
        if self.directory is None:
            return
        tmp = self.path(stage) + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"key": key, "payload": payload}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path(stage))
        print(f"factorized checkpoint: {stage} saved to {self.path(stage)}", flush=True)

    def get_or_build(self, stage, key, build):
        """The checkpointed payload of ``stage``, or ``build()`` (then saved)."""
        payload = self.load(stage, key)
        if payload is None:
            payload = build()
            self.save(stage, key, payload)
        return payload


def remove_checkpoints(directory):
    """Delete the stage files in ``directory`` (once the run's results are saved)."""
    if directory is None:
        return
    for path in glob.glob(os.path.join(glob.escape(directory), CHECKPOINT_PREFIX + "*.pkl")):
        os.remove(path)
