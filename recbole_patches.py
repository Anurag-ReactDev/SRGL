"""
recbole_patches.py — compatibility shims for running RecBole 1.2.0 on modern
PyTorch / NumPy / SciPy.

RecBole 1.2.0 predates several breaking changes:
  * PyTorch >= 2.6 defaults torch.load(weights_only=True), which rejects RecBole's
    pickled config/dataset checkpoints.
  * NumPy 2.0 removed np.float_, np.int_ aliases used internally.
  * SciPy removed scipy.sparse.dok_matrix._update, used during adjacency building.

Import and call apply_patches() BEFORE importing anything from recbole. A module-level
guard prevents double-patching (which would cause infinite recursion on torch.load).
"""

import numpy as np

_PATCHED = False


def apply_patches():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # --- NumPy 2.0 removed aliases ---
    for name, target in [("float_", np.float64), ("int_", np.int64),
                         ("bool_", np.bool_), ("object_", np.object_)]:
        if not hasattr(np, name):
            setattr(np, name, target)

    # --- PyTorch >= 2.6 weights_only default ---
    import torch
    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        # RecBole checkpoints contain non-tensor objects (Config, Dataset);
        # force the pre-2.6 behaviour.
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load

    # --- SciPy dok_matrix._update removal (only patch if missing) ---
    try:
        import scipy.sparse as sp
        if not hasattr(sp.dok_matrix, "_update"):
            def _update(self, data):
                dict.update(self, data)
            sp.dok_matrix._update = _update
    except Exception:
        pass


if __name__ == "__main__":
    apply_patches()
    print("RecBole compatibility patches applied.")
