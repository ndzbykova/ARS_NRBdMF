"""
Locations used by every script in this repository.

This repository adds the dual-channel and frequency models to the original NRBdMF code
(https://github.com/mizuno-group/NRBdMF). The original repository supplies nrbdmf.py, Representative_Methods/,
_utils/ and Data/ (the SIDER matrices, similarity matrices and the CVS cross-validation splits).

Point NRBDMF_ROOT at a clone of the original repository:
    export NRBDMF_ROOT=/path/to/NRBdMF
If the variable is not set, ./NRBdMF and ../NRBdMF are tried.

Files we generate (frequency table, random-pairs split CVS1) are written into <NRBDMF_ROOT>/Data/.
Run outputs go to ./outputs (override with DUALCHANNEL_OUT).
"""
import os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def _find_root():
    cands = [os.environ.get("NRBDMF_ROOT"), os.path.join(ROOT, "NRBdMF"), os.path.join(os.path.dirname(ROOT), "NRBdMF")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "nrbdmf.py")):
            return os.path.abspath(c)
    raise RuntimeError("Original NRBdMF repository not found. Clone https://github.com/mizuno-group/NRBdMF and set "
                       "NRBDMF_ROOT=/path/to/NRBdMF (it must contain nrbdmf.py and Data/).")


NRBDMF_ROOT = _find_root()
BASE = NRBDMF_ROOT                                   # name used by the original-style scripts
OUT = os.environ.get("DUALCHANNEL_OUT", os.path.join(ROOT, "outputs"))

for p in (NRBDMF_ROOT, os.path.join(ROOT, "experiments", "pilots"), os.path.join(ROOT, "experiments"), os.path.join(ROOT, "models"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)                        # ours first, original last


def data(rel):
    """Path inside the original repository's Data/ folder."""
    return os.path.join(NRBDMF_ROOT, "Data", rel)


def out(name=""):
    """Path inside the output folder (created on demand)."""
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)
