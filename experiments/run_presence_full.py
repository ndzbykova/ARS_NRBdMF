"""Full 10-fold presence run of the two new dual-channel variants (CVS2, CVS3). Reference models (paper NRBdMF,
NRLMF, original dual channel) are taken from results/per_fold_results.csv (same protocol, already run)."""
import sys,glob,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import pandas as pd
import run_pilot as rp
from multiprocessing import Pool
rp.PRES=[("Dual final (weight3+logistic+contrast3)", dict(negative_weight=3, loss="logistic", contrast_weight=3.0)),
         ("Dual weight3 only", dict(negative_weight=3))]
def job(a):
    rows=rp.presence_job(a)
    pd.DataFrame(rows).to_csv(paths.out(f"presfull_{a[0]}_{a[1]}.csv"),index=False); return a
if __name__=="__main__":
    with Pool(2) as p:
        for a in p.imap_unordered(job,[(c,f) for f in range(10) for c in ("CVS2","CVS3")]): print(a,flush=True)
    d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(paths.out("presfull_*.csv")))]); d.to_csv(paths.out("presence_full_new_models.csv"),index=False); print("done")
