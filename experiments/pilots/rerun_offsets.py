import sys,warnings; warnings.simplefilter("ignore"); import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); import paths
import run_pilot as rp, pandas as pd
from multiprocessing import Pool
rp.PRES=[p for p in rp.PRES if p[0].startswith("channel offsets")]
if __name__=="__main__":
    with Pool(2) as p: res=[r for rows in p.imap_unordered(rp.presence_job,[(c,f) for c in("CVS2","CVS3") for f in (0,1,2)]) for r in rows]
    pd.DataFrame(res).to_csv(paths.out("pilot_presence_offsets.csv"),index=False); print("done")
