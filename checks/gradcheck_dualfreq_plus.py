import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import numpy as np, pandas as pd
from dualfreq import DualChannelFreq
from dualfreq_plus import DualChannelFreqPlus
rng=np.random.RandomState(1)
m,n,k=30,20,4
se=(rng.rand(m,n)<.2)*1; ind=(rng.rand(m,n)<.08)*1
W=(rng.rand(m,n)<.85)*1.
A=rng.rand(m,m);A=(A+A.T)/2;B=rng.rand(n,n);B=(B+B.T)/2
# observations: mix of point-like, finite ranges, open-ended intervals
ii,jj=np.where(se==1); sel=rng.rand(len(ii))<.7; ii,jj=ii[sel],jj[sel]
rep=rng.randint(1,4,size=len(ii)); I=np.repeat(ii,rep); J=np.repeat(jj,rep)
c=10**rng.uniform(-4,-0.5,size=len(I)); w=np.where(rng.rand(len(I))<.3,0.02,rng.uniform(.1,1,size=len(I)))
lo=c/(1+w); hi=np.minimum(c*(1+w),1.0)
lo[rng.rand(len(I))<.2]=0.0; hi[rng.rand(len(I))<.2]=1.0
obs=pd.DataFrame(dict(i=I,j=J,lo=lo,hi=hi))
for LOSS in ('logistic','squared'):
  pass
LOSS = sys.argv[1] if len(sys.argv) > 1 else 'logistic'
UW = dict(alpha_unk=1.0, scheme='drug') if 'uw' in sys.argv else {}   # 'uw' -> also check weighted unknown cells   # usage: python gradcheck_dualfreq_plus.py [logistic|squared] [uw]
for lik,extra in [('interval',dict(offsets='learned',sigma_offsets=True,lambda_off=0.8,w3_target=0.0,lambda_w3=3.0)),('interval',dict(offsets='learned',sigma_offsets=True,lambda_off=0.8,w3_target=0.0,lambda_w3=3.0)),('midpoint',dict(offsets='learned',sigma_offsets=True,lambda_off=0.8)),('interval',dict(offsets='fixed',sigma_offsets=True,lambda_off=1.0,w3_target=0.0,lambda_w3=5.0))]:
    mod=DualChannelFreqPlus(contrast_weight=3.0,loss=LOSS,num_factors=k,monitor_masked=True,positive_weight=2,freq_weight=1.7,likelihood=lik,max_iter=0,**UW,**extra)
    mod.num_drugs,mod.num_targets=m,n; mod.W=W
    mod.set_channels(W,se,ind); mod.T=mod.Y1-mod.Y2; mod.construct_neighborhood(A,B); mod._set_freq_data(obs)
    mod.r=rng.normal(size=m)*.3 if extra.get('offsets')=='learned' else mod.r; mod.c=rng.normal(size=n)*.3 if extra.get('offsets')=='learned' else mod.c; mod.s_off=rng.normal(size=m)*.3 if extra.get('sigma_offsets') else mod.s_off; mod.t_off=rng.normal(size=n)*.3 if extra.get('sigma_offsets') else mod.t_off
    mod.U=rng.normal(size=(m,k))*.7;mod.V=rng.normal(size=(n,k))*.7
    mod.w1,mod.w2,mod.w3,mod.w4=[rng.normal(size=k)*.5+1 for _ in range(4)]; mod.a=.3; mod.b=-.4
    J=lambda:-mod.calc_loss()
    def num(get,set_,eps=1e-6):
        o=get();set_(o+eps);a_=J();set_(o-eps);b_=J();set_(o);return (a_-b_)/(2*eps)
    g=mod._grads(mod._freq_eval(),("U","V","heads")); errs={}
    for name in ['U','V','w1','w2','w3','w4']:
        arr=getattr(mod,name); e=0
        idxs=[(0,0),(5,2),(12,3)] if arr.ndim==2 else [(q,) for q in range(k)]
        for idx in idxs:
            def get(): return arr[idx]
            def set_(v): arr[idx]=v
            e=max(e,abs(g[name][idx]-num(get,set_)))
        errs[name]=e
    for name in [q for q in ['r','c','s_off','t_off'] if (q in ('r','c') and extra.get('offsets')=='learned') or (q in ('s_off','t_off') and extra.get('sigma_offsets'))]:
        key={'s_off':'s','t_off':'t'}.get(name,name); arr=getattr(mod,name); errs[name]=max(abs(g[key][i]-num(lambda:arr[i],lambda v,i=i:arr.__setitem__(i,v))) for i in [0,3,7])
    for name in ['a','b']:
        errs[name]=abs(g[name]-num(lambda:getattr(mod,name),lambda v:setattr(mod,name,v)))
    print(lik,list(extra.keys()),'obs',mod.n_freq_obs,'pairs',mod.n_freq_pairs,'open-lower',int(np.isinf(mod.zl).sum()),'open-upper',int(np.isinf(mod.zh).sum()),'max err',max(errs.values()),errs)
