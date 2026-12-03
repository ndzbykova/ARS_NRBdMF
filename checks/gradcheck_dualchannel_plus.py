import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import numpy as np
from dualchannel_plus import DualChannelPlus
rng=np.random.RandomState(0); m,n,k=30,20,4
se=(rng.rand(m,n)<.2)*1; ind=(rng.rand(m,n)<.1)*1; W=(rng.rand(m,n)<.85)*1.
A=rng.rand(m,m);A=(A+A.T)/2;B=rng.rand(n,n);B=(B+B.T)/2
for name,kw in [('contrast',dict(contrast_weight=1.5)),('logistic',dict(loss='logistic')),('delta',dict(delta_lambda=0.7,contrast_weight=1.0)),('delta+logistic',dict(delta_lambda=0.7,loss='logistic')),('logistic+contrast+weight',dict(loss='logistic',contrast_weight=3.0,negative_weight=3)),('weights',dict(positive_weight=1,negative_weight=5))]:
    mod=DualChannelPlus(num_factors=k,monitor_masked=True,max_iter=0,**{**dict(positive_weight=2,negative_weight=.5),**kw})
    mod.num_drugs,mod.num_targets=m,n; mod.set_channels(W,se,ind); mod.construct_neighborhood(A,B); mod.T=mod.Y1-mod.Y2
    mod.U=rng.normal(size=(m,k))*.6;mod.V=rng.normal(size=(n,k))*.6;mod.w1=rng.normal(size=k)*.4+1;mod.w2=rng.normal(size=k)*.4+1
    mod.dU=[rng.normal(size=(m,k))*.2 for _ in range(2)]; mod.dV=[rng.normal(size=(n,k))*.2 for _ in range(2)]
    J=lambda:-mod.calc_loss(); g=mod._grads(("U","V","w"))
    def num(arr,idx,eps=1e-6):
        o=arr[idx];arr[idx]=o+eps;a=J();arr[idx]=o-eps;b=J();arr[idx]=o;return (a-b)/(2*eps)
    errs=[]
    for key,arr in [('U',mod.U),('V',mod.V)]:
        for idx in [(0,0),(5,2),(12,3)]: errs.append(abs(g[key][idx]-num(arr,idx)))
    for key,arr in [('w1',mod.w1),('w2',mod.w2)]:
        for q in range(k): errs.append(abs(g[key][q]-num(arr,(q,))))
    if mod.delta_lambda is not None:
        for c in range(2):
            for idx in [(0,0),(7,1)]:
                errs.append(abs(g['dU'][c][idx]-num(mod.dU[c],idx))); errs.append(abs(g['dV'][c][(idx[0]%n,idx[1])]-num(mod.dV[c],(idx[0]%n,idx[1]))))
    print(name,'max err',max(errs))
