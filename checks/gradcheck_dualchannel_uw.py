import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import numpy as np
from dualchannel_uw import DualChannelUW
rng=np.random.RandomState(0); m,n,k=30,20,4
se=(rng.rand(m,n)<.2)*1; ind=(rng.rand(m,n)<.1)*1; W=(rng.rand(m,n)<.85)*1.
A=rng.rand(m,m);A=(A+A.T)/2;B=rng.rand(n,n);B=(B+B.T)/2
for name,kw in [('uniform',dict(alpha_unk=1.0)),('per-channel+drug',dict(alpha_unk=(0.5,2.0),scheme='drug')),('term -0.5 base target',dict(alpha_unk=2.0,scheme='term',expo=-0.5,unk_target='base')),('neighbour weights',dict(alpha_unk=1.0,scheme='drug',nb_strength=1.0)),('squared',dict(alpha_unk=1.0,loss='squared'))]:
    kw={**dict(loss='logistic',contrast_weight=3.0,negative_weight=3),**kw}
    mod=DualChannelUW(num_factors=k,monitor_masked=True,max_iter=0,**kw)
    mod.num_drugs,mod.num_targets=m,n; mod._drugMat=A; mod.set_channels(W,se,ind); mod.construct_neighborhood(A,B); mod.T=mod.Y1-mod.Y2
    mod.U=rng.normal(size=(m,k))*.6;mod.V=rng.normal(size=(n,k))*.6;mod.w1=rng.normal(size=k)*.4+1;mod.w2=rng.normal(size=k)*.4+1
    mod.dU=[np.zeros((m,k))]*2; mod.dV=[np.zeros((n,k))]*2
    J=lambda:-mod.calc_loss(); g=mod._grads(("U","V","w"))
    def num(arr,idx,eps=1e-6):
        o=arr[idx];arr[idx]=o+eps;a=J();arr[idx]=o-eps;b=J();arr[idx]=o;return (a-b)/(2*eps)
    errs=[abs(g[key][idx]-num(arr,idx)) for key,arr in [('U',mod.U),('V',mod.V)] for idx in [(0,0),(5,2),(12,3)]]
    errs+=[abs(g[key][q]-num(arr,(q,))) for key,arr in [('w1',mod.w1),('w2',mod.w2)] for q in range(k)]
    tot=float(mod.R.sum()); unkw=[float((mod.Rch[c]-mod.R).sum()) for c in range(2)]
    print(name,'max err %.2e'%max(errs),'unknown/labelled weight per channel',[round(u/tot,3) for u in unkw])
