import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
import numpy as np
from dualchannel import DualChannelMF
rng=np.random.RandomState(0)
m,n,k=30,20,4
se=(rng.rand(m,n)<.15)*1; ind=(rng.rand(m,n)<.08)*1
W=(rng.rand(m,n)<.8)*1.
A=rng.rand(m,m);A=(A+A.T)/2;B=rng.rand(n,n);B=(B+B.T)/2
mod=DualChannelMF(num_factors=k,monitor_masked=True,positive_weight=2,negative_weight=.5,max_iter=0)
mod.num_drugs,mod.num_targets=m,n
mod.set_channels(W,se,ind); mod.construct_neighborhood(A,B)
mod.U=rng.normal(size=(m,k));mod.V=rng.normal(size=(n,k));mod.w1=rng.normal(size=k);mod.w2=rng.normal(size=k)
J=lambda:-mod.calc_loss()
def num(arr,idx,eps=1e-6):
    o=arr[idx];arr[idx]=o+eps;a=J();arr[idx]=o-eps;b=J();arr[idx]=o;return (a-b)/(2*eps)
gU=mod.deriv(True);gV=mod.deriv(False);g1,g2=mod.deriv_w()
print('dU',max(abs(gU[i,j]-num(mod.U,(i,j))) for i,j in [(0,0),(5,2),(12,3)]))
print('dV',max(abs(gV[i,j]-num(mod.V,(i,j))) for i,j in [(0,0),(5,2),(12,3)]))
print('dw1',max(abs(g1[i]-num(mod.w1,(i,))) for i in range(k)),'dw2',max(abs(g2[i]-num(mod.w2,(i,))) for i in range(k)))
