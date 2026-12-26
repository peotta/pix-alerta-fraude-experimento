"""Comparacao fora do plano, feita depois de ver os resultados: niveis N2 e N3 contra a rede inteira sem alerta (C)."""
import json,pathlib,numpy as np
r_=pathlib.Path(__file__).resolve().parent/'res';R=[json.load(open(r_/f'{s}.json'))['casos'] for s in range(101,111)];Q=['C','N2','N3'];g=np.random.default_rng(7)
def ap(n,w,p):c=np.cumsum(w);cu=c[np.searchsorted(p,p,side='right')-1];return (w*cu/np.maximum(cu+n,1e-9)).sum()/w.sum()
D=[]
for r in R:
    n=sorted(set(r['gb_base_C']['rede']));D.append((len(n),[(np.array(c['neg'],float),np.searchsorted(n,c['rede']),np.unique(-np.array(c['s']),return_inverse=True)[1]) for q in Q for c in [r['gb_base_'+q]]]))
v=lambda i,w:[ap(a,w[z],p) for a,z,p in D[i][1]]
S=np.array([v(i,np.ones(D[i][0])) for i in range(10)]);M=np.array([np.mean([v(i,np.bincount(g.integers(0,D[i][0],D[i][0]),minlength=D[i][0]).astype(float)) for i in g.integers(0,10,10)],0) for _ in range(1000)])
for j in (1,2):d=M[:,j]-M[:,0];print(Q[j]+'-C','%+.3f [%+.3f; %+.3f]'%((S[:,j]-S[:,0]).mean(),*np.quantile(d,[.025,.975])),'sementes>0:',(S[:,j]>S[:,0]).sum())
