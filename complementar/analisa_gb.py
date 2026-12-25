"""Gradient boosting: medias e intervalos de 95%, com a floresta aleatoria nas mesmas reamostras de sementes e redes. Uso: analisa_gb.py <reamostragens>"""
import json,sys,numpy as np
def ap(neg,w,pos):
    c=np.cumsum(w);cu=c[np.searchsorted(pos,pos,side='right')-1];return float((w*cu/np.maximum(cu+neg,1e-9)).sum()/w.sum())
B=int(sys.argv[1]);SE=range(101,111);G=[json.load(open(f'res_gb/{s}.json')) for s in SE];F=[json.load(open(f'res/{s}.json')) for s in SE]
FX={'':lambda i:i>-1e9,'|0-6h':lambda i:i<=6,'|24h+':lambda i:i>24}
ch=[('gb_'+q,f) for q in G[0]['casos'] for f in (FX if q[5:] in('C','D') else [''])]+[('rf_'+p+q,'') for p in ('orig_','corr_') for q in ('C','D')]
D=[];P=[]
for g_,f_ in zip(G,F):
    C={**{'gb_'+k:v for k,v in g_['casos'].items()},**{'rf_'+k:v for k,v in f_['casos'].items()}}
    n=sorted({z for q,_ in ch for z in C[q]['rede']});P.append(len(n));l=[]
    for q,f in ch:c=C[q];m=FX[f](np.array(c['idade']));l.append((np.array(c['neg'],float)[m],np.searchsorted(n,c['rede'])[m],np.array(c['pos'])[m]))
    D.append(l)
S=np.array([[ap(a,np.ones(len(a)),p) for a,z,p in d] for d in D]);m=S.mean(0);g=np.random.default_rng(7);M=np.empty((B,len(ch)))
for b in range(B):M[b]=np.mean([[ap(a,w[z],p) for a,z,p in D[s]] for s in g.integers(0,10,10) for w in [np.bincount(g.integers(0,P[s],P[s]),minlength=P[s]).astype(float)]],0)
ix={q+f:i for i,(q,f) in enumerate(ch)};print('iteracoes escolhidas',{k:[r['its'][k][0] for r in G] for k in G[0]['its']})
for q,i in ix.items():print(q.ljust(20),'%.3f [%.3f; %.3f]'%(m[i],*np.quantile(M[:,i],[.025,.975])))
def dif(nome,*t):
    v=lambda X:sum(s*X[...,ix[q]] for s,q in t);a,b=np.quantile(v(M),[.025,.975]);print(nome.ljust(44),'%+.3f [%+.3f; %+.3f]  sementes>0: %d'%(v(m),a,b,(v(S)>0).sum()))
for p in ('orig_','corr_'):
    for a,b in (('D','C'),('D','Dr'),('Dr','C'),('S7','C'),('S7','Dr'),('E50','C50'),('E50','Er50'),('Er50','C50')):dif(f'gb {p}{a}-{b}',(1,'gb_'+p+a),(-1,'gb_'+p+b))
    dif(f'gb {p}(D-C 0-6h)-(D-C 24h+)',(1,'gb_'+p+'D|0-6h'),(-1,'gb_'+p+'C|0-6h'),(-1,'gb_'+p+'D|24h+'),(1,'gb_'+p+'C|24h+'))
    for q in 'CD':dif(f'{p}{q}: gb - rf',(1,'gb_'+p+q),(-1,'rf_'+p+q))
    dif(f'{p}ganho D-C: gb - rf',(1,'gb_'+p+'D'),(-1,'gb_'+p+'C'),(-1,'rf_'+p+'D'),(1,'rf_'+p+'C'))
dif('gb C - rf D (orig)',(1,'gb_orig_C'),(-1,'rf_orig_D'))
