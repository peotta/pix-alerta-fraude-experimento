"""Medias, diferencas e intervalos de 95% (mesma reamostragem de sementes e redes para todos os casos). Uso: analisa.py <reamostragens> [sementes...]"""
import json,sys,pathlib,numpy as np
aqui=pathlib.Path(__file__).resolve().parent;B=int(sys.argv[1]);SE=[int(s) for s in sys.argv[2:]] or list(range(101,111));R=[json.load(open(aqui/'res'/f'{s}.json')) for s in SE];NB=8
def ap(neg,w,pos):
    c=np.cumsum(w);cu=c[np.searchsorted(pos,pos,side='right')-1];t=w.sum();return float((w*cu/np.maximum(cu+neg,1e-9)).sum()/t) if t else np.nan
SUB={'':lambda c:np.ones(len(c['vit']),bool),'|vitima':lambda c:c['vit']==1,'|so_mula':lambda c:c['vit']==0,'|mula_externa':lambda c:c['ext']==1}
ch=[];K=list(R[0]['casos'])
for k in K:
    if not k.startswith('local'):ch+=[(k,s) for s in (SUB if k.startswith('gb') else [''])]
    if k.startswith('gb') or k.startswith('local'):ch+=[(k,'|grandes'),(k,'|pequenas'),(k,'|inst')]
GR={'|grandes':range(3),'|pequenas':range(3,NB),'|inst':range(NB)};D=[];P=[]
for r in R:
    n=sorted(set(r['casos'][K[0]]['rede']));P.append(len(n));l=[]
    for k,s in ch:
        c={a:np.array(v) for a,v in r['casos'][k].items() if v is not None};pos=np.unique(-c['s'],return_inverse=True)[1];z=np.searchsorted(n,c['rede'])
        if s in GR:l.append([(c['negb'][m].astype(float),z[m],pos[m]) for b in GR[s] for m in [c['inst']==b] if m.any()])
        else:m=SUB[s](c);l.append([(c['neg'][m].astype(float),z[m],pos[m])])
    D.append(l)
def val(l,w):
    if len(l)==1:a,z,p=l[0];return ap(a,w[z],p)
    v=np.array([(ap(a,w[z],p),w[z].sum()) for a,z,p in l]);v=v[v[:,1]>0];return (v[:,0]*v[:,1]).sum()/v[:,1].sum()   # media das instituicoes, com peso dos positivos
Sx=np.array([[val(l,np.ones(P[i])) for l in d] for i,d in enumerate(D)]);g=np.random.default_rng(7);M=np.empty((B,len(ch)))
for b in range(B):M[b]=np.nanmean([[val(l,w) for l in D[s]] for s in g.integers(0,len(R),len(R)) for w in [np.bincount(g.integers(0,P[s],P[s]),minlength=P[s]).astype(float)]],0)
ix={k+s:i for i,(k,s) in enumerate(ch)};q=lambda v:np.nanquantile(v,[.025,.975]);print(len(R),'sementes');print('conferencia',[r.get('confere') for r in R])
print('--- niveis');[print(k.ljust(34),'%.3f [%.3f; %.3f]'%(Sx[:,i].mean(),*q(M[:,i]))) for k,i in ix.items()]
def dif(nome,*t):
    v=lambda X:sum(s*X[...,ix[k]] for s,k in t);print(nome.ljust(44),'%+.3f [%+.3f; %+.3f]  sementes>0: %d'%(v(Sx).mean(),*q(v(M)),(v(Sx)>0).sum()))
print('--- diferencas');PR=[('N1','N0'),('N2','N1'),('N3','N2'),('N3','N1')]
for a,b in PR+[('N4','N3'),('N4','N1')]:dif(f'gb base {a}-{b}',(1,'gb_base_'+a),(-1,'gb_base_'+b))
dif('gb base N0-C',(1,'gb_base_N0'),(-1,'gb_base_C'))
for m in ('gb_conc_','rf_base_'):[dif(f'{m}{a}-{b}',(1,m+a),(-1,m+b)) for a,b in PR]
for s in ('|vitima','|so_mula','|mula_externa','|grandes','|pequenas','|inst'):[dif(f'gb base {a}-{b} {s}',(1,'gb_base_'+a+s),(-1,'gb_base_'+b+s)) for a,b in PR]
for s in ('|grandes','|pequenas'):[dif(f'gb conc {a}-{b} {s}',(1,'gb_conc_'+a+s),(-1,'gb_conc_'+b+s)) for a,b in PR]
for s in ('|grandes','|pequenas','|inst'):
    [dif(f'local {a}-{b} {s}',(1,'local_base_'+a+s),(-1,'local_base_'+b+s)) for a,b in (('N2','N1'),('N3','N2'),('N3','N1'))];dif(f'N1 treino comum - local {s}',(1,'gb_base_N1'+s),(-1,'local_base_N1'+s))
print('--- falsos positivos por dia (avaliacoes) para alcancar 50% e 70% dos positivos')
for k in K:
    if k[:2]=='gb':print(k.ljust(14),[round(float(np.mean([np.sort(r['casos'][k]['neg'])[int(np.ceil(f*len(r['casos'][k]['neg'])))-1]/8 for r in R])),1) for f in (.5,.7)])
c=[r['casos']['gb_base_N1'] for r in R];print('positivos por semente %.0f; so de mula %.3f; de mula externa %.3f'%(np.mean([len(x['vit']) for x in c]),np.mean([1-np.mean(x['vit']) for x in c]),np.mean([np.mean(x['ext']) for x in c])))
print('positivos de treino por instituicao',np.mean([r['pos_treino_local'] for r in R],0).round(0))
