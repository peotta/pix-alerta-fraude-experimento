"""Medias, diferencas e intervalos de 95% (reamostragem de sementes e redes, a mesma para todos os casos). Uso: analisa.py <base|p9> <reamostragens>"""
import json,sys,pathlib,numpy as np
aqui=pathlib.Path(__file__).resolve().parent;modo,B=sys.argv[1],int(sys.argv[2]);SE=[s for s in range(101,111) if (aqui/'res'/f'{modo}_{s}.json').exists()]
R=[json.load(open(aqui/'res'/f'{modo}_{s}.json')) for s in SE];K=sorted(R[0]['casos'],key=lambda k:'_sem_' in k);NB=8
def ap(neg,w,pos):
    c=np.cumsum(w);cu=c[np.searchsorted(pos,pos,side='right')-1];t=w.sum();return float((w*cu/np.maximum(cu+neg,1e-9)).sum()/t) if t else np.nan
SUB={'':lambda c:np.ones(len(c['vit']),bool),'|vitima':lambda c:c['vit']==1,'|so_mula':lambda c:c['vit']==0,'|ate6h':lambda c:c['idade']<=6,'|6a24h':lambda c:(c['idade']>6)&(c['idade']<=24),'|mais24h':lambda c:c['idade']>24}
ch=[(k,s) for k in K for s in (['|inst'] if k.startswith('local') else SUB if k.startswith('gb') else [''])];D=[];P=[]
for r in R:
    n=sorted(set(r['casos'][K[0]]['rede']));P.append(len(n));l=[]
    for k,s in ch:
        c={a:np.array(v) for a,v in r['casos'][k].items() if v is not None};pos=np.unique(-c['s'],return_inverse=True)[1];z=np.searchsorted(n,c['rede'])
        if s=='|inst':l.append([(c['negb'][m].astype(float),z[m],pos[m]) for b in range(NB) for m in [c['inst']==b] if m.any()])
        else:m=SUB[s](c);l.append([(c['neg'][m].astype(float),z[m],pos[m])])
    D.append(l)
def val(l,w):
    if len(l)==1:a,z,p=l[0];return ap(a,w[z],p)
    v=np.array([(ap(a,w[z],p),w[z].sum()) for a,z,p in l]);v=v[v[:,1]>0];return (v[:,0]*v[:,1]).sum()/v[:,1].sum()
Sx=np.array([[val(l,np.ones(P[i])) for l in d] for i,d in enumerate(D)]);g=np.random.default_rng(7);M=np.empty((B,len(ch)))
for b in range(B):M[b]=np.nanmean([[val(l,w) for l in D[s]] for s in g.integers(0,len(R),len(R)) for w in [np.bincount(g.integers(0,P[s],P[s]),minlength=P[s]).astype(float)]],0)
ix={k+s:i for i,(k,s) in enumerate(ch)};q=lambda v:np.nanquantile(v,[.025,.975]);print(modo,len(R),'sementes',SE,'reamostragens',B)
print('--- conferencia');[print(s,r.get('confere')) for s,r in zip(SE,R)]
print('--- niveis');[print(k.ljust(24),'%.3f [%.3f; %.3f]'%(Sx[:,i].mean(),*q(M[:,i]))) for k,i in ix.items()]
def dif(nome,*t):
    if any(k not in ix for _,k in t):return
    v=lambda X:sum(s*X[...,ix[k]] for s,k in t);print(nome.ljust(46),'%+.3f [%+.3f; %+.3f]  sementes>0: %d'%(v(Sx).mean(),*q(v(M)),(v(Sx)>0).sum()))
print('--- diferencas')
for m in ('gb_','gb_sem_','rf_'):
    for s in (SUB if m!='rf_' else ['']):
        for a,b in [('N2_h2','N2_0'),('N4_0','C'),('N4_h2','C'),('N4_h2','N4_0'),('N1_h2','N1_0'),('N2_0','N1_0'),('N2_h2','N1_h2'),('N3_0','N1_0'),('N3_h2','N1_h2'),('N4_h2','N1_h2')]:dif(f'{m}{a} - {b} {s}',(1,m+a+s),(-1,m+b+s))
    dif(m+'ganho da consulta com menos sem rastreamento',(1,m+'N2_h2'),(-1,m+'N1_h2'),(-1,m+'N2_0'),(1,m+'N1_0'))
for a,b in [('h1','0'),('h3','0'),('v2','0'),('h2','h1'),('h3','h2')]:dif(f'gb_N4_{a} - N4_{b}',(1,'gb_N4_'+a),(-1,'gb_N4_'+b))
dif('local N2_h2 - N1_h2 |inst',(1,'local_N2_h2|inst'),(-1,'local_N1_h2|inst'))
print('--- falsos positivos por dia para alcancar 50% e 70% dos positivos')
def fp(neg,w,f):c=np.cumsum(w);return neg[np.searchsorted(c,f*c[-1])]/8
gB=np.random.default_rng(7);FP={k:np.empty((B,2)) for k in K if k.startswith('gb')};N=[sorted(set(r['casos'][K[0]]['rede'])) for r in R]
Q=[{k:(np.sort(np.array(r['casos'][k]['neg'],float)),np.searchsorted(n,np.array(r['casos'][k]['rede'])[np.argsort(r['casos'][k]['neg'],kind='stable')])) for k in FP} for r,n in zip(R,N)]
for b in range(B):
    e=[(s,np.bincount(gB.integers(0,P[s],P[s]),minlength=P[s]).astype(float)) for s in gB.integers(0,len(R),len(R))]
    for k in FP:FP[k][b]=np.mean([[fp(Q[s][k][0],w[Q[s][k][1]],f) for f in (.5,.7)] for s,w in e],0)
for k in FP:p_=np.mean([[fp(Q[s][k][0],np.ones(len(Q[s][k][0])),f) for f in (.5,.7)] for s in range(len(R))],0);print(k.ljust(10),'50%%: %.1f [%.1f; %.1f]   70%%: %.1f [%.1f; %.1f]'%(p_[0],*q(FP[k][:,0]),p_[1],*q(FP[k][:,1])))
for a,b in (('gb_N4_h2','gb_N4_0'),('gb_N2_h2','gb_N1_h2'),('gb_N2_0','gb_N1_0'),('gb_sem_N4_h2','gb_sem_N4_0')):
    if a in FP and b in FP:print('70%% %s - %s: [%.1f; %.1f]'%(a,b,*q(FP[a][:,1]-FP[b][:,1])))
print('--- descricao (media das sementes)');d=[r['desc'] for r in R]
for k,v in d[0].items():
    print(k,{a:({x:round(float(np.mean([e[k][a][x] for e in d])),4) for x in w} if isinstance(w,dict) else round(float(np.mean([e[k][a] for e in d])),1)) for a,w in v.items()} if isinstance(v,dict) else np.mean([e[k] for e in d]))
