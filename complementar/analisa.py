"""Medias e intervalos de 95% das analises complementares (reamostragem de sementes e, dentro delas, de redes)."""
import json,glob,sys,numpy as np
def ap(neg,w,pos):
    c=np.cumsum(w);cu=c[np.searchsorted(pos,pos,side='right')-1];return float((w*cu/np.maximum(cu+neg,1e-9)).sum()/w.sum())
B=int(sys.argv[1]);R=[json.load(open(f)) for f in sorted(glob.glob('res/*.json'))];nomes=list(R[0]['casos'])
FX={'':lambda i:i>-1e9,'|0-6h':lambda i:i<=6,'|24h+':lambda i:i>24}
ch=[(q,'') for q in nomes]+[(q,f) for q in ('orig_C','orig_D','orig_S7','corr_C','corr_D','corr_Dr','corr_S7') for f in ('|0-6h','|24h+')]
D=[];P=[]
for r in R:
    n=sorted({z for c in r['casos'].values() for z in c['rede']});P.append(len(n));l=[]
    for q,f in ch:
        c=r['casos'][q];m=FX[f](np.array(c['idade']));l.append((np.array(c['neg'],float)[m],np.searchsorted(n,c['rede'])[m],np.array(c['pos'])[m]))
    D.append(l)
S=np.array([[ap(a,np.ones(len(a)),p) for a,z,p in d] for d in D]);m=S.mean(0);g=np.random.default_rng(7);M=np.empty((B,len(ch)))
for b in range(B):
    M[b]=np.mean([[ap(a,w[z],p) for a,z,p in D[s]] for s in g.integers(0,len(R),len(R)) for w in [np.bincount(g.integers(0,P[s],P[s]),minlength=P[s]).astype(float)]],0)
ix={q+f:i for i,(q,f) in enumerate(ch)}
print(len(R),'sementes')
for k in ('cont','n50','pos','amb','pos_prop'):print(k,[r[k] for r in R][:10])
tc=np.array([[r['cont'][k] for k in ('treino_orig','treino_corr','teste_orig','teste_corr')] for r in R]).mean(0);print('parte aceita (treino orig, corr, teste orig, corr)',(tc[:,0]/tc.sum(1)).round(3))
print('--- niveis')
for q,i in ix.items():print(q.ljust(20),'%.3f [%.3f; %.3f]'%(m[i],*np.quantile(M[:,i],[.025,.975])))
def dif(nome,*t):
    v=lambda X:sum(s*X[...,ix[q]] for s,q in t);a,b=np.quantile(v(M),[.025,.975]);x=v(S);print(nome.ljust(52),'%+.3f [%+.3f; %+.3f]  sementes>0: %d'%(v(m),a,b,(x>0).sum()))
d=lambda n,a,b:dif(n,(1,a),(-1,b))
print('--- diferencas')
for p in ('orig','corr'):
    d(p+' H1a D-C',p+'_D',p+'_C');dif(p+' H1b (D-C 0-6)-(D-C 24+)',(1,p+'_D|0-6h'),(-1,p+'_C|0-6h'),(-1,p+'_D|24h+'),(1,p+'_C|24h+'));d(p+' H3 D-Dr',p+'_D',p+'_Dr');d(p+' S7-C',p+'_S7',p+'_C');d(p+' S7-Dr',p+'_S7',p+'_Dr');d(p+' D-S7',p+'_D',p+'_S7')
for a,b in (('Dr','C'),('S0','D'),('SU','C'),('SU','Dr'),('SU','S7'),('A7','C'),('S7','A7'),('E50','C50'),('E50','Er50'),('E750','C50'),('E750','Er50'),('E50','E750'),('Er50','C50')):d(f'corr {a}-{b}','corr_'+a,'corr_'+b)
for f in ('|0-6h','|24h+'):d('corr S7-C'+f,'corr_S7'+f,'corr_C'+f);d('corr S7-Dr'+f,'corr_S7'+f,'corr_Dr'+f);d('corr D-C'+f,'corr_D'+f,'corr_C'+f)
for p in ('semamb','semcont','semambcont','conta'):
    for a,b in (('D','C'),('S7','C'),('Dr','C'),('S7','Dr'),('D','Dr')):d(f'{p} {a}-{b}',p+'_'+a,p+'_'+b)
