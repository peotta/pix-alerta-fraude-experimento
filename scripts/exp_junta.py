"""Junta os casos de varias sementes: media e intervalo de 95% por reamostragem de sementes e, dentro delas, de redes.
Uso: exp_junta.py <caso, ex. r0.05_a10_p0.5> <pastas dos mundos...>"""
import sys,json,pathlib,numpy as np
from exp_final import ap
B=1000
def carrega(caso,pastas):return [json.load(open(pathlib.Path(p)/caso/'final.json')) for p in pastas]
def boot(R,nomes,B=B,semente=7):
    g=np.random.default_rng(semente);nr=[sorted({z for q in r['casos'].values() for z in q['rede']}) for r in R]
    D=[{q:(np.array(r['casos'][q]['neg'],float),np.searchsorted(n,r['casos'][q]['rede']),np.array(r['casos'][q]['pos'])) for q in nomes} for r,n in zip(R,nr)]
    M=np.empty((B,len(nomes)))
    for b in range(B):
        S=g.integers(0,len(R),len(R)) if len(R)>1 else [0];l=[]
        for s in S:
            w=np.bincount(g.integers(0,len(nr[s]),len(nr[s])),minlength=len(nr[s])).astype(float)
            l.append([ap(D[s][q][0],w[D[s][q][1]],D[s][q][2]) for q in nomes])
        M[b]=np.mean(l,0)
    return M,np.array([np.mean([r['casos'][q]['ap'] for r in R]) for q in nomes])
if __name__=='__main__':
    R=carrega(sys.argv[1],sys.argv[2:]);nomes=list(R[0]['casos']);M,m=boot(R,nomes);ix={q:i for i,q in enumerate(nomes)};ic=lambda v:'[%.3f; %.3f]'%tuple(np.quantile(v,[.025,.975]))
    for q in nomes:print(q.ljust(18),'%.3f'%m[ix[q]],ic(M[:,ix[q]]))
    print('--- diferencas para C com o mesmo treino')
    for q in nomes:
        k=q.split('_')[-1]
        if '_' in q and k.isdigit() and not q.startswith('C'):c=ix['C_'+k];print(q.ljust(18),'%+.3f'%(m[ix[q]]-m[c]),ic(M[:,ix[q]]-M[:,c]))
