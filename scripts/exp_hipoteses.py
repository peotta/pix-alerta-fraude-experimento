"""Testa H1, H2 e H3 como registradas na Secao 5.5 (versao 6b5d662), por diferencas de precisao media.
Intervalo de 95%: reamostragem de sementes e, dentro delas, de redes; os mesmos pesos valem para todas as configuracoes e faixas.
Uso: exp_hipoteses.py <caso> <reamostragens> <pastas dos mundos...>"""
import sys,itertools,numpy as np
from exp_final import ap
from exp_junta import carrega
FX={'':lambda i:i>-1e9,'0-6h':lambda i:i<=6,'24h+':lambda i:i>24}
def faixa(c,f):
    """Observacoes da faixa. A idade foi gravada com arredondamento de 0,1 h; as que caem na borda sao resolvidas pela precisao media exata gravada."""
    i=np.array(c['idade']);m=FX[f](i)
    if not f:return m
    k=np.flatnonzero(i==(6 if f=='0-6h' else 24));neg,pos=np.array(c['neg'],float),np.array(c['pos']);assert len(k)<=12
    def erro(v):
        x=m.copy();x[k]=v;return abs(ap(neg[x],np.ones(x.sum()),pos[x])-c['ap_'+f]),x
    return min((erro(list(v)) for v in itertools.product((True,False),repeat=len(k))),key=lambda e:e[0])[1]
def tabela(R,B,semente=7):
    g=np.random.default_rng(semente);ch=[(q,f) for q in R[0]['casos'] for f in FX];D=[];P=[]
    for r in R:
        n=sorted({z for q in r['casos'].values() for z in q['rede']});P.append(len(n));d=[]
        for q,f in ch:
            c=r['casos'][q];m=faixa(c,f);d.append((np.array(c['neg'],float)[m],np.searchsorted(n,c['rede'])[m],np.array(c['pos'])[m]))
        D.append(d)
    val=lambda s,w:[ap(a,w[z],p) for a,z,p in D[s]]
    m=np.mean([val(s,np.ones(P[s])) for s in range(len(R))],0);M=np.empty((B,len(ch)))
    for b in range(B):
        M[b]=np.mean([val(s,np.bincount(g.integers(0,P[s],P[s]),minlength=P[s]).astype(float)) for s in (g.integers(0,len(R),len(R)) if len(R)>1 else [0])],0)
    return {c:i for i,c in enumerate(ch)},m,M
if __name__=='__main__':
    R=carrega(sys.argv[1],sys.argv[3:]);ix,m,M=tabela(R,int(sys.argv[2]))
    for (q,f),i in ix.items():   # confere com o que exp_final gravou
        assert abs(m[i]-np.mean([r['casos'][q]['ap'+('_'+f if f else '')] for r in R]))<1e-9,(q,f)
    def mostra(nome,*termos):
        d=lambda v:sum(s*v[...,ix[q,f]] for s,q,f in termos);a,b=np.quantile(d(M),[.025,.975])
        print(nome.ljust(48),'%+.3f [%+.3f; %+.3f]'%(d(m),a,b),'apoiada' if a>0 else 'contrariada' if b<0 else 'inconclusiva')
    print(len(R),'sementes; caso',sys.argv[1]);tem=lambda q:(q,'') in ix
    dif=lambda a,b,f='',s=1:[(s,a,f),(-s,b,f)]
    mostra('H1a D-C, todas',*dif('D_0','C_0'));mostra('H1b (D-C 0-6h) - (D-C 24h+), todas',*dif('D_0','C_0','0-6h'),*dif('D_0','C_0','24h+',-1))
    for k in (10,25,50,100,250):
        if tem(f'E_{k}'):mostra(f'H2a E-C, {k} contas',*dif(f'E_{k}',f'C_{k}'))
    if tem('E_10'):mostra('H2b (E-C com 10) - (E-C com 250)',*dif('E_10','C_10'),*dif('E_250','C_250',s=-1))
    mostra('H3 D aceitas - D com rejeitadas, todas',*dif('D_0','Dr_0'));mostra('H3 E aceitas - E com rejeitadas, 50 contas',*dif('E_50','Er_50'))
