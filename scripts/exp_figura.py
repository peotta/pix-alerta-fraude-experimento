"""Intervalos para a figura e comparacoes complementares (nao registradas) da Secao 6. Mesma reamostragem de exp_hipoteses.py.
Uso: exp_figura.py <caso> <reamostragens> <pastas dos mundos...>"""
import sys,numpy as np,exp_hipoteses as e
from exp_junta import carrega
velha=e.faixa
def faixa(c,f):
    if f!='6-24h':return velha(c,f)
    return ~(velha(c,'0-6h')|velha(c,'24h+'))
e.faixa=faixa;e.FX['6-24h']=None
R=carrega(sys.argv[1],sys.argv[3:]);Q=['A_0','B_0','C_0','D_0','Dr_0']+[f'{q}_{k}' for k in (10,25,50,100,250) for q in ('C','D','E','Er')]
for r in R:r['casos']={q:r['casos'][q] for q in Q}
ix,m,M=e.tabela(R,int(sys.argv[2]))
for (q,f),i in ix.items():assert abs(m[i]-np.mean([r['casos'][q]['ap'+('_'+f if f else '')] for r in R]))<1e-9,(q,f)
def p(n,v,w):a,b=np.quantile(w,[.025,.975]);print(n.ljust(26),'%+.3f %+.3f %+.3f'%(v,a,b))
for q in Q:p(q,m[ix[q,'']],M[:,ix[q,'']])
D=lambda n,a,b,f='':p(n,m[ix[a,f]]-m[ix[b,f]],M[:,ix[a,f]]-M[:,ix[b,f]])
for f in e.FX:D('D-C '+f,'D_0','C_0',f);D('Dr-C '+f,'Dr_0','C_0',f)
D('B-A','B_0','A_0');D('C-B','C_0','B_0')
for k in (10,25,50,100,250):D(f'D-C {k}',f'D_{k}',f'C_{k}');D(f'D-E {k}',f'D_{k}',f'E_{k}');D(f'Er-C {k}',f'Er_{k}',f'C_{k}')
