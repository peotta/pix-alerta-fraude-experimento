"""Resumo descritivo dos resultados. Uso: exp_resumo.py condicao|tabelas <caso> <pastas dos mundos...>
condicao: so a verificacao do melhor atributo isolado (Secao 5.3), feita antes de olhar as hipoteses.
tabelas: medias entre sementes [menor; maior] das medidas da Secao 5.5. E_0 e igual a C_0 por construcao."""
import sys,numpy as np
from exp_junta import carrega
modo,caso=sys.argv[1:3];R=carrega(caso,sys.argv[3:])
v=lambda q,m:np.array([np.nan if r['casos'][q][m] is None else r['casos'][q][m] for r in R],float)
if modo=='condicao':
    print(len(R),'sementes; atributos',[r['melhor_atributo'] for r in R]);print('positivos/teste',np.round([r['positivos_ref'] for r in R],5))
    for q in ('atributo','C_0','D_0'):print(q.ljust(9),'media %.3f'%v(q,'ap').mean(),v(q,'ap').round(3))
    for q in ('C_0','D_0'):x=v('atributo','ap')/v(q,'ap');print('atributo/'+q,'media %.2f maximo %.2f'%(x.mean(),x.max()))
    sys.exit()
for k in ('contas_treino','golpes_teste','linhas_retiradas','folha','treino_pos','pico_gb'):print(k,[r[k] for r in R])
print('linhas',[r['linhas']['teste'] for r in R])
M=('ap','ap_0-6h','ap_6-24h','ap_24h+','rev_0-6h','rev_6-24h','rev_24h+','prec_100','prec_200','alertas_dia','golpes_detectados','horas_ate_detectar','valor_na_rede')
for r in R:r['casos']['teto']=r['teto']
print('media'.ljust(18),*[m[:9].rjust(9) for m in M])
for q in R[0]['casos']:print(q.ljust(18),*['%9.3f'%np.nanmean(v(q,m)) for m in M],' ap[%.3f; %.3f]'%(v(q,'ap').min(),v(q,'ap').max()),'faltas',sum(int(np.isnan(v(q,m)).sum()) for m in M))
