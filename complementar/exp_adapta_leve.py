"""Camada sobre a amostra do PixSim: contas legitimas de repasse rapido e contestacoes rejeitadas.
Uso: python adapta.py <semente> <fracao de contas PF com repasse legitimo>. Parametros HIPOTESE nao tem fonte publica."""
import sys,pathlib,numpy as np,pandas as pd
DAY=86400.;base=pathlib.Path(__file__).resolve().parents[1]
ACEITAS=0.17693          # BCB 2025, contestacoes aceitas / contestadas (data/calibration_targets.yaml do PixSim)
PARTE_REPASSE=0.5        # HIPOTESE: metade das rejeitadas recai em contas de repasse legitimo
TIPOS={'conta_propria':.4,'comercio':.4,'rateio':.2}  # HIPOTESE
ATRASO=(10.,1.2)         # HIPOTESE: mediana (min) e sigma do repasse legitimo; mula do PixSim: cerca de 5 min
DIAS_ATIVOS=8            # HIPOTESE: media de dias com repasse no mes
MAX_REJ=3                # maximo de contestacoes rejeitadas por conta de repasse; o excedente vai para outras contas
def adapta(seed,prev,pasta,atraso_med=10.,parte=PARTE_REPASSE,rot=None):
    o=pathlib.Path(pasta);USA=['tx_id','t','hour','sender','receiver','amount','is_new_counterparty','role','scenario_id','ring_id'];tx,fr,acc=[pd.read_parquet(o/f'{k}.parquet',columns=USA if k=='transacoes' else None) for k in ('transacoes','fraudes','contas')]
    r=np.random.default_rng([seed,int(prev*1e4),7]);tx['role']=tx.role.astype(str)
    pf=np.flatnonzero(((acc.type=='PF')&~acc.is_mule&~acc.is_exit).to_numpy());pj=np.flatnonzero(((acc.type=='PJ')&~acc.is_exit).to_numpy())
    vit=tx[tx.role=='victim_to_mule'];val=vit.amount.to_numpy()   # valores no mesmo padrao dos golpes: cenario dificil de proposito
    hora=vit.hour.to_numpy();L=[];tipo={}
    def add(t,s,d,v,novo):
        if v>=.01 and t<30*DAY:L.append((t,s,d,round(v,2),novo))
    atraso=lambda:r.lognormal(np.log(atraso_med),ATRASO[1])*60
    ct=r.choice(pf,int(round(prev*len(pf))),replace=False);nomes=list(TIPOS);tp=r.choice(nomes,len(ct),p=list(TIPOS.values()))
    com=ct[tp=='comercio'];nf=int(np.ceil(len(com)/6));forn=r.choice(np.setdiff1d(pf,ct),nf,replace=False) if nf else []
    fde={c:forn[i//6] for i,c in enumerate(com)};caixa={}
    for c,k in zip(ct,tp):
        tipo[int(c)]=k;prop=int(r.choice(pf if r.random()<.5 else pj));fixos=r.choice(pf,4)
        for d in np.flatnonzero(r.random(30)<DIAS_ATIVOS/30):
            n=1 if k=='conta_propria' else int(r.integers(1,6)) if k=='comercio' else int(r.integers(3,9))
            t=d*DAY+(r.choice(hora)+r.random())*3600;tot=0.
            for _ in range(n):
                v=r.choice(val)*(1 if k!='rateio' else .3);novo=r.random()<.7;s=int(r.choice(pf) if novo else r.choice(fixos))
                if s!=c:add(t,s,int(c),v,novo);tot+=v
                t+=r.uniform(1,40)*60 if n>1 else 0
            t+=atraso();sai=tot*r.uniform(.7,1.)
            if k=='comercio':
                f=int(fde[c]);add(t,int(c),f,sai,False);caixa.setdefault((f,d),[]).append((t,sai))
            else:add(t,int(c),prop if k=='conta_propria' or r.random()<.5 else int(r.choice(pj)),sai,k=='rateio')
    for (f,d),q in caixa.items():
        tipo[int(f)]='fornecedor';t=max(a for a,_ in q)+atraso();add(t,f,int(r.choice(pj)),sum(b for _,b in q)*r.uniform(.7,1.),False)
    c=pd.DataFrame(L,columns=['t','sender','receiver','amount','is_new_counterparty']);c=c.astype(dict(t=float,sender='int64',receiver='int64',amount=float,is_new_counterparty=bool));c=c[c.sender!=c.receiver];c['role']='repasse_legitimo';c['label']='legit'
    v=vit.merge(fr[['scenario_id','t0','report_delay_s','open_delay_s','reported']],on='scenario_id');v=v[v.reported]
    ab=np.maximum(v.t0+v.report_delay_s,v.t)+v.open_delay_s;A=pd.DataFrame(dict(conta=v.receiver,t_credito=v.t,t_abertura=ab,aceita=True))
    nr=int(round(len(A)*(1-ACEITAS)/ACEITAS));alvo=np.isin(c.receiver,ct) if len(c) else np.zeros(0,bool);ca=c[alvo][['receiver','t']].sample(frac=1,random_state=seed);ca=ca[ca.groupby('receiver').cumcount()<MAX_REJ];nq=min(int(nr*parte),len(ca))
    com_=tx[(tx.role=='none')&tx.is_new_counterparty&tx.receiver.isin(pf)]
    e=pd.concat([ca[:nq],com_[['receiver','t']].sample(frac=1,random_state=seed).pipe(lambda x:x[x.groupby('receiver').cumcount()<MAX_REJ])[:nr-nq]])
    B=pd.DataFrame(dict(conta=e.receiver.to_numpy(),t_credito=e.t.to_numpy(),t_abertura=e.t.to_numpy()+r.choice((ab-v.t).to_numpy(),nr),aceita=False))
    s=pathlib.Path(__file__).resolve().parent/'tmp'/f'{seed}';s.mkdir(parents=True,exist_ok=True);C=pd.concat([A,B],ignore_index=True).sort_values('t_abertura')
    c.to_parquet(s/'repasses_legitimos.parquet');C.to_parquet(s/'contestacoes.parquet')
    pd.DataFrame(dict(conta=list(tipo),tipo=list(tipo.values()))).to_parquet(s/'contas_repasse.parquet')
    return tx,c,C,acc
