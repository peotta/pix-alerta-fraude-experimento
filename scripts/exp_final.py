"""Avaliacao final de um caso. Uso: exp_final.py <pasta do mundo> <repasse> <atraso min> <parte das rejeitadas> [curto]
Redes inteiras em um so conjunto e divisao por tempo: treino dias 10-19, validacao 19-22, teste 22-30."""
import sys,time,json,pathlib,os,hashlib
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier as RF
from exp_adapta import adapta
from exp_gera import pico
DAY=86400.;H=3600.;t00=time.time()
FIM_TR,FIM_VA,FIM=19,22,30;PASSO=6;ALERTAS_DIA=100;TAM=(10,25,50,100,250,0)  # 0 = todas
def ap(neg,w,pos):
    """Precisao media com pesos w. neg = negativos com escore >= ao do positivo; pos = posicao do escore (0 = maior; empates iguais). Ordenado por pos."""
    c=np.cumsum(w);cu=c[np.searchsorted(pos,pos,side='right')-1]
    return float((w*cu/np.maximum(cu+neg,1e-9)).sum()/w.sum())
def ordena(sp,sn):
    k=np.argsort(-sp,kind='stable');sn=np.sort(sn);return k,(len(sn)-np.searchsorted(sn,sp[k],side='left')).astype(float),np.unique(-sp[k],return_inverse=True)[1]
def principal():
    o=pathlib.Path(sys.argv[1]);prev,atr,parte=map(float,sys.argv[2:5]);curto=len(sys.argv)>5;seed=int(o.name.split('_')[1]);rng=np.random.default_rng([seed,5])
    rot=f'r{prev:g}_a{atr:g}_p{parte:g}';tx,ext,C,acc=adapta(seed,prev,o,atr,parte,rot);n=len(acc)
    ct=pd.read_parquet(o/'atribuicao.parquet').merge(tx.loc[tx.role!='none',['tx_id','t','receiver','role','ring_id']],on='tx_id')
    ext['ring_id']=-1;cols=['t','sender','receiver','amount','is_new_counterparty','role','ring_id'];nr=int(tx.ring_id.max()+1)
    tx=pd.concat([tx[cols],ext[cols]]).sort_values('t',kind='stable')
    if os.environ.get('FUTURO'):   # teste: embaralha tudo depois do treino; os atributos de treino nao podem mudar
        m=(tx.t>=FIM_TR*DAY).to_numpy();q=np.random.default_rng(1);tx.loc[m,'receiver']=q.permutation(tx.receiver[m].to_numpy());tx.loc[m,'amount']=tx.amount[m]*7
        f=C.t_abertura>FIM_TR*DAY;C.loc[f,'conta']=q.permutation(C.conta[f].to_numpy())
    T,S,Rr,A,NC=[tx[c].to_numpy() for c in ('t','sender','receiver','amount','is_new_counterparty')];S=S.astype(np.int64);Rr=Rr.astype(np.int64)
    taint=tx.role.isin(['victim_to_mule','mule_forward']).to_numpy();ring=tx.ring_id.to_numpy();del tx
    ini=np.full(n,np.inf);np.minimum.at(ini,Rr[taint],T[taint])   # primeiro credito ilicito da conta
    ok=((acc.type=='PF')&~acc.is_exit).to_numpy()
    age0=((pd.Timestamp('2025-03-03')-acc.opening_date).dt.days).to_numpy()
    cad4=[acc.n_devices.to_numpy(),pd.factorize(acc.age_band)[0],pd.factorize(acc.region)[0]]
    ac=C[C.aceita][['conta','t_abertura']].to_numpy();to=C[['conta','t_abertura']].to_numpy()
    conh=C[C.t_abertura<=FIM_TR*DAY]
    bc=lambda i,w=None:np.bincount(i,w,minlength=n).astype(float)
    def snap(h_):
        t=h_*H;h=np.searchsorted(T,t);a7=np.searchsorted(T,t-7*DAY);a1=np.searchsorted(T,t-DAY);F={}
        for nm,a in (('1d',a1),('7d',a7)):
            s,r,x=S[a:h],Rr[a:h],A[a:h];mx=np.zeros(n);np.maximum.at(mx,r,x)
            F.update({'n_ent_'+nm:bc(r),'v_ent_'+nm:bc(r,x),'n_sai_'+nm:bc(s),'v_sai_'+nm:bc(s,x),'novos_ent_'+nm:bc(r,NC[a:h]),'novos_sai_'+nm:bc(s,NC[a:h]),'max_ent_'+nm:mx})
            F['razao_'+nm]=F['v_sai_'+nm]/(F['v_ent_'+nm]+1)
        s,r,tt=S[a7:h],Rr[a7:h],T[a7:h];q=np.r_[s,r];tt=np.r_[tt,tt];io=np.r_[np.ones(len(s),np.int8),np.zeros(len(r),np.int8)]
        k=np.lexsort((io,tt,q));q,tt,io=q[k],tt[k],io[k]
        m=(q[1:]==q[:-1])&(io[1:]==1)&(io[:-1]==0);g=np.full(n,7*DAY);np.minimum.at(g,q[1:][m],(tt[1:]-tt[:-1])[m]);F['min_retencao']=g
        nf=len(F);F['idade_conta']=age0+h_/24;F['dispositivos'],F['faixa'],F['regiao']=cad4;nb=len(F)
        p=np.unique(s*n+r);ps,pr=p//n,p%n;ind,outd=bc(pr),bc(ps);F['grau_ent']=ind;F['grau_sai']=outd
        pas=((g<6*H)&(F['razao_7d']>.8)).astype(float)
        for nm,i,j,dg in (('orig',pr,ps,ind),('dest',ps,pr,outd)):
            F['g_ent_'+nm]=bc(i,ind[j])/np.maximum(dg,1);F['g_sai_'+nm]=bc(i,outd[j])/np.maximum(dg,1);F['passagem_'+nm]=bc(i,pas[j])
        F['passagem_2']=bc(pr,F['passagem_orig'][ps]);al=[]
        for D in (ac,to):
            D=D[D[:,1]<=t];i=D[:,0].astype(int);c=bc(i);last=np.full(n,-1e9);np.maximum.at(last,i,D[:,1]);up=bc(pr,c[ps])
            al.append(np.c_[c,np.minimum((t-last)/H,1e4),up,bc(ps,c[pr]),bc(pr,up[ps])])
        # regras fixadas antes de ver resultados, sem ajuste
        ld01=(F['razao_1d']>=.8).astype(float)+(g<=H)+(F['novos_sai_1d']>=1)+(F['novos_ent_1d']>=1)
        ld02=(F['novos_ent_1d']>=3).astype(float);ld04=((F['passagem_orig']>=1)&(F['razao_1d']>=.8)).astype(float)
        reg=ld01+ld02+ld04;des=F['v_sai_1d']/(F['v_sai_1d']+1e4)*.5
        rg=np.c_[reg+des]+0;ra=[reg+2.*((a[:,0]>0)|(a[:,2]>0))+des for a in al]
        w=slice(a1,h);b=taint[w];y=np.zeros(n,bool);z=np.full(n,-1);y[Rr[w][b]]=1;z[Rr[w][b]]=ring[w][b]
        j=conh[(conh.t_credito>t-DAY)&(conh.t_credito<=t)];ca,cr=np.zeros(n,bool),np.zeros(n,bool);ca[j[j.aceita].conta.to_numpy(int)]=1;cr[j.conta.to_numpy(int)]=1
        k=np.flatnonzero(ok&(F['n_ent_1d']>0));f32=lambda v:np.asarray(v,np.float32)[k]
        return dict(X=np.column_stack([f32(v) for v in F.values()]),Da=f32(al[0]),Dt=f32(al[1]),R=np.c_[f32(rg),f32(ra[0]),f32(ra[1])],y=y[k],z=z[k],ca=ca[k],cr=cr[k],conta=k.astype(np.int32),h=np.full(len(k),h_,np.int32)),(nf,nb),list(F)
    def junta(hs):
        L=[]
        for h_ in hs:d,cortes,nomes=snap(h_);L.append(d)
        return {k:np.concatenate([d[k] for d in L]) for k in L[0]},cortes,nomes
    per=rng.permutation(nr);a,b=int(.5*nr),int(.65*nr);Rtr,Rva,Rte=per[:a],per[a:b],per[b:]
    tr,(nf,nb),nomes=junta(range(10*24,FIM_TR*24+1,18))
    if os.environ.get('SO_TREINO'):print(hashlib.sha1(b''.join(tr[k].tobytes() for k in ('X','Da','Dt','R','y','ca','cr'))).hexdigest(),tr['X'].shape);return None
    va,_,_=junta(range(FIM_TR*24+PASSO,FIM_VA*24+1,PASSO));te,_,_=junta(range(FIM_VA*24+PASSO,FIM*24+1,PASSO))
    # positivos de redes de outro conjunto saem; em treino, contas ilicitas nao conhecidas ficam como negativas
    filtra=lambda d,R:{k:v[~d['y']|np.isin(d['z'],R)] for k,v in d.items()}
    tr,va,te=filtra(tr,Rtr),filtra(va,Rva),filtra(te,Rte)
    # conta que recebeu dinheiro ilicito de redes de dois conjuntos sai do conjunto posterior
    dono=lambda R:np.unique(Rr[taint&np.isin(ring,R)]);dt,dv=dono(Rtr),dono(Rva);nv,nt=len(va['y']),len(te['y'])
    tira=lambda d,c:{k:v[~np.isin(d['conta'],c)] for k,v in d.items()};va=tira(va,dt);te=tira(te,np.union1d(dt,dv));fora=[nv-len(va['y']),nt-len(te['y'])]
    if os.environ.get('NULO'):tr['y']=np.random.default_rng(3).permutation(tr['y'])
    t_atr=round(time.time()-t00)
    cp=rng.permutation(np.unique(tr['conta'][tr['y']]))
    res=dict(seed=seed,repasse=prev,atraso=atr,parte=parte,contas_treino=len(cp),redes=[a,b-a,nr-b],linhas={k:[len(d['y']),int(d['y'].sum())] for k,d in (('treino',tr),('val',va),('teste',te))},t_atributos=t_atr,casos={})
    # golpes do teste: para tempo ate a deteccao e valor ainda na rede
    v=ct[ct.role=='victim_to_mule'].groupby('scenario_id').agg(t0=('t','min'),v=('amount','sum'),r=('ring_id','first'))
    v=v[(v.t0>=FIM_VA*DAY)&(v.t0<(FIM-1)*DAY)&v.r.isin(Rte)];ct=ct[ct.scenario_id.isin(v.index)]
    cam=ct[ct.role.isin(['victim_to_mule','mule_forward'])&ct.receiver.isin(np.flatnonzero(ok))][['scenario_id','receiver','t']];ent=ct[ct.role=='victim_to_mule'];sai=ct[ct.role=='cash_out'];res['golpes_teste']=len(v)
    def mede(sv,st):
        yt=te['y'];sp=st[yt];k,neg,pos=ordena(sp,st[~yt]);rp=te['z'][yt][k]
        idd=(te['h'][yt]*H-ini[te['conta'][yt]])[k]/H;R=dict(ap=ap(neg,np.ones(len(neg)),pos),pos=pos.tolist(),neg=neg.astype(int).tolist(),rede=rp.tolist(),idade=np.round(idd,1).tolist())
        for nm,m in (('0-6h',idd<=6),('6-24h',(idd>6)&(idd<=24)),('24h+',idd>24)):R['ap_'+nm]=ap(neg[m],np.ones(m.sum()),pos[m]) if m.any() else None
        u=pd.DataFrame(dict(c=te['conta'],s=st,y=yt)).groupby('c').agg(s=('s','max'),y=('y','max')).sort_values('s',ascending=False,kind='stable')
        for q in (100,200):R[f'prec_{q}']=float(u.y[:q].mean())
        d=pd.DataFrame(dict(c=va['conta'],d=(va['h']-1)//24,s=sv)).groupby(['c','d']).s.max().to_numpy();q=ALERTAS_DIA*(FIM_VA-FIM_TR);lim=np.sort(d)[::-1][min(q,len(d)-1)]
        fl=st>lim;f=pd.DataFrame(dict(receiver=te['conta'][fl],td=te['h'][fl]*H,y=yt[fl]))
        R['alertas_dia']=float(len(f.assign(d=(f.td/H-1)//24).drop_duplicates(['receiver','d']))/(FIM-FIM_VA))
        for nm,m in (('0-6h',idd<=6),('6-24h',(idd>6)&(idd<=24)),('24h+',idd>24)):R['rev_'+nm]=float((sp[k][m]>lim).mean()) if m.any() else None
        j=cam.merge(f,on='receiver');j=j[(j.td>=j.t)&(j.td<=j.t+DAY)].groupby('scenario_id').td.min();x=v.join(j.rename('td'),how='left');R['golpes_detectados']=float(x.td.notna().mean())
        R['horas_ate_detectar']=float(((x.td-x.t0)/H).median()) if x.td.notna().any() else None
        g=lambda e:e.merge(x[['td']],left_on='scenario_id',right_index=True).query('t<=td').groupby('scenario_id').amount.sum().reindex(x.index).fillna(0)
        R['valor_na_rede']=float(((g(ent)-g(sai)).clip(lower=0)).sum()/x.v.sum());return R
    res['linhas_retiradas']=fora;res['positivos_ref']=float(te['y'].mean())
    res['teto']=mede(va['y'].astype(float),te['y'].astype(float))
    ytr=tr['y'];base={'A':(lambda d:d['X'][:,:nf]),'B':(lambda d:d['X'][:,:nb]),'C':(lambda d:d['X']),'D':(lambda d:np.c_[d['X'],d['Da']]),'Dr':(lambda d:np.c_[d['X'],d['Dt']])}
    neg0=np.random.default_rng(seed)
    def treina(q,lab,folha):
        ng=np.flatnonzero(~lab);i=np.r_[np.flatnonzero(lab),np.random.default_rng(seed).choice(ng,min(60000,len(ng)),replace=False)]
        return RF(100,min_samples_leaf=folha,max_features='sqrt',class_weight='balanced_subsample',random_state=seed,n_jobs=4).fit(base[q](tr)[i],lab[i])
    pr=lambda M,q,d:M.predict_proba(base[q](d))[:,1]
    def apv(s):
        yv=va['y'];_,ne,po=ordena(s[yv],s[~yv]);return ap(ne,np.ones(len(ne)),po)
    # linhas de base
    for i,nm in enumerate(('regras','regras_alerta','regras_alerta_rej')):res['casos'][nm]=mede(va['R'][:,i],te['R'][:,i])
    c=max((apv(sg*va['X'][:,i]),sg,i) for i in range(va['X'].shape[1]) for sg in (1,-1));res['melhor_atributo']=nomes[c[2]];res['casos']['atributo']=mede(c[1]*va['X'][:,c[2]],c[1]*te['X'][:,c[2]])
    # hiperparametro escolhido na validacao, com todas as contas conhecidas
    folha={}
    for q in base:
        L=[]
        for f in (3,10):M=treina(q,ytr,f);s=pr(M,q,va);L.append((apv(s),f,M,s))
        b_=max(L,key=lambda x:x[0]);folha[q]=b_[1];res['casos'][f'{q}_0']=mede(b_[3],pr(b_[2],q,te))
    res['folha']=folha
    for k in ((50,0) if curto else TAM):
        con=np.isin(tr['conta'],cp[:k] if k else cp);lab=ytr&con;res.setdefault('treino_pos',{})[k]=[int(lab.sum()),int((lab|tr['ca']).sum()),int((lab|tr['cr']).sum())]
        L=[('E','C',lab|tr['ca']),('Er','C',lab|tr['cr'])]+([(q,q,lab) for q in ('C','D','Dr')] if k else [])
        for nm,q,l in L:M=treina(q,l,folha[q]);res['casos'][f'{nm}_{k}']=mede(pr(M,q,va),pr(M,q,te))
    res['t_total']=round(time.time()-t00);res['pico_gb']=pico();json.dump(res,open(o/rot/'final.json','w'));return res
if __name__=='__main__':
    r=principal()
    if r is None:sys.exit()
    r['casos']['teto']=r['teto'];print({k:v for k,v in r.items() if k not in('casos','teto')})
    for k,v in r['casos'].items():print(k.ljust(18),' '.join(f'{q}={v[q]:.3f}' if v[q] is not None else f'{q}=-' for q in ('ap','ap_0-6h','ap_6-24h','ap_24h+','rev_0-6h','prec_100','prec_200','alertas_dia','golpes_detectados','horas_ate_detectar','valor_na_rede')))
