"""Avaliacao final de um caso. Uso: exp_final.py <pasta do mundo> <repasse> <atraso min> <parte das rejeitadas> [curto]
Redes inteiras em um so conjunto e divisao por tempo: treino dias 10-19, validacao 19-22, teste 22-30."""
import pickle,sys,time,json,pathlib,os,hashlib
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GB
from exp_adapta_leve import adapta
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
    dU=np.random.default_rng([seed,21]).uniform(0,7,len(C))*DAY
    res_=lambda ac_,d:np.c_[C.conta.to_numpy(float),C.t_abertura.to_numpy()+d][C.aceita.to_numpy()==ac_]
    LS=[res_(False,0.),res_(True,7*DAY),res_(False,7*DAY),np.c_[C.conta.to_numpy(float),C.t_abertura.to_numpy()+dU][C.aceita.to_numpy()],np.c_[C.conta.to_numpy(float),C.t_abertura.to_numpy()+dU][~C.aceita.to_numpy()]]
    r1=np.full(n,-1);oi=np.flatnonzero(taint)[::-1];r1[Rr[oi]]=ring[oi]   # rede do primeiro credito ilicito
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
        for D in (ac,to,*LS):
            D=D[D[:,1]<=t];i=D[:,0].astype(int);c=bc(i);last=np.full(n,-1e9);np.maximum.at(last,i,D[:,1]);up=bc(pr,c[ps])
            al.append(np.c_[c,np.minimum((t-last)/H,1e4),up,bc(ps,c[pr]),bc(pr,up[ps])])
        # regras fixadas antes de ver resultados, sem ajuste
        ld01=(F['razao_1d']>=.8).astype(float)+(g<=H)+(F['novos_sai_1d']>=1)+(F['novos_ent_1d']>=1)
        ld02=(F['novos_ent_1d']>=3).astype(float);ld04=((F['passagem_orig']>=1)&(F['razao_1d']>=.8)).astype(float)
        reg=ld01+ld02+ld04;des=F['v_sai_1d']/(F['v_sai_1d']+1e4)*.5
        rg=np.c_[reg+des]+0;ra=[reg+2.*((a[:,0]>0)|(a[:,2]>0))+des for a in al]
        w=slice(a1,h);b=taint[w];y=np.zeros(n,bool);z=np.full(n,-1);y[Rr[w][b]]=1;z[Rr[w][b]]=ring[w][b]
        j=conh[(conh.t_credito>t-DAY)&(conh.t_credito<=t)];ca,cr=np.zeros(n,bool),np.zeros(n,bool);ca[j[j.aceita].conta.to_numpy(int)]=1;cr[j.conta.to_numpy(int)]=1;j7=j[j.aceita&(j.t_abertura+7*DAY<=FIM_TR*DAY)];c7=np.zeros(n,bool);c7[j7.conta.to_numpy(int)]=1
        k=np.flatnonzero(ok&(F['n_ent_1d']>0));f32=lambda v:np.asarray(v,np.float32)[k]
        return dict(X=np.column_stack([f32(v) for v in F.values()]),Da=f32(al[0]),Dt=f32(al[1]),R0=f32(al[2]),A7=f32(al[3]),R7=f32(al[4]),AU=f32(al[5]),RU=f32(al[6]),y2=(ini<t)[k],z2=r1[k],c7=c7[k],R=np.c_[f32(rg),f32(ra[0]),f32(ra[1])],y=y[k],z=z[k],ca=ca[k],cr=cr[k],conta=k.astype(np.int32),h=np.full(len(k),h_,np.int32)),(nf,nb),list(F)
    def junta(hs):
        L=[]
        for h_ in hs:d,cortes,nomes=snap(h_);L.append(d)
        return {k:np.concatenate([d[k] for d in L]) for k in L[0]},cortes,nomes
    per=rng.permutation(nr);a,b=int(.5*nr),int(.65*nr);Rtr,Rva,Rte=per[:a],per[a:b],per[b:]
    tr,(nf,nb),nomes=junta(range(10*24,FIM_TR*24+1,18))
    if os.environ.get('SO_TREINO'):print(hashlib.sha1(b''.join(tr[k].tobytes() for k in ('X','Da','Dt','R','y','ca','cr'))).hexdigest(),tr['X'].shape);return None
    va,_,_=junta(range(FIM_TR*24+PASSO,FIM_VA*24+1,PASSO));te,_,_=junta(range(FIM_VA*24+PASSO,FIM*24+1,PASSO));t_atr=round(time.time()-t00)
    dono=lambda R:np.unique(Rr[taint&np.isin(ring,R)]);dt,dv=dono(Rtr),dono(Rva)
    v=~np.isin(te['conta'],np.union1d(dt,dv));te={k:x[v] for k,x in te.items()}
    f1=lambda d,R:~d['y']|np.isin(d['z'],R)
    f2=lambda d,R:~d['y2']|np.isin(d['z2'],R)
    tr1,te1,tr2,te2=f1(tr,Rtr),f1(te,Rte),f2(tr,Rtr),f2(te,Rte)
    cp=rng.permutation(np.unique(tr['conta'][tr['y']&tr1]))
    rej=np.unique(C.conta[~C.aceita].to_numpy(int));ace=np.unique(C.conta[C.aceita].to_numpy(int));so=np.setdiff1d(rej,ace)
    u=np.random.default_rng([seed,11]).random(len(so));ktr=~np.isin(tr['conta'],so[u>=a/nr]);kte=~np.isin(te['conta'],so[u<b/nr])
    va={k:x[~np.isin(va['conta'],dt)] for k,x in va.items()};va1=f1(va,Rva);uv=np.isin(va['conta'],so[(u<a/nr)|(u>=b/nr)])
    base={'C':['X'],'D':['X','Da'],'Dr':['X','Dt'],'S7':['X','Dt','A7','R7']};mat=lambda d,q,i:np.concatenate([d[k][i] for k in base[q]],1)
    def treina(q,lab,m,it,tudo=False):
        ng=np.flatnonzero(m&~lab);i=np.r_[np.flatnonzero(m&lab),np.random.default_rng(seed).choice(ng,min(60000,len(ng)),replace=False)]
        X_=mat(tr,q,i);M=GB(max_iter=it,early_stopping=False,class_weight='balanced',random_state=seed,warm_start=tudo).fit(X_,lab[i]);return (M,X_,lab[i]) if tudo else M
    esc=lambda M,q,d:np.concatenate([M.predict_proba(mat(d,q,slice(i,i+200000)))[:,1] for i in range(0,len(d['y']),200000)])
    casos={};its={}
    def grava(nm,s,y,m,z):
        p=y&m;k,neg,pos=ordena(s[p],s[m&~y]);idd=((te['h'][p]*H-ini[te['conta'][p]])/H)[k]
        casos[nm]=dict(ap=ap(neg,np.ones(len(neg)),pos),n=int(m.sum()),pos=pos.tolist(),neg=neg.astype(int).tolist(),rede=z[p][k].tolist(),idade=np.round(idd,4).tolist())
    def apv(s,m):
        y=va['y'];_,ne,po=ordena(s[y&m],s[~y&m]);return ap(ne,np.ones(len(ne)),po)
    y,z=te['y'],te['z'];con=np.isin(tr['conta'],cp[:50])&tr['y']
    for p_,mt,mv,me in (('orig',tr1,va1,te1),('corr',tr1&ktr,va1&~uv,te1&kte)):
        for q in base:
            L=[]
            # um treino de 300 iteracoes contem o de 100: continua o mesmo modelo
            M,X_,l_=treina(q,tr['y'],mt,100,True);L.append((apv(esc(M,q,va),mv),100));P1=pickle.dumps(M)
            M.set_params(max_iter=300,warm_start=True).fit(X_,l_);L.append((apv(esc(M,q,va),mv),300))
            b_=max(L,key=lambda x:x[0]);M=pickle.loads(P1) if b_[1]==100 else M;its[p_+'_'+q]=[b_[1],[round(x[0],4) for x in L]];grava(p_+'_'+q,esc(M,q,te),y,me,z)
        for nm,l in (('C50',con),('E50',con|(tr['ca']&tr1)),('Er50',con|(tr['cr']&tr1))):grava(p_+'_'+nm,esc(treina('C',l,mt,its[p_+'_C'][0]),'C',te),y,me,z)
    info=dict(seed=seed,its=its,t=round(time.time()-t00),pico=pico());json.dump(dict(**info,casos=casos),open(pathlib.Path(__file__).resolve().parent/'res_gb'/f'{seed}.json','w'))
    rf=json.load(open(pathlib.Path(__file__).resolve().parent/'res'/f'{seed}.json'))['casos']
    for k in casos:
        if k in rf:assert casos[k]['n']==rf[k]['n'] and sorted(zip(casos[k]['rede'],casos[k]['idade']))==sorted(zip(rf[k]['rede'],rf[k]['idade'])),('conjunto de teste diferente',k)
    print(info,{k:round(v['ap'],3) for k,v in casos.items()},'mesmo teste da floresta',flush=True)
def guarda():
    import ctypes,threading
    class E(ctypes.Structure):_fields_=[('l',ctypes.c_ulong),('c',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in 'abcdefg']
    def f():
        b=0
        while True:
            m=E();m.l=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));b=b+1 if m.b<4e8 else 0
            if b>=3:print('PARADO: memoria livre abaixo de 0,4 GB',flush=True);os._exit(3)
            time.sleep(2)
    threading.Thread(target=f,daemon=True).start()
guarda();principal()
