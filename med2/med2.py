"""Rastreamento do MED 2.0. Plano em PLANO.md. Uso: med2.py <pasta do mundo> <pasta de exp_adapta> <pasta de trabalho> <base|p9>
Derivado de ../colaborativo/colab.py; os casos sem rastreamento devem reproduzir ../colaborativo/res."""
import sys,time,json,pathlib,shutil,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,sys.argv[2]);import exp_adapta;from exp_adapta import adapta
from sklearn.ensemble import HistGradientBoostingClassifier as GB,RandomForestClassifier as RF
DAY=86400.;H=3600.;t0=time.time();FIM_TR,FIM_VA,FIM=19,22,30;SH=np.array([.3,.2,.15,.1,.1,.05,.05,.05]);NB=len(SH);aqui=pathlib.Path(__file__).resolve().parent
o=pathlib.Path(sys.argv[1]);seed=int(o.name.split('_')[1]);modo=sys.argv[4];p9=modo=='p9';teste=False
if p9:exp_adapta.ACEITAS=2876241/31674648   # BCB, jan. a out. de 2026
w_=pathlib.Path(sys.argv[3])/f'{modo}_{seed}';w_.mkdir(parents=True,exist_ok=True)   # copia: nada e gravado na pasta das simulacoes
for f in ('transacoes','fraudes','contas'):
    if not (w_/f'{f}.parquet').exists():shutil.copy(o/f'{f}.parquet',w_)
tx,ext,C,acc=adapta(seed,.05,w_,10.,.5,'x');n=len(acc);ext['ring_id']=-1;nr=int(tx.ring_id.max()+1)
c_=['t','sender','receiver','amount','is_new_counterparty','role','ring_id'];tx=pd.concat([tx[c_],ext[c_]]).sort_values('t',kind='stable')
T,S,Rr,A,NC=[tx[c].to_numpy() for c in c_[:5]];S=S.astype(np.int64);Rr=Rr.astype(np.int64);role=tx.role.astype(str).to_numpy()
vit=role=='victim_to_mule';taint=vit|(role=='mule_forward');ring=tx.ring_id.to_numpy();del tx,ext,role
ini=np.full(n,np.inf);np.minimum.at(ini,Rr[taint],T[taint])
ok=((acc.type=='PF')&~acc.is_exit).to_numpy();age0=((pd.Timestamp('2025-03-03')-acc.opening_date).dt.days).to_numpy()
cad4=[acc.n_devices.to_numpy(),pd.factorize(acc.age_band)[0],pd.factorize(acc.region)[0]]
# instituicoes (HIPOTESE): sorteio pelo tamanho; na variacao, metade das mulas vai para as tres menores
g=np.random.default_rng([seed,31]);I0=g.choice(NB,n,p=SH);INST={'base':I0}
co,ab,ace_=C.conta.to_numpy(np.int64),C.t_abertura.to_numpy(),C.aceita.to_numpy()
AL=[(co,ab),(co[ace_],ab[ace_]+7*DAY),(co[~ace_],ab[~ace_]+7*DAY)]   # abertura; aceita e rejeitada apos 7 dias
# rastreamento: transferencias por remetente em ordem de tempo
orS=np.lexsort((T,S));oT,oR,oA=T[orS],Rr[orS],A[orS];pt=np.searchsorted(S[orS],np.arange(n+1));saida=acc.is_exit.to_numpy();mula=acc.is_mule.to_numpy();cred=C.t_credito.to_numpy()
def valor_raiz():
    d={}
    m=np.isin(Rr,co)
    for q,x,v in zip(Rr[m],T[m],A[m]):d[(int(q),float(x))]=float(v)
    return [d.get((int(a),float(x)),np.nan) for a,x in zip(co,cred)]
def rastreia(prof,vr=None):
    L=[]
    for i in range(len(co)):
        vis={int(co[i])};fr_=[(int(co[i]),cred[i],0,None if vr is None else vr[i])]
        while fr_:
            a,tc,p,va=fr_.pop(0)
            if p>=prof:continue
            x,y_=pt[a],pt[a+1];j0=x+np.searchsorted(oT[x:y_],tc,side='right');j1=x+np.searchsorted(oT[x:y_],min(ab[i],tc+DAY),side='right')
            js=[j for j in range(j0,j1) if oA[j]>=200 and not saida[oR[j]]];js.sort(key=lambda j:-oA[j]);soma=0.
            for j in js:
                if va is not None and soma>=va:break
                soma+=oA[j];b_=int(oR[j])
                if b_ in vis:continue
                vis.add(b_);L.append((i,b_,p+1));fr_.append((b_,oT[j],p+1,None if va is None else min(oA[j],va)))
    return np.array(L,dtype=np.int64).reshape(-1,3)
CONJ=['0'];desc={'contestacoes':len(co),'aceitas':int(ace_.sum())}
vr=None if p9 else valor_raiz()
if vr is not None:assert not np.isnan(vr).any(),'credito contestado nao encontrado'
for nm,pf_,v_ in ([('h2',2,None)] if p9 else [('h2',2,None),('h1',1,None),('h3',3,None),('v2',2,vr)]):
    Z=rastreia(pf_,v_);i,b_=Z[:,0],Z[:,1];ac=ace_[i]&(mula[b_]|(np.random.default_rng([seed,41]).random(len(b_))<.2));CONJ.append(nm)
    AL+=[(b_,ab[i]),(b_[ac],ab[i][ac]+7*DAY),(b_[~ac],ab[i][~ac]+7*DAY)]
    desc[nm]=dict(notificacoes=len(b_),de_aceitas=int(ace_[i].sum()),de_aceitas_em_mulas=int((ace_[i]&mula[b_]).sum()),casos_aceitos_com_rastro=int(len(np.unique(i[ace_[i]]))))
print('rastreamento',round(time.time()-t0),desc,flush=True)
bc=lambda i,w=None:np.bincount(i,w,minlength=n).astype(float)
def bb(j,b,w=None):return np.bincount(j*NB+b,w,minlength=n*NB).astype(float)
def visto(ps,pr,I,cheio_in,cheio_out,pas,cs):
    """Atributos de rede vistos pela instituicao de cada conta. Da contraparte externa so se conhecem as transacoes com clientes da propria instituicao."""
    a,b=I[ps],I[pr];s=a==b;ex=~s;di,do=np.maximum(cheio_in,1),np.maximum(cheio_out,1)
    Min,Mout=bb(pr,a),bb(ps,b)   # arestas que entram em j vindas da instituicao; que saem de j para ela
    vi=lambda M,ch,j,q:np.where(I[j]==q,ch[j],M[j*NB+q])
    po=bc(pr,pas[ps]*s);Pin=bb(pr,a,pas[ps])   # passagem_orig propria e a de contraparte externa, so por remetentes proprios
    G=[cheio_in,cheio_out,bc(pr,vi(Min,cheio_in,ps,b))/di,bc(pr,vi(Mout,cheio_out,ps,b))/di,po,bc(ps,vi(Min,cheio_in,pr,a))/do,bc(ps,vi(Mout,cheio_out,pr,a))/do,bc(ps,pas[pr]*s),bc(pr,vi(Pin,po,ps,b))]
    V={}
    for nm,todos in (('p',False),('t',True)):   # p: contestacoes so das contas proprias; t: tambem das contrapartes externas
        V[nm]=[]
        for c in cs:
            f=1. if todos else s;up=bc(pr,c[ps]*f);U=bb(pr,a,c[ps]);V[nm].append(np.c_[up,bc(ps,c[pr]*f),bc(pr,vi(U,up,ps,b))])
    return np.column_stack(G),V
def snap(h_):
    t=h_*H;h=np.searchsorted(T,t);a7=np.searchsorted(T,t-7*DAY);a1=np.searchsorted(T,t-DAY);F={}
    for nm,a in (('1d',a1),('7d',a7)):
        s,r,x=S[a:h],Rr[a:h],A[a:h];mx=np.zeros(n);np.maximum.at(mx,r,x)
        F.update({'n_ent_'+nm:bc(r),'v_ent_'+nm:bc(r,x),'n_sai_'+nm:bc(s),'v_sai_'+nm:bc(s,x),'novos_ent_'+nm:bc(r,NC[a:h]),'novos_sai_'+nm:bc(s,NC[a:h]),'max_ent_'+nm:mx})
        F['razao_'+nm]=F['v_sai_'+nm]/(F['v_ent_'+nm]+1)
    s,r,tt=S[a7:h],Rr[a7:h],T[a7:h];q=np.r_[s,r];tt=np.r_[tt,tt];io=np.r_[np.ones(len(s),np.int8),np.zeros(len(r),np.int8)]
    k=np.lexsort((io,tt,q));q,tt,io=q[k],tt[k],io[k];m=(q[1:]==q[:-1])&(io[1:]==1)&(io[:-1]==0);g=np.full(n,7*DAY);np.minimum.at(g,q[1:][m],(tt[1:]-tt[:-1])[m])
    F['min_retencao']=g;F['idade_conta']=age0+h_/24;F['dispositivos'],F['faixa'],F['regiao']=cad4
    p=np.unique(s*n+r);ps,pr=p//n,p%n;ind,outd=bc(pr),bc(ps);pas=((g<6*H)&(F['razao_7d']>.8)).astype(float);cs=[];own=[]
    for i,ta in AL:
        v=ta<=t;c=bc(i[v]);last=np.full(n,-1e9);np.maximum.at(last,i[v],ta[v]);cs.append(c);own.append(np.c_[c,np.minimum((t-last)/H,1e4)])
    w=slice(a1,h);b=taint[w];y=np.zeros(n,bool);z=np.full(n,-1);y[Rr[w][b]]=1;z[Rr[w][b]]=ring[w][b]
    dv=np.zeros(n,bool);dv[Rr[w][vit[w]]]=1;mf=b&~vit[w];k=np.flatnonzero(ok&(F['n_ent_1d']>0));f32=lambda v:np.asarray(v,np.float32)[k]
    d=dict(X=np.column_stack([f32(v) for v in F.values()]),O=f32(np.concatenate(own,1)),y=y[k],z=z[k],vit=dv[k],idade=f32((t-ini)/H),conta=k.astype(np.int32),h=np.full(len(k),h_,np.int32))
    G,V=visto(ps,pr,np.zeros(n,np.int64),ind,outd,pas,cs);d['Gt']=f32(G);d['Vt']=f32(np.concatenate(V['t'],1))   # uma so instituicao = rede inteira
    for nm,I in INST.items():
        G,V=visto(ps,pr,I,ind,outd,pas,cs[:6]);d['G_'+nm]=f32(G);d['Vp_'+nm]=f32(np.concatenate(V['p'],1));d['Vt_'+nm]=f32(np.concatenate(V['t'],1))
        e=np.zeros(n,bool);x=mf&(I[S[w]]!=I[Rr[w]]);e[Rr[w][x]]=1;d['ext_'+nm]=e[k]
    if teste:d['_']=(ps,pr,ind,outd,pas,cs,k)
    return d
def junta(hs):
    with TP(3) as ex:L=list(ex.map(snap,hs))
    return {k:np.concatenate([d.pop(k) for d in L]) for k in list(L[0])}   # libera a memoria a cada coluna
if teste:   # confere os atributos vetorizados com a definicao literal, instituicao por instituicao
    d=snap(600);ps,pr,ind,outd,pas,cs,k=d['_']
    for nm,I in INST.items():
        for b in range(NB):
            me=I==b;e=me[ps]|me[pr];p,q=ps[e],pr[e];i_,o_=bc(q),bc(p);pa=pas*me;po=bc(q,pa[p]);L=[i_,o_,bc(q,i_[p])/np.maximum(i_,1),bc(q,o_[p])/np.maximum(i_,1),po,bc(p,i_[q])/np.maximum(o_,1),bc(p,o_[q])/np.maximum(o_,1),bc(p,pa[q]),bc(q,po[p])]
            s=me[k];assert np.allclose(np.column_stack(L)[k][s],d['G_'+nm][s],rtol=1e-5),(nm,b,'rede')
            for v,fm in (('Vp_',me),('Vt_',np.ones(n,bool))):
                L=[]
                for c in cs:up=bc(q,(c*fm)[p]);up_viz=np.where(me,up,bc(q,(c*me)[p]));L+=[up,bc(p,(c*fm)[q]),bc(q,up_viz[p])]
                assert np.allclose(np.column_stack(L)[k][s],d[v+nm][s],rtol=1e-5),(nm,b,v)
    print('atributos por instituicao conferem com a definicao literal',flush=True);teste=False
rng=np.random.default_rng([seed,5]);per=rng.permutation(nr);a,b=int(.5*nr),int(.65*nr);Rtr,Rva,Rte=per[:a],per[a:b],per[b:]
dono=np.unique(Rr[taint&np.isin(ring,np.r_[Rtr,Rva])]);so=np.setdiff1d(np.unique(co[~ace_]),np.unique(co[ace_]));u=np.random.default_rng([seed,11]).random(len(so))
filtra=lambda d,m:{k:v[m] for k,v in d.items()}
tr=junta(range(240,FIM_TR*24+1,18));tr=filtra(tr,(~tr['y']|np.isin(tr['z'],Rtr))&~np.isin(tr['conta'],so[u>=a/nr]))
te=junta(range(FIM_VA*24+6,FIM*24+1,6));te=filtra(te,~np.isin(te['conta'],dono)&(~te['y']|np.isin(te['z'],Rte))&~np.isin(te['conta'],so[u<b/nr]));t_atr=round(time.time()-t0)
AB,DE=slice(0,3),slice(3,9)   # colunas de vizinhanca: abertura; resultado
def mat(d,q,ce,i):
    q,c=q.split('_') if '_' in q else (q,'0');X=[d['X'][i]]
    X+=[d['Gt'][i]] if q in('C','N4') else [d['G_'+ce][i]]
    if q=='C':return np.concatenate(X,1)
    gs=[0] if c=='0' else [0,CONJ.index(c)]
    O=[d['O'][i][:,6*g:6*g+6] for g in gs]
    if q=='N4':
        for g,o_ in zip(gs,O):V=d['Vt'][i][:,9*g:9*g+9];X+=[np.c_[o_[:,2*j:2*j+2],V[:,3*j:3*j+3]] for j in range(3)]
        return np.concatenate(X,1)
    X+=O;Vp,Vt=[[d[v+ce][i][:,9*g:9*g+9] for g in gs] for v in ('Vp_','Vt_')]
    if q=='N1':X+=Vp
    if q=='N2':
        for a_,b_ in zip(Vt,Vp):X+=[a_[:,AB],b_[:,DE]]
    if q=='N3':X+=Vt
    return np.concatenate(X,1)
def treina(q,ce,mod,m=None):
    l=tr['y'];m=np.ones(len(l),bool) if m is None else m;ng=np.flatnonzero(m&~l);i=np.r_[np.flatnonzero(m&l),np.random.default_rng(seed).choice(ng,min(60000,len(ng)),replace=False)]
    M=GB(max_iter=300,early_stopping=False,class_weight='balanced',random_state=seed) if mod=='gb' else RF(100,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=seed,n_jobs=4)
    return M.fit(mat(tr,q,ce,i),l[i])
def esc(M,q,ce,ix):return np.concatenate([M.predict_proba(mat(te,q,ce,ix[j:j+200000]))[:,1] for j in range(0,len(ix),200000)])
y=te['y'];P=np.flatnonzero(y);tudo=np.arange(len(y));casos={};nge=lambda sn,sp:len(sn)-np.searchsorted(np.sort(sn),sp,side='left')
livres=(te['O'][:,0]==0)&(te['O'][:,6*CONJ.index('h2')]==0)   # sem notificacao direta nem rastreada
def grava(nm,s,ce,local=False,m=None):
    if m is None and nm.startswith('gb_') and nm[3:] in ('C','N4_0','N4_h2','N1_0','N1_h2','N2_0','N2_h2'):grava(nm.replace('gb_','gb_sem_'),s,ce,m=livres)
    m=np.ones(len(y),bool) if m is None else m;P=np.flatnonzero(y&m);I=INST[ce][te['conta']];sp=s[P];nb=np.zeros(len(P),int)
    for b in range(NB):x=I[P]==b;nb[x]=nge(s[(I==b)&~y&m],sp[x])
    k=np.argsort(-sp,kind='stable');casos[nm]=dict(s=sp[k].tolist(),neg=None if local else nge(s[~y&m],sp)[k].tolist(),negb=nb[k].tolist(),inst=I[P][k].tolist(),rede=te['z'][P][k].tolist(),idade=np.round(te['idade'][P][k].astype(float),2).tolist(),vit=te['vit'][P][k].astype(int).tolist(),ext=te['ext_'+ce][P][k].astype(int).tolist())
LG=['C','N4_0','N4_h2','N1_0','N1_h2']+([] if p9 else ['N2_0','N2_h2','N3_0','N3_h2','N4_h1','N4_h3','N4_v2'])
LR=[] if p9 else ['N4_0','N4_h2','N1_0','N1_h2','N2_h2']
for q,mod in [(q,'gb') for q in LG]+[(q,'rf') for q in LR]:grava(f'{mod}_{q}',esc(treina(q,'base',mod),q,'base',tudo),'base')
Itr,Ite=I0[tr['conta']],I0[te['conta']]
for q in ([] if p9 else ['N1_h2','N2_h2']):
    s=np.zeros(len(y))
    for b in range(NB):ix=np.flatnonzero(Ite==b);s[ix]=esc(treina(q,'base','gb',Itr==b),q,'base',ix)
    grava('local_'+q,s,'base',True)
desc['sem_notificacao']=dict(positivas=int((y&livres).sum()),negativas=int((~y&livres).sum()));O=te['O'];desc['ja_notificadas']={c:dict(pos=float(((O[:,0]+(O[:,6*g] if g else 0))>0)[y].mean()),neg=float(((O[:,0]+(O[:,6*g] if g else 0))>0)[~y].mean()),pos_so_mula=float(((O[:,0]+(O[:,6*g] if g else 0))>0)[y&~te['vit']].mean())) for g,c in enumerate(CONJ)}
from sklearn.metrics import average_precision_score
def apg(c):
    s=np.array(c['s']);p=np.unique(-s,return_inverse=True)[1];cu=np.searchsorted(p,p,side='right');return float((cu/(cu+np.array(c['neg']))).mean())
info=dict(seed=seed,modo=modo,linhas=len(y),pos=len(P),t_atr=t_atr,t=round(time.time()-t0),desc=desc)
f=aqui.parent/'colaborativo'/'res'/f'{seed}.json'
if f.exists() and not p9:
    R=json.load(open(f));info['confere']={}
    for a_,b_ in (('C','C'),('N4_0','N4'),('N1_0','N1'),('N2_0','N2'),('N3_0','N3')):
        x,v=apg(casos['gb_'+a_]),apg(R['casos']['gb_base_'+b_]);info['confere'][a_]=[round(x,5),round(v,5)];assert abs(x-v)<1e-3,('nao reproduz',a_,x,v)
json.dump(dict(**info,casos=casos),open(aqui/'res'/f'{modo}_{seed}.json','w'));print(info,{k:round(apg(c),3) for k,c in casos.items() if c['neg'] is not None},flush=True)
shutil.rmtree(w_,ignore_errors=True)
