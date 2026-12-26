"""Visao por instituicao e alerta compartilhado. Plano em PLANO.md. Uso: colab.py <pasta do mundo> <pasta de exp_adapta> <pasta de trabalho> [teste]
A divisao, os atributos e a amostra de negativas repetem exp_gb.py (divisao corrigida); C e N4 devem reproduzir corr_C e corr_S7."""
import sys,time,json,pathlib,shutil,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,sys.argv[2]);from exp_adapta import adapta
from sklearn.ensemble import HistGradientBoostingClassifier as GB,RandomForestClassifier as RF
DAY=86400.;H=3600.;t0=time.time();FIM_TR,FIM_VA,FIM=19,22,30;SH=np.array([.3,.2,.15,.1,.1,.05,.05,.05]);NB=len(SH);aqui=pathlib.Path(__file__).resolve().parent
o=pathlib.Path(sys.argv[1]);seed=int(o.name.split('_')[1]);teste=len(sys.argv)>4
w_=pathlib.Path(sys.argv[3])/f'{seed}';w_.mkdir(parents=True,exist_ok=True)   # copia: nada e gravado na pasta das simulacoes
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
g=np.random.default_rng([seed,31]);I0=g.choice(NB,n,p=SH);I1=I0.copy();mu=np.flatnonzero(np.isfinite(ini));m_=mu[g.random(len(mu))<.5];I1[m_]=g.integers(NB-3,NB,len(m_));INST={'base':I0,'conc':I1}
co,ab,ace_=C.conta.to_numpy(np.int64),C.t_abertura.to_numpy(),C.aceita.to_numpy()
AL=[(co,ab),(co[ace_],ab[ace_]+7*DAY),(co[~ace_],ab[~ace_]+7*DAY)]   # abertura; aceita e rejeitada apos 7 dias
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
    d=dict(X=np.column_stack([f32(v) for v in F.values()]),O=f32(np.concatenate(own,1)),y=y[k],z=z[k],vit=dv[k],conta=k.astype(np.int32),h=np.full(len(k),h_,np.int32))
    G,V=visto(ps,pr,np.zeros(n,np.int64),ind,outd,pas,cs);d['Gt']=f32(G);d['Vt']=f32(np.concatenate(V['t'],1))   # uma so instituicao = rede inteira
    for nm,I in INST.items():
        G,V=visto(ps,pr,I,ind,outd,pas,cs);d['G_'+nm]=f32(G);d['Vp_'+nm]=f32(np.concatenate(V['p'],1));d['Vt_'+nm]=f32(np.concatenate(V['t'],1))
        e=np.zeros(n,bool);x=mf&(I[S[w]]!=I[Rr[w]]);e[Rr[w][x]]=1;d['ext_'+nm]=e[k]
    if teste:d['_']=(ps,pr,ind,outd,pas,cs,k)
    return d
def junta(hs):
    with TP(3) as ex:L=list(ex.map(snap,hs))
    return {k:np.concatenate([d[k] for d in L]) for k in L[0]}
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
    X=[d['X'][i]]
    if q in('C','N4'):X+=[d['Gt'][i]]
    else:X+=[d['G_'+ce][i]]
    if q=='N4':
        O,V=d['O'][i],d['Vt'][i];X+=[np.c_[O[:,2*j:2*j+2],V[:,3*j:3*j+3]] for j in range(3)]   # mesma ordem de colunas de exp_gb.py
    if q=='N1':X+=[d['O'][i],d['Vp_'+ce][i]]
    if q=='N2':X+=[d['O'][i],d['Vt_'+ce][i][:,AB],d['Vp_'+ce][i][:,DE]]
    if q=='N3':X+=[d['O'][i],d['Vt_'+ce][i]]
    return np.concatenate(X,1)
def treina(q,ce,mod,m=None):
    l=tr['y'];m=np.ones(len(l),bool) if m is None else m;ng=np.flatnonzero(m&~l);i=np.r_[np.flatnonzero(m&l),np.random.default_rng(seed).choice(ng,min(60000,len(ng)),replace=False)]
    M=GB(max_iter=300,early_stopping=False,class_weight='balanced',random_state=seed) if mod=='gb' else RF(100,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=seed,n_jobs=3)
    return M.fit(mat(tr,q,ce,i),l[i])
def esc(M,q,ce,ix):return np.concatenate([M.predict_proba(mat(te,q,ce,ix[j:j+200000]))[:,1] for j in range(0,len(ix),200000)])
y=te['y'];P=np.flatnonzero(y);tudo=np.arange(len(y));casos={};nge=lambda sn,sp:len(sn)-np.searchsorted(np.sort(sn),sp,side='left')
def grava(nm,s,ce,local=False):
    I=INST[ce][te['conta']];sp=s[P];nb=np.zeros(len(P),int)
    for b in range(NB):x=I[P]==b;nb[x]=nge(s[(I==b)&~y],sp[x])
    k=np.argsort(-sp,kind='stable');casos[nm]=dict(s=sp[k].tolist(),neg=None if local else nge(s[~y],sp)[k].tolist(),negb=nb[k].tolist(),inst=I[P][k].tolist(),rede=te['z'][P][k].tolist(),vit=te['vit'][P][k].astype(int).tolist(),ext=te['ext_'+ce][P][k].astype(int).tolist())
for q,ce,mod in [('C','base','gb'),('N4','base','gb')]+[(q,ce,'gb') for ce in INST for q in ('N0','N1','N2','N3')]+[(q,'base','rf') for q in ('N0','N1','N2','N3')]:
    grava(f'{mod}_{ce}_{q}',esc(treina(q,ce,mod),q,ce,tudo),ce)
Itr,Ite=I0[tr['conta']],I0[te['conta']];pl=[int((tr['y']&(Itr==b)).sum()) for b in range(NB)]
for q in ('N1','N2','N3'):
    s=np.zeros(len(y))
    for b in range(NB):ix=np.flatnonzero(Ite==b);s[ix]=esc(treina(q,'base','gb',Itr==b),q,'base',ix)
    grava('local_base_'+q,s,'base',True)
from sklearn.metrics import average_precision_score
def apg(c):
    s=np.array(c['s']);p=np.unique(-s,return_inverse=True)[1];cu=np.searchsorted(p,p,side='right');return float((cu/(cu+np.array(c['neg']))).mean())
info=dict(seed=seed,linhas=len(y),pos=len(P),pos_treino_local=pl,t_atr=t_atr,t=round(time.time()-t0))
f=aqui.parent/'complementar'/'res_gb'/f'{seed}.json'
if f.exists():
    R=json.load(open(f));info['confere']={}
    for a_,b_ in (('C','corr_C'),('N4','corr_S7')):
        x,r=apg(casos['gb_base_'+a_]),R['casos'][b_];info['confere'][a_]=[round(x,5),round(r['ap'],5),R['its'][b_][0]];assert len(P)==len(r['pos']) and len(y)==r['n'],'conjunto de teste diferente'
        if R['its'][b_][0]==300:assert abs(x-r['ap'])<1e-3,('nao reproduz',a_,x,r['ap'])
json.dump(dict(**info,casos=casos),open(aqui/'res'/f'{seed}.json','w'));print(info,{k:round(apg(c),3) for k,c in casos.items() if c['neg'] is not None},flush=True)
