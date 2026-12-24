"""Gera um mundo do PixSim. Uso: python exp_gera.py <semente> <contas>"""
import sys,time,pathlib,ctypes
from ctypes import wintypes as w
class M(ctypes.Structure):_fields_=[('cb',w.DWORD),('pf',w.DWORD)]+[(k,ctypes.c_size_t) for k in 'abcdefgh']
def pico():
    m=M();m.cb=ctypes.sizeof(m);k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=w.HANDLE
    f=ctypes.windll.psapi.GetProcessMemoryInfo;f.argtypes=[w.HANDLE,ctypes.POINTER(M),w.DWORD];f(k.GetCurrentProcess(),ctypes.byref(m),m.cb);return round(m.a/2**30,2)
if __name__=='__main__':
    base=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'repo'))
    from pixsim import load_config
    from pixsim.runner import prepare
    from pixsim.fraud import inject_fraud
    s,N=int(sys.argv[1]),int(sys.argv[2]);t0=time.time()
    cfg=load_config(base/'repo/configs/baseline.yaml',overrides={'seed':s,'population':{'n_accounts':N,'mule_recruitment':'background'},'fraud':{'target_accepted_per_month':2000*N/1e5}})
    pop,legit,rng=prepare(cfg,use_cache=False);print('trafego',round(time.time()-t0),'s pico',pico(),'GB',flush=True)
    tx,fr,co=inject_fraud(pop,cfg,rng,legit);del legit
    for c in ('role','label'):tx[c]=tx[c].astype(str)
    o=base/'exp'/f'{N}_{s}';o.mkdir(parents=True,exist_ok=True)
    for k,v in zip(('transacoes','fraudes','atribuicao','contas'),(tx,fr,co,pop.accounts)):v.to_parquet(o/f'{k}.parquet')
    print('total',round(time.time()-t0),'s pico',pico(),'GB; tx',len(tx),'mulas',int(pop.accounts.is_mule.sum()),'aneis',int(tx.ring_id.max()+1))
