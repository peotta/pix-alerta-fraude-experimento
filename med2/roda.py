"""Roda as sementes 101 a 110, ate 2 ao mesmo tempo, so abrindo outra se houver memoria. Pula as prontas. Uso: roda.py <pasta exp> <pasta exp_adapta> <pasta de trabalho>"""
import subprocess,sys,time,os,ctypes,pathlib
aqui=pathlib.Path(__file__).resolve().parent
class E(ctypes.Structure):_fields_=[('l',ctypes.c_ulong),('c',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in 'abcdefg']
def livre():m=E();m.l=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.b/2**30
fila=[(M,s) for M in ('base','p9') for s in range(101,111) if not (aqui/'res'/f'{M}_{s}.json').exists()];viv={};t0=time.time();ult=0;falhas=[];minimo=99
env=dict(os.environ,OMP_NUM_THREADS='4',PYTHONIOENCODING='utf-8')
while fila or viv:
    minimo=min(minimo,livre())
    for s,p in list(viv.items()):
        if p.poll() is not None:
            print(s,'ok' if p.returncode==0 else f'FALHOU {p.returncode}',round(time.time()-t0),'s',flush=True);viv.pop(s)
            if p.returncode:falhas.append(s)
    if fila and len(viv)<2 and livre()>2.9 and time.time()-ult>75:
        s=M,z=fila.pop(0);ult=time.time();viv[s]=subprocess.Popen([sys.executable,str(aqui/'med2.py'),f'{sys.argv[1]}/100000_{z}',sys.argv[2],sys.argv[3],M],stdout=open(aqui/'res'/f'log_{M}_{z}.txt','w'),stderr=subprocess.STDOUT,env=env)
    time.sleep(3)
print('fim',round(time.time()-t0),'s; falhas',falhas,'; menor memoria livre %.1f GB'%minimo)
