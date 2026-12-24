"""Roda o experimento final: sementes 101 a 110, 8 casos cada. Pode ser interrompido e chamado de novo: pula o que ja terminou.
Uso: python exp_roda.py <pasta para copiar os resultados>. Impede a suspensao do Windows enquanto roda."""
import sys,json,time,shutil,subprocess,pathlib,ctypes,os
for v in ('FUTURO','NULO','SO_TREINO'):os.environ.pop(v,None)
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
aqui=pathlib.Path(__file__).resolve().parent;exp=aqui.parent/'exp';dest=pathlib.Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
CASOS=[('0.05','10','0.5')]+[(r,'10','0.5','curto') for r in ('0','0.01','0.1')]+[('0.05',a,'0.5','curto') for a in ('5','60')]+[('0.05','10',p,'curto') for p in ('0.25','0.75')]
def ok(f):
    try:json.load(open(f));return True
    except Exception:return False
def roda(a,log):
    for i in (1,2):
        with open(log,'a') as f:c=subprocess.run([sys.executable,*map(str,a)],stdout=f,stderr=subprocess.STDOUT,cwd=aqui).returncode
        if c==0:return True
        print('FALHA',a[1:],'codigo',c,'tentativa',i,flush=True);time.sleep(30)
    return False
t0=time.time();falhas=0
for s in range(101,111):
    m=exp/f'100000_{s}';pronto=m/'mundo_ok'
    if not pronto.exists():
        if not roda([aqui/'exp_gera.py',s,100000],dest/f'log_{s}.txt'):falhas+=1;continue
        pronto.touch()
    for c in CASOS:
        rot='r%g_a%g_p%g'%tuple(map(float,c[:3]));f=m/rot/'final.json'
        if not ok(f) and not roda([aqui/'exp_final.py',m,*c],dest/f'log_{s}.txt'):falhas+=1;continue
        d=dest/f'100000_{s}'/rot;d.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d/'final.json');print(s,rot,round((time.time()-t0)/60),'min',flush=True)
print('FIM falhas',falhas);sys.exit(falhas>0)
