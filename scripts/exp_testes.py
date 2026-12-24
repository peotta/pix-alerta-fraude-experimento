import numpy as np
from sklearn.metrics import average_precision_score as S
from exp_final import ap,ordena
g=np.random.default_rng(0);p=0;q=0
for i in range(500):
    n=g.integers(20,400);y=g.random(n)<g.uniform(.05,.6);s=np.round(g.random(n)+y*.2,g.integers(1,5));w=g.integers(0,4,n).astype(float);w[~y]=1
    if w[y].sum()==0:continue
    k,ne,po=ordena(s[y],s[~y]);p=max(p,abs(ap(ne,w[y][k],po)-S(y,s,sample_weight=w)));q+=1
print(q,'casos; maior diferenca para o scikit-learn',p);assert p<1e-9
