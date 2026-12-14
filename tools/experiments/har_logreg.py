import numpy as np, time
from tarang.ml.data import load_envs
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
d=load_envs('data/cache',['E01']); A=d['amp'].astype(np.float32); s=d['subj']; a=d['act']; q=d['seq']
W=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 10
feats=[];lab=[];sub=[];seqid=[]
for k in np.unique(q):
    ix=np.where(q==k)[0]; x=A[ix]                     # (T,10,3,114)
    x=x/(x.mean((0,1),keepdims=True)+1e-3)            # per-sequence gain normalisation
    flat=x.reshape(-1,3,114)                          # packets
    for st in range(0,len(ix)-W+1,W//2):
        w=flat[st*10:(st+W)*10]
        f=np.concatenate([w.std(0).ravel(), np.abs(np.diff(w,axis=0)).mean(0).ravel(), (w.mean(0)).ravel()])
        feats.append(f); lab.append(a[ix[0]]); sub.append(s[ix[0]]); seqid.append(k)
X=np.array(feats); y=np.array(lab); sub=np.array(sub); seqid=np.array(seqid)
tr=np.isin(sub,range(1,9)); te=np.isin(sub,[9,10])
sc=StandardScaler().fit(X[tr]); 
for C in [0.01,0.1]:
    clf=LogisticRegression(C=C,max_iter=300).fit(sc.transform(X[tr]),y[tr])
    pr=clf.predict_proba(sc.transform(X[te])); acc=(pr.argmax(1)+1==y[te]).mean()
    # sequence-level vote
    sv=[]
    for k in np.unique(seqid[te]):
        m=seqid[te]==k; sv.append(np.log(pr[m]+1e-9).sum(0).argmax()+1==y[te][m][0])
    print(f'W={W} C={C} window acc {acc:.3f} sequence acc {np.mean(sv):.3f} (chance {1/27:.3f}) n_windows {te.sum()}')
