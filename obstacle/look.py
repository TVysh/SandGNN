import numpy as np
def load(f):
    N,F=np.fromfile(f,dtype=np.int32,count=2)
    d=np.fromfile(f,dtype=np.float32,offset=8); return d[:N].copy(), d[N+3:].reshape(F,N,2).copy(), d[N:N+3].copy()   # радиусы, кадры, препятствие
def angle(p,r,nb=0.02):
    """угол склона: прямая по поверхности кучи, средний по свободным сторонам"""
    x,y=p[:,0],p[:,1]+r; b=np.floor(x/nb).astype(int)
    xs=np.array([(k+.5)*nb for k in np.unique(b)]); h=np.array([y[b==k].max() for k in np.unique(b)])
    i=h.argmax(); H=h.max(); out=[]
    for s in (slice(None,i+1),slice(i,None)):
        X,Y=xs[s],h[s]; q=(Y>0.15*H)&(Y<0.9*H)
        if q.sum()>=3: out.append(np.degrees(np.arctan(abs(np.polyfit(X[q],Y[q],1)[0]))))
    return float(np.mean(out)) if out else float('nan')
