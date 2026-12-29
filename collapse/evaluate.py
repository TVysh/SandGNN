import subprocess,time,json,numpy as np,torch
from gnn import *; from look import angle,load as rd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
X=load_all()[40:]; G={}
for n,f in [('GNN с шумом','noise2.pt'),('GNN без шума','clean2.pt')]:
    ck=torch.load(f);m=GNN(5,ck['st']);m.load_state_dict(ck['model']);t=time.time()
    G[n]=[m.rollout(x[:C+1].transpose(0,1),r,294) for r,x in X]; print(n,'сек на сцену',(time.time()-t)/8)
def row(n,P):
    a=[angle(p[-1].numpy(),r.numpy()) for (r,_),p in zip(X,P)]
    h=[p[-1][:,1].max().item() for p in P]; w=[np.ptp(np.percentile(p[-1][:,0].numpy(),[2.5,97.5])) for p in P]
    j=[(p[-1]-p[-2]).norm(dim=1).mean().item()/D for p in P]
    pen=[]
    for (r,_),p in zip(X,P):
        i,k=build_graph(p[-1]); o=(r[i]+r[k]-(p[-1][i]-p[-1][k]).norm(dim=1)); pen.append((o.max()/D).item())
    print(f'{n:14s} угол {np.nanmean(a):.1f} высота {np.mean(h):.3f} ширина95 {np.mean(w):.3f} дрожание {np.mean(j):.4f}d/кадр макс.перекрытие {np.mean(pen):.2f}d', 'углы',np.round(a,1)); return a
aT=row('симулятор',[x for _,x in X]); E={}
for n in G:
    a=row(n,G[n]); E[n]=np.array([((q-x).norm(dim=-1).mean(1)/D).numpy() for q,(_,x) in zip(G[n],X)])
    print('  ошибка@50,100,299',E[n].mean(0)[[50,100,299]].round(2),'по сценам',E[n][:,-1].round(2),'|Δугла|',np.nanmean(np.abs(np.array(a)-aT)).round(1))
e=E['GNN с шумом'][:,-1]; k=int(np.argsort(e)[len(e)//2]); print('сцена',k+40,'N',len(X[k][0]))
rng=np.random.default_rng(0)                       # те же параметры, что при генерации
for i in range(41+k): w=rng.uniform(.14,.26);h=rng.uniform(.14,.28);x0=rng.uniform(.05,.95-w)
subprocess.run(['./sim',str(140+k),f'{w:.3f}',f'{h:.3f}',f'{x0:.3f}','0.3','0','old.bin']); r0,x0_=rd('old.bin'); print('без трения качения угол',angle(x0_[-1],r0))
r,x=X[k]; pan=[('Симулятор: песок с трением',x,r),('Нейросеть (GNN с шумом)',G['GNN с шумом'][k],r),('Нейросеть (GNN без шума)',G['GNN без шума'][k],r),('Симулятор: слабое трение, без трения качения',torch.tensor(x0_),torch.tensor(r0))]
fig,ax=plt.subplots(2,2,figsize=(10,4.9),dpi=100); fig.subplots_adjust(.02,.03,.98,.88,.04,.22)
top=float(x[0,:,1].max())+.03; cs=[]
for a,(n,p,q) in zip(ax.flat,pan):
    p=np.asarray(p);q=np.asarray(q)
    sh=np.random.default_rng(1).choice(['#d9b778','#c9a15c','#b98d4a','#e3c78f'],len(q))
    c=EllipseCollection(2*q,2*q,0*q,units='xy',offsets=p[0],offset_transform=a.transData,facecolors=sh,edgecolors='none'); a.add_collection(c); cs.append((c,p))
    a.set_xlim(0,1);a.set_ylim(0,top);a.set_aspect('equal');a.set_xticks([]);a.set_yticks([]);a.set_facecolor('#f4f6f8');a.set_title(n,fontsize=10)
T=fig.suptitle('',fontsize=10)
for f in range(0,300,3):
    for c,p in cs:c.set_offsets(p[f])
    T.set_text(f'Кадр {f} из 299'); fig.savefig(f'fr/{f//3:03d}.png')
