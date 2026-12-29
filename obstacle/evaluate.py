import numpy as np,torch
from gnn import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection as EC
X=load_all()[40:];G={}
def info(n,P):
    L=[];top=[];h=[];pen=[];ov=[];fl=[]
    for (r,x,o),p in zip(X,P):
        q=p[-1];on=((q-o[:2]).norm(dim=1)<o[2]+3*D)&(q[:,1]>o[1]);L.append(((q[:,0]<o[0])&~on).float().mean().item()*100);top.append(int(on.sum()))
        h.append(q[~on][:,1].max().item());pen.append(((o[2]+r-(p[C+1:]-o[:2]).norm(dim=-1)).max()/D).item());fl.append((p[:,:,1]<0).any().item())
        i,j=build_graph(q);ov.append(((r[i]+r[j]-(q[i]-q[j]).norm(dim=1)).max()/D).item())
    print(f'{n}: слева% {np.round(L,0)} на шаре {top} высота {np.mean(h):.3f} заход в шар max {max(pen):.2f}d налезание ср {np.mean(ov):.2f}d под пол {sum(fl)}');return np.array(L)
T=info('симулятор',[x for _,x,_ in X])
for n,f in (('без шума','clean.pt'),('шум 0.1','noise.pt')):
    ck=torch.load(f);m=GNN(5,ck['st']);m.load_state_dict(ck['model']);G[n]=[m.rollout(x[:C+1].transpose(0,1),r,o,294) for r,x,o in X]
    L=info(n,G[n]);E=np.array([((q-x).norm(dim=-1).mean(1)/D).numpy() for q,(_,x,_) in zip(G[n],X)])
    print('   ошибка@50,100,299',E.mean(0)[[50,100,299]].round(2),'по сценам',E[:,-1].round(1),'|Δслева| п.п.',np.abs(L-T).mean().round(1))
    if n=='без шума': k=int(np.argsort(E[:,-1])[4])
r,x,o=X[k];print('сцена',k+40,'зёрен',len(r))
fig,ax=plt.subplots(1,2,figsize=(11,3.9),dpi=100);fig.subplots_adjust(.015,.03,.985,.83,.03);cs=[]
sh=np.where(x[0,:,0]<x[0,:,0].median(),'#d9a441','#b5651d')
for a,n,p in zip(ax,('Симулятор (физика)','Нейросеть (предсказание)'),(x,G['без шума'][k])):
    c=EC(2*r.numpy(),2*r.numpy(),0*r.numpy(),units='xy',offsets=p[0].numpy(),offset_transform=a.transData,facecolors=sh);a.add_collection(c);cs.append((c,p.numpy()))
    a.add_patch(plt.Circle(o[:2].tolist(),o[2].item(),color='#3d4f63'));a.set_xlim(0,1);a.set_ylim(0,x[0,:,1].max().item()+.03);a.set_aspect('equal');a.set_xticks([]);a.set_yticks([]);a.set_facecolor('#f4f6f8');a.set_title(n,fontsize=13)
s=fig.suptitle('',fontsize=10)
for f in range(0,300,2):
    for c,p in cs:c.set_offsets(p[f])
    s.set_text(f'Кадр {f} из 299');fig.savefig(f'fr/{f//2:03d}.png')
