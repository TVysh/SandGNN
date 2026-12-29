"""SandGNN v2: у зёрен разный радиус, он входит в признаки узлов и рёбер."""
import torch, torch.nn as nn
from look import load as _load
C, RAD, LAT, D = 5, 0.021, 64, 0.012   # история, радиус соседства, размер вектора, средний диаметр
def load_all(n=48):
    out=[]
    for i in range(n):
        out.append(tuple(torch.tensor(z) for z in _load(f'data/{i:02d}.bin')))
    return out
def stats(tr):
    v=torch.cat([(x[1:]-x[:-1]).reshape(-1,2) for _,x,_o in tr]); a=torch.cat([(x[2:]-2*x[1:-1]+x[:-2]).reshape(-1,2) for _,x,_o in tr])
    return dict(v_std=v.std(),a_mean=a.mean(0),a_std=a.std())
def mlp(i,o,norm=True):
    l=[nn.Linear(i,LAT),nn.ReLU(),nn.Linear(LAT,o)]
    return nn.Sequential(*l,nn.LayerNorm(o)) if norm else nn.Sequential(*l)
def build_graph(p):
    d=torch.cdist(p,p); d.fill_diagonal_(9.)   # без петель: зерно не сосед самому себе
    return torch.nonzero(d<RAD,as_tuple=True)
class GNN(nn.Module):
    def __init__(s,M,st):
        super().__init__(); s.st=st
        s.enc_n=mlp(2*C+7,LAT); s.enc_e=mlp(4,LAT)
        s.eu=nn.ModuleList([mlp(3*LAT,LAT) for _ in range(M)]); s.nu=nn.ModuleList([mlp(2*LAT,LAT) for _ in range(M)])
        s.dec=mlp(LAT,2,False)
    def forward(s,h,r,o,i,j):
        p=h[:,-1]; v=(h[:,1:]-h[:,:-1])/s.st['v_std']
        wall=((torch.stack([p[:,1],p[:,0],1-p[:,0]],1)-r[:,None])/D).clamp(-1,1.5)
        q=p-o[:2]; dq=q.norm(dim=1,keepdim=True); gq=((dq-o[2]-r[:,None])/D).clamp(-1,1.5)   # зазор до препятствия
        obs=torch.cat([gq,q/dq*(gq<1.5)],1)                                             # и направление от него
        n=s.enc_n(torch.cat([v.reshape(len(p),-1),wall,obs,(r[:,None]/D-.5)*5],1))
        rel=(p[i]-p[j])/D; d=rel.norm(dim=1,keepdim=True); gap=d-((r[i]+r[j])/D)[:,None]   # зазор между зёрнами
        e=s.enc_e(torch.cat([rel,d,gap*3],1))
        for eu,nu in zip(s.eu,s.nu):
            e=e+eu(torch.cat([e,n[j],n[i]],1))
            n=n+nu(torch.cat([n,torch.zeros_like(n).index_add_(0,i,e)],1))
        return s.dec(n)
    @torch.no_grad()
    def rollout(s,h,r,o,steps):
        h=h.clone(); out=list(h.transpose(0,1))
        for _ in range(steps):
            a=s(h,r,o,*build_graph(h[:,-1]))*s.st['a_std']+s.st['a_mean']
            p=2*h[:,-1]-h[:,-2]+a; h=torch.cat([h[:,1:],p[:,None]],1); out.append(p)
        return torch.stack(out)
