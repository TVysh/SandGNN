"""python train.py ШУМ(доля std ускорения) МИНУТЫ ВЫХОД"""
import sys,time,math,torch
from gnn import *
torch.set_num_threads(1); torch.manual_seed(0)
k,T,out=float(sys.argv[1]),float(sys.argv[2])*60,sys.argv[3]
tr=load_all(40); st=stats(tr); s=k*st['a_std']; m=GNN(5,st); opt=torch.optim.Adam(m.parameters(),1e-3)
print('v_std',st['v_std'].item(),'a_std',st['a_std'].item(),flush=True)
if len(sys.argv)>4: m.load_state_dict(torch.load(sys.argv[4])['model'])   # дообучение
LR=5e-4 if len(sys.argv)>4 else 1e-3
t0=time.time();run=1.;n=0
while time.time()-t0<T:
    for g in opt.param_groups: g['lr']=1e-5+LR*.5*(1+math.cos(math.pi*min(1,(time.time()-t0)/T)))
    r,x,o=tr[torch.randint(40,(1,)).item()]
    # половина примеров из активной фазы обрушения
    hi=x.shape[0]-1 if torch.rand(1)<.5 else 170
    t=torch.randint(C,hi,(1,)).item()
    h=x[t-C:t+1].transpose(0,1).clone()
    if k>0: h[:,1:]+=torch.cumsum(torch.cumsum(torch.randn(len(r),C,2)*s/C**.5,1),1)
    a=(x[t+1]-2*h[:,-1]+h[:,-2]-st['a_mean'])/st['a_std']
    loss=((m(h,r,o,*build_graph(h[:,-1]))-a)**2).mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    run=.995*run+.005*loss.item();n+=1
    if n%1000==0: print(n,f'{run:.4f}',f'{time.time()-t0:.0f}s',flush=True); torch.save(dict(model=m.state_dict(),st=st),out)
torch.save(dict(model=m.state_dict(),st=st),out);print('done',n)
