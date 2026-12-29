"""Генерация 48 сцен. Запускать из папки collapse или obstacle: python3 ../make_data.py"""
import os,subprocess,numpy as np
obs=os.path.basename(os.getcwd())=='obstacle'; os.makedirs('data',exist_ok=True); os.makedirs('fr',exist_ok=True)
rng=np.random.default_rng(1 if obs else 0)
for i in range(48):
    if obs:
        w=rng.uniform(.14,.22);h=rng.uniform(.13,.2);Ro=rng.uniform(.04,.065);oy=rng.uniform(.11,.16);ox=rng.uniform(.35,.65);x0=ox-w/2+rng.uniform(-.05,.05);s=i+500;e=[f'{ox:.3f}',f'{oy:.3f}',f'{Ro:.3f}']
    else:
        w=rng.uniform(.14,.26);h=rng.uniform(.14,.28);x0=rng.uniform(.05,.95-w);s=i+100;e=[]
    subprocess.run(['./sim',str(s),f'{w:.3f}',f'{h:.3f}',f'{x0:.3f}','0.8','0.5',f'data/{i:02d}.bin',*e],check=True)
print('готово')
