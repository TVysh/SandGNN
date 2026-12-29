// 2D-песок: диски разного размера, вращение, трение (пружина + предел Кулона), сопротивление качению.
// ./sim seed width height x0 mu mu_roll out.bin
// Сначала зёрна насыпаются между двумя заслонками, затем заслонки убираются и пишутся кадры.
// Файл: int32 N, int32 F, float32 r[N], float32 x[F][N][2]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define R0 0.006f
#define K 2e6f
#define KT 1e6f
#define GN 1300.f
#define GT 300.f
#define G 10.f
#define DT 4e-5f
#define SUB 100
#define FRAMES 300
#define SETTLE 40000
#define W 1.0f
#define NM 1200
static float x[NM],y[NM],vx[NM],vy[NM],om[NM],r[NM],m[NM],fx[NM],fy[NM],tq[NM];
static float xi[NM][NM+4],ph[NM][NM+4];           // память контакта: сдвиг и качение
static int pa[NM*20],pb[NM*20],np,N; static float mu,mur,L,Rw,FL,ox,oy,Ro;
static float fr(void){return rand()/(float)RAND_MAX;}
static float clampf(float a,float l){return a>l?l:(a<-l?-l:a);}
static void hit(int a,int b,int slot,float nx,float ny,float pen){ // b<0: стенка
  float wx=b<0?0:vx[b],wy=b<0?0:vy[b],wo=b<0?0:om[b],rb=b<0?0:r[b];
  float dvx=vx[a]-wx,dvy=vy[a]-wy,vn=dvx*nx+dvy*ny;
  float fn=K*pen-GN*vn; if(fn<0)fn=0;
  float tx=-ny,ty=nx,vt=dvx*tx+dvy*ty-om[a]*r[a]-wo*rb;
  float *s=&xi[a][slot],*p=&ph[a][slot],lim=mu*fn;
  *s=clampf(*s+vt*DT,lim/KT);
  float ft=clampf(-KT**s-GT*vt,lim);
  float re=b<0?r[a]:r[a]*rb/(r[a]+rb)*2, kr=KT*re*re, tl=mur*re*fn;
  *p=clampf(*p+(om[a]-wo)*DT,tl/kr+1e-12f);
  float tr=clampf(-kr**p-0.1f*GT*re*re*(om[a]-wo),tl);
  float X=fn*nx+ft*tx,Y=fn*ny+ft*ty;
  fx[a]+=X;fy[a]+=Y;tq[a]+=-r[a]*ft+tr;
  if(b>=0){fx[b]-=X;fy[b]-=Y;tq[b]+=-rb*ft-tr;}
}
static void step(int s){
  if(s%20==0){np=0;for(int a=0;a<N;a++)for(int b=a+1;b<N;b++){float dx=x[a]-x[b],dy=y[a]-y[b],c=r[a]+r[b]+0.006f;
    if(dx*dx+dy*dy<c*c&&np<NM*20){pa[np]=a;pb[np++]=b;} else {xi[a][b]=ph[a][b]=0;}}}
  for(int a=0;a<N;a++){fx[a]=0;fy[a]=-G*m[a];tq[a]=0;}
  for(int k=0;k<np;k++){int a=pa[k],b=pb[k];float dx=x[a]-x[b],dy=y[a]-y[b],d2=dx*dx+dy*dy,c=r[a]+r[b];
    if(d2<c*c){float d=sqrtf(d2)+1e-9f;hit(a,b,b,dx/d,dy/d,c-d);} else xi[a][b]=ph[a][b]=0;}
  for(int a=0;a<N;a++){
    if(y[a]<FL+r[a])hit(a,-1,NM,0,1,FL+r[a]-y[a]); else xi[a][NM]=ph[a][NM]=0;
    if(x[a]<L+r[a])hit(a,-1,NM+1,1,0,L+r[a]-x[a]); else xi[a][NM+1]=ph[a][NM+1]=0;
    if(x[a]>Rw-r[a])hit(a,-1,NM+2,-1,0,x[a]-Rw+r[a]); else xi[a][NM+2]=ph[a][NM+2]=0;}
  for(int a=0;a<N;a++){float dx=x[a]-ox,dy=y[a]-oy,d=sqrtf(dx*dx+dy*dy);   // круглое препятствие
    if(d<Ro+r[a])hit(a,-1,NM+3,dx/d,dy/d,Ro+r[a]-d); else xi[a][NM+3]=ph[a][NM+3]=0;}
  for(int a=0;a<N;a++){vx[a]+=DT*fx[a]/m[a];vy[a]+=DT*fy[a]/m[a];om[a]+=DT*tq[a]/(0.5f*m[a]*r[a]*r[a]);
    x[a]+=DT*vx[a];y[a]+=DT*vy[a];}
}
int main(int c,char**v){
  srand(atoi(v[1]));float cw=atof(v[2]),ch=atof(v[3]),x0=atof(v[4]);mu=atof(v[5]);mur=atof(v[6]);ox=atof(v[8]);oy=atof(v[9]);Ro=atof(v[10]);
  N=(int)(0.82f*cw*ch/(3.14159f*R0*R0)); if(N>NM)N=NM;
  float g=2.6f*R0;int nx=(int)(cw/g);
  for(int i=0;i<N;i++){r[i]=R0*(0.8f+0.4f*fr());m[i]=r[i]*r[i]/(R0*R0);
    x[i]=x0+(i%nx+0.5f)*cw/nx+(fr()-.5f)*0.1f*R0;y[i]=oy+Ro+0.012f+(i/nx+0.5f)*g;vx[i]=(fr()-.5f)*0.5f;}
  L=x0;Rw=x0+cw;FL=oy+Ro+0.012f; for(int s=0;s<SETTLE;s++)step(s);
  L=0;Rw=W;FL=0; for(int i=0;i<N;i++){vx[i]=vy[i]=om[i]=0;xi[i][NM]=ph[i][NM]=0;xi[i][NM+1]=xi[i][NM+2]=ph[i][NM+1]=ph[i][NM+2]=0;}
  FILE*o=fopen(v[7],"wb");int F=FRAMES;fwrite(&N,4,1,o);fwrite(&F,4,1,o);fwrite(r,4,N,o);fwrite(&ox,4,1,o);fwrite(&oy,4,1,o);fwrite(&Ro,4,1,o);
  for(int f=0;f<F;f++){for(int i=0;i<N;i++){fwrite(&x[i],4,1,o);fwrite(&y[i],4,1,o);}for(int s=0;s<SUB;s++)step(s);}
  fclose(o);return 0;}
