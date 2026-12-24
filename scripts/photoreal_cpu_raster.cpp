// Tile-based EWA front-to-back rasterization and analytic backward, CPU reference.
// Inputs: [u,v, inverse covariance xx,xy,yy, opacity, RGB, depth] per splat.
// The same sorted tile lists are used in backward. No fixed-size sprite kernel.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <omp.h>
using std::vector;
struct Entry {int i,x0,x1,y0,y1;};
struct Raster {int w,h,n,tile,nx,ny; vector<vector<Entry>> tiles;};
static constexpr float cutoff = 1.f/255.f;
static constexpr float maxalpha=.99f;
static constexpr float sig2=11.1f;
extern "C" void* raster_init(const float* p,int n,int w,int h,int tile){
 auto *r=new Raster{w,h,n,tile,(w+tile-1)/tile,(h+tile-1)/tile,{}};
 r->tiles.resize(r->nx*r->ny);
 vector<int> ids(n);for(int i=0;i<n;++i)ids[i]=i;
 std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return p[10*a+9]<p[10*b+9];});
 for(int i:ids){
  const float* s=p+10*i;
  float det=s[2]*s[4]-s[3]*s[3];
  if (!(det>0 && s[9]>.02f && s[5]>cutoff))continue;
  float rx=std::sqrt(sig2*s[4]/det),ry=std::sqrt(sig2*s[2]/det);
  if(!std::isfinite(rx+ry+s[0]+s[1]))continue;
  if(s[0]+rx<0||s[0]-rx>w-1||s[1]+ry<0||s[1]-ry>h-1)continue;
  int x0=(int)std::max(0.f,std::ceil(s[0]-rx)),x1=(int)std::min((float)(w-1),std::floor(s[0]+rx));
  int y0=(int)std::max(0.f,std::ceil(s[1]-ry)),y1=(int)std::min((float)(h-1),std::floor(s[1]+ry));
  if(x1<x0||y1<y0)continue;
  for(int ty=y0/tile;ty<=y1/tile;++ty)for(int tx=x0/tile;tx<=x1/tile;++tx)
   r->tiles[ty*r->nx+tx].push_back({i,std::max(tx*tile,x0),std::min((tx+1)*tile-1,x1),std::max(ty*tile,y0),std::min((ty+1)*tile-1,y1)});
 }
 return r;
}
static inline float opacity(const float* s,float dx,float dy,float &ex){
 float q=s[2]*dx*dx+2*s[3]*dx*dy+s[4]*dy*dy;
 if(q>sig2||q<0)return 0;
 ex=std::exp(-.5f*q);
 float a=std::min(maxalpha,s[5]*ex);
 return a>=cutoff?a:0;
}
extern "C" void raster_forward(void* v,const float* p,const float* bg,float* out,float* trans,int threads){
 auto *r=(Raster*)v;int w=r->w,h=r->h;
 std::fill(out,out+3*w*h,0.f);std::fill(trans,trans+w*h,1.f);
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
 for(int t=0;t<(int)r->tiles.size();++t){
  for(auto &e:r->tiles[t]){
   const float*s=p+10*e.i;
   for(int y=e.y0;y<=e.y1;++y)for(int x=e.x0;x<=e.x1;++x){
    int k=y*w+x;float T=trans[k];if(T<1.e-4f)continue;
    float ex=0,a=opacity(s,x-s[0],y-s[1],ex);if(a==0)continue;
    float wt=T*a;float*o=out+3*k;
    for(int c=0;c<3;++c)o[c]+=wt*s[6+c];trans[k]=T*(1-a);
   }
  }
  int tx=t%r->nx,ty=t/r->nx;
  for(int y=ty*r->tile;y<std::min(h,(ty+1)*r->tile);++y)
   for(int x=tx*r->tile;x<std::min(w,(tx+1)*r->tile);++x){
    int k=y*w+x;for(int c=0;c<3;++c)out[3*k+c]+=trans[k]*bg[c];
   }
 }
}
extern "C" void raster_backward(void* v,const float*p,const float*out,const float*go,float*gp,int threads){
 auto*r=(Raster*)v;int w=r->w,h=r->h,n=r->n;
 // Replay prefix; derive remaining color from the final composited pixel.
 // dI/da=T*c - (I-prefix-T*a*c)/(1-a), including background.
 vector<float> local((size_t)threads*n*10,0.f);
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
 for(int t=0;t<(int)r->tiles.size();++t){
  int tx=t%r->nx,ty=t/r->nx,ts=r->tile;
  vector<float> prefix(3*ts*ts,0.f),trans(ts*ts,1.f);
  float* g=local.data()+(size_t)omp_get_thread_num()*n*10;
  for(auto&e:r->tiles[t]){
   const float*s=p+10*e.i;float*d=g+10*e.i;
   for(int y=e.y0;y<=e.y1;++y)for(int x=e.x0;x<=e.x1;++x){
    int k=y*w+x,l=(y-ty*ts)*ts+x-tx*ts;
    float T=trans[l];if(T<1.e-4f)continue;
    float dx=x-s[0],dy=y-s[1],ex=0,a=opacity(s,dx,dy,ex);if(a==0)continue;
    float wt=T*a,da=0;float* pref=prefix.data()+3*l;
    for(int c=0;c<3;++c){
     float col=s[6+c],q=go[3*k+c];
     da+=q*(T*col-(out[3*k+c]-pref[c]-wt*col)/(1-a));
     d[6+c]+=q*wt;pref[c]+=wt*col;
    }
    if(s[5]*ex<maxalpha){
     d[5]+=da*ex;
     float de=da*a;
     d[0]+=de*(s[2]*dx+s[3]*dy); d[1]+=de*(s[3]*dx+s[4]*dy);
     d[2]-=.5f*de*dx*dx;d[3]-=de*dx*dy;d[4]-=.5f*de*dy*dy;
    }
    trans[l]=T*(1-a);
   }
  }
 }
 #pragma omp parallel for num_threads(threads)
 for(int i=0;i<10*n;++i){float s=0;for(int t=0;t<threads;++t)s+=local[(size_t)t*n*10+i];gp[i]=s;}
}
extern "C" void raster_free(void*v){delete (Raster*)v;}
// Depth-aware compositing against an independently fitted opaque pavement.
// The metric camera depth of the ground limits actual ray occlusion; a per-pixel
// color behind all closer splats replaces the background only at observed texels.
extern "C" void raster_forward_surface(void* v,const float* p,const float* surface,const float* depth,float* out,float* trans,int threads){
 auto *r=(Raster*)v;int w=r->w,h=r->h;
 std::fill(out,out+3*w*h,0.f);std::fill(trans,trans+w*h,1.f);
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
 for(int t=0;t<(int)r->tiles.size();++t){
  for(auto &e:r->tiles[t]){
   const float*s=p+10*e.i;
   for(int y=e.y0;y<=e.y1;++y)for(int x=e.x0;x<=e.x1;++x){
    int k=y*w+x;float T=trans[k];if(T<1.e-4f||s[9]>=depth[k])continue;
    float ex=0,a=opacity(s,x-s[0],y-s[1],ex);if(a==0)continue;
    float wt=T*a;float*o=out+3*k;
    for(int c=0;c<3;++c)o[c]+=wt*s[6+c];trans[k]=T*(1-a);
   }
  }
  int tx=t%r->nx,ty=t/r->nx;
  for(int y=ty*r->tile;y<std::min(h,(ty+1)*r->tile);++y)
   for(int x=tx*r->tile;x<std::min(w,(tx+1)*r->tile);++x){
    int k=y*w+x;for(int c=0;c<3;++c)out[3*k+c]+=trans[k]*surface[3*k+c];
    if(std::isfinite(depth[k]))trans[k]=0;
   }
 }
}
