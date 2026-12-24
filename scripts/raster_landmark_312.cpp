#include <algorithm>
#include <cmath>
#include <cstdint>
// Offline diagnostic: perspective-correct color and depth per triangle.
extern "C" void render_color(const float* p,const float* rgb,const uint32_t* f,int n,int w,int h,float* zbuf,float* out){
 for(int i=0;i<n;i++){
  unsigned ia=f[3*i],ib=f[3*i+1],ic=f[3*i+2];auto a=p+3*ia;auto b=p+3*ib;auto c=p+3*ic;if(a[2]<=1||b[2]<=1||c[2]<=1)continue;
  float den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(std::abs(den)<1e-9f)continue;
  int lx=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),hx=std::min(w-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
  int ly=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),hy=std::min(h-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
  for(int y=ly;y<=hy;y++)for(int x=lx;x<=hx;x++){
   float u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den,v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den,t=1-u-v;
   if(u<-.0001f||v<-.0001f||t<-.0001f)continue;
   float z=1/(u/a[2]+v/b[2]+t/c[2]);int j=y*w+x;if(z>=zbuf[j])continue;
   zbuf[j]=z;for(int k=0;k<3;k++)out[3*j+k]=z*(u*rgb[3*ia+k]/a[2]+v*rgb[3*ib+k]/b[2]+t*rgb[3*ic+k]/c[2]);
  }
 }
}
