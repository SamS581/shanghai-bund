// CPU z-buffer of triangle surfaces, perspective-correct reciprocal depth.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void render_depth(const float* p,const uint32_t* f,int n,int w,int h,float* zbuf){
 for(int i=0;i<n;i++){
   const float *a=p+3*f[3*i],*b=p+3*f[3*i+1],*c=p+3*f[3*i+2];if(a[2]<=1||b[2]<=1||c[2]<=1)continue;
   float ax=a[0],ay=a[1],bx=b[0],by=b[1],cx=c[0],cy=c[1];
   float den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);if(std::abs(den)<1e-7f)continue;
   int loX=std::max(0,(int)std::floor(std::min({ax,bx,cx}))),hiX=std::min(w-1,(int)std::ceil(std::max({ax,bx,cx})));
   int loY=std::max(0,(int)std::floor(std::min({ay,by,cy}))),hiY=std::min(h-1,(int)std::ceil(std::max({ay,by,cy})));
   if(hiX<loX||hiY<loY)continue;
   for(int y=loY;y<=hiY;y++)for(int x=loX;x<=hiX;x++){
    float u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/den,v=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/den,t=1-u-v;
    if(u<-.0002f||v<-.0002f||t<-.0002f)continue;
    float z=1/(u/a[2]+v/b[2]+t/c[2]);int j=y*w+x;if(z<zbuf[j])zbuf[j]=z;
   }
 }
}
