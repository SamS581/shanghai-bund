// 1107 calibrated multi-camera CPU rasterizer: per-view fx,fy,cx,cy,width,height.
// Exported geometry only; exact perspective depth and object ID.
// Source camera coordinate +z forward. Perspective-correct depth and ID.
// Triangles crossing the near plane are clipped; no backface culling.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
using V=std::array<float,3>;
struct T{V a,b,c;int32_t id;};
static float edge(float ax,float ay,float bx,float by,float x,float y){return (x-ax)*(by-ay)-(y-ay)*(bx-ax);}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream f(argv[1],std::ios::binary);int32_t nt,nv;
 f.read((char*)&nt,4);f.read((char*)&nv,4);
 std::vector<T> t(nt);for(auto &a:t){f.read((char*)&a.a,12);f.read((char*)&a.b,12);f.read((char*)&a.c,12);f.read((char*)&a.id,4);}
 std::ofstream o(argv[2],std::ios::binary);
 for(int k=0;k<nv;k++){
  V C;std::array<V,3> R;int32_t w,h;float fx,fy,cx,cy;f.read((char*)&C,12);f.read((char*)&R,36);f.read((char*)&w,4);f.read((char*)&h,4);f.read((char*)&fx,4);f.read((char*)&fy,4);f.read((char*)&cx,4);f.read((char*)&cy,4);
  auto cam=[&](V X){V y{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)y[i]+=(X[j]-C[j])*R[i][j];return y;};
  std::vector<float> z(w*h,1e20);std::vector<int32_t> id(w*h,-1);
  for(auto a:t){
   std::vector<V> q={cam(a.a),cam(a.b),cam(a.c)},p;const float near=2.0;
   for(int j=0;j<3;j++){V v=q[j],u=q[(j+1)%3];bool x=v[2]>=near,y=u[2]>=near;
    if(x)p.push_back(v);if(x!=y){float s=(near-v[2])/(u[2]-v[2]);V m;for(int l=0;l<3;l++)m[l]=v[l]+s*(u[l]-v[l]);m[2]=near;p.push_back(m);}}
   if(p.size()<3)continue;
   for(size_t j=1;j+1<p.size();j++){
    V u=p[0],v=p[j],r=p[j+1];float ux=u[0]*fx/u[2]+cx,uy=u[1]*fy/u[2]+cy;
    float vx=v[0]*fx/v[2]+cx,vy=v[1]*fy/v[2]+cy,rx=r[0]*fx/r[2]+cx,ry=r[1]*fy/r[2]+cy;
    int xmin=std::max(0,(int)std::floor(std::min({ux,vx,rx}))),xmax=std::min(w-1,(int)std::ceil(std::max({ux,vx,rx})));
    int ymin=std::max(0,(int)std::floor(std::min({uy,vy,ry}))),ymax=std::min(h-1,(int)std::ceil(std::max({uy,vy,ry})));
    float area=edge(ux,uy,vx,vy,rx,ry);if(std::abs(area)<1e-6||xmin>xmax||ymin>ymax)continue;
    for(int y=ymin;y<=ymax;y++)for(int x=xmin;x<=xmax;x++){
     float a0=edge(vx,vy,rx,ry,x+.5,y+.5)/area,a1=edge(rx,ry,ux,uy,x+.5,y+.5)/area,a2=1-a0-a1;
     if(a0<-1e-5||a1<-1e-5||a2<-1e-5)continue;
     float d=1/(a0/u[2]+a1/v[2]+a2/r[2]);int i=y*w+x;if(d<z[i]){z[i]=d;id[i]=a.id;}
    }
   }
  }
  o.write((char*)id.data(),4*id.size());o.write((char*)z.data(),4*z.size());std::cerr<<"view "<<k<<" done\n";
 }
}
