#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#include <limits>
struct V{float x,y,z;};
static double edge(double ax,double ay,double bx,double by,double x,double y){return (x-ax)*(by-ay)-(y-ay)*(bx-ax);}
int main(int n,char**arg){
 if(n<3)return 2;constexpr int W=1800,H=1200;constexpr double F=1200.;
 std::ifstream in(arg[1],std::ios::binary);if(!in)return 3;
 std::vector<float> out(W*H,std::numeric_limits<float>::infinity());V v[3];long long count=0;
 while(in.read((char*)v,sizeof(v))){
   double x[3],y[3],z[3];for(int j=0;j<3;j++){z[j]=v[j].z;x[j]=W/2.+F*v[j].x/z[j];y[j]=H/2.-F*v[j].y/z[j];}
   if(std::min({z[0],z[1],z[2]})<=0)continue;
   double a=edge(x[1],y[1],x[2],y[2],x[0],y[0]);if(std::abs(a)<1e-8)continue;
   int lx=std::max(0,(int)std::floor(std::min({x[0],x[1],x[2]}))),hx=std::min(W-1,(int)std::ceil(std::max({x[0],x[1],x[2]})));
   int ly=std::max(0,(int)std::floor(std::min({y[0],y[1],y[2]}))),hy=std::min(H-1,(int)std::ceil(std::max({y[0],y[1],y[2]})));
   if(lx>hx||ly>hy)continue;
   for(int py=ly;py<=hy;py++)for(int px=lx;px<=hx;px++){
     double b0=edge(x[1],y[1],x[2],y[2],px+.5,py+.5)/a;
     double b1=edge(x[2],y[2],x[0],y[0],px+.5,py+.5)/a;
     double b2=1-b0-b1;if(std::min({b0,b1,b2})<-1e-8)continue;
     double d=1./(b0/z[0]+b1/z[1]+b2/z[2]);auto& val=out[py*W+px];if(d<val)val=d;
   }count++;
 }
 std::ofstream fo(arg[2],std::ios::binary);fo.write((char*)out.data(),out.size()*sizeof(float));long long hits=0;for(auto z:out)hits+=std::isfinite(z);std::cout<<"triangles "<<count<<" pixels "<<hits<<"\n";
}
