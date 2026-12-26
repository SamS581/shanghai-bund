"""Standalone physical Gaodeng envelope and source-informed facade relief.
All authored material/geometry; no copied source pixels. Source-projection candidate.
"""
from pathlib import Path
import json,numpy as np
O=Path(__file__).resolve().parent;J=O.parent
D=json.load(open(O/'gaodeng-envelope-public.json'));p=np.array(D['candidateFootprintXZ']);base=D['baseYInferred'];top=D['buildingEaveTopYLocal']
V=[];F=[];M=[];UV=[];material=[
{'name':'Gaodeng muted reddish-brown masonry, estimated physical','rgb':[.30,.24,.205],'roughness':.78},
{'name':'Gaodeng lighter horizontal masonry bands estimated','rgb':[.40,.34,.30],'roughness':.81},
{'name':'Gaodeng dark window glazing estimated','rgb':[.13,.14,.146],'roughness':.38},
{'name':'Gaodeng dark window frame recess estimated','rgb':[.09,.075,.064],'roughness':.67},
{'name':'Gaodeng shaded roof flat concrete estimated','rgb':[.185,.168,.146],'roughness':.89}
]
def point(q,y):return np.array([q[0],y,q[1]])
def tri(a,b,c,m,uv=None):
 a,b,c=map(np.asarray,[a,b,c])
 if np.linalg.norm(np.cross(b-a,c-a))<1e-8:return
 i=len(V);V.extend([a.tolist(),b.tolist(),c.tolist()]);F.append([i,i+1,i+2]);M.append(m);UV.append(uv or [[0,0],[1,0],[1,1]])
def quad(a,b,c,d,m):
 tri(a,b,c,m,[[0,0],[1,0],[1,1]]);tri(a,c,d,m,[[0,0],[1,1],[0,1]])
# Ensure CCW in XZ; positive area means physical wall outward n=[dz,-dx].
if np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))<0:p=p[::-1]
center=p.mean(0)
def ringpoly(poly,y0,y1,m):
 for j,a in enumerate(poly):
  b=poly[(j+1)%len(poly)];quad(point(a,y0),point(a,y1),point(b,y1),point(b,y0),m)
# Vertical walls, floor and roof (polygon is convex in mapped 6 nodes).
ringpoly(p,base,top-0.32,0)
for j in range(1,len(p)-1):tri(point(p[0],top-.32),point(p[j+1],top-.32),point(p[j],top-.32),4)
# Actual visible overhanging pale eave; small estimated offset outward. Outer map roof trace was fitted to photographic eave, therefore use exact p.
# inset body 0.10m is visually negligible. Upper trim physical only.
ringpoly(p,top-.32,top,1)
for j in range(1,len(p)-1):tri(point(p[0],top),point(p[j+1],top),point(p[j],top),4)
# Thin individual vertical bay strips and horizontal floors inferred from observed repeated windows and 16 mapped levels.
# All faces physically drawn; no photo texture here. Lower hidden row rhythm is approximate, not verified.
nlev=16;step=(top-base-1.0)/nlev
for j,a in enumerate(p):
 b=p[(j+1)%len(p)];d=b-a;L=np.linalg.norm(d);d=d/L;n=np.array([d[1],-d[0]])
 if np.dot(n,(a+b)/2-center)<0:n=-n
 def R(s,t,y):return point(a+d*s+n*t,y)
 def rect(s0,s1,y0,y1,off,m):quad(R(s0,off,y0),R(s0,off,y1),R(s1,off,y1),R(s1,off,y0),m)
 # based on visible body window rhythm ~2.7m and tall crown row, including shorter chamfer segments.
 bays=max(1,round(L/2.8));bw=L/bays
 for k in range(nlev):
  y0=base+k*step+.65;y1=y0+step
  if k==nlev-1:
   win0=y0+.17;win1=top-.85
  else:
   win0=y0+.42;win1=y0+step*.71
  # glazing panes and dark frame border sit on solid backing; external surface protrusion intentionally small.
  for m in range(bays):
   s=m*bw;lo=s+bw*.18;hi=s+bw*.82
   if hi-lo<.32:continue
   rect(lo-.05,hi+.05,win0-.06,win1+.06,.017,3)
   rect(lo,hi,win0,win1,.023,2)
   # narrow warm mullions visible on upper levels, approximate regular divisions.
   mid=(lo+hi)/2;rect(mid-.025,mid+.025,win0,win1,.030,1)
  rect(.02,L-.02,y1-.30,y1-.15,.055,1)
 # raised stone roof fascia
 rect(0,L,top-.72,top-.30,.075,1)
 vv=np.array([a,b]); 
vv=np.array(V,np.float32);ff=np.array(F,np.int32);mm=np.array(M,np.int16);uu=np.array(UV,np.float32)
areas=np.linalg.norm(np.cross(vv[ff[:,1]]-vv[ff[:,0]],vv[ff[:,2]]-vv[ff[:,0]]),axis=1)/2
assert np.all(areas>1e-8)
np.savez_compressed(O/'gaodeng-physical-envelope-v1-private.npz',V=vv,F=ff,M=mm,UV=uu)
rep={'name':'Gaodeng Financial Building source-aligned physical envelope, not Waldorf','format':'V local XYZ; Blender X,-Z,Y; triangle F, per-face M, UV tri corners','triangleCount':len(ff),'materials':material,'baseYInferred':base,'eaveTopYFit':top,'footprintXZ':p.tolist(),'sourceAlignment':D['selection'],'limits':'Approximate same-scale physical façade rhythm, 16 mapped levels. Actual source shows dark warm brown stone facade with vertically banded top floor and regular lower glazed rows; exact windows/materials inferred. Mapped footprint preserved with camera-plane lateral alignment; source visible roof eave, not survey-certified base or absolute height. No raw photo texture asset. Prefer source-correlated texture on this coherent newly identified physical envelope after validating occlusion.'}
(O/'gaodeng-physical-envelope-v1-public.json').write_text(json.dumps(rep,indent=2));print(len(ff))
