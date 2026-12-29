"""Visual-only three public promenade shade structures and circular stone
seats. Training source triangulated central landmarks and rough roof extent;
decorative geometry approximates visible photos, no functional equipment."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';M=runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material'];tubes=M['tubes']
def build():
 Q=json.load(open(R/'original-corridor-next-canopy-fits-private.json'));stone=material('2004 next public shade seat pale gray stone',(.45,.44,.40),.78);dark=material('2004 next source shade dark metal',(.035,.035,.038),.33,.65);white=material('2004 next source shade pale fabric panels',(.64,.62,.56),.75);grey=material('2004 next source shade rectangular decorative housings',(.36,.38,.38),.68)
 s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[];z=np.array([0,0,1.]);frames=[];seat=[]
 for q in Q:
  a=np.asarray(q['base']);b=np.asarray(q['roof']);center=a.copy();hit,l,n,ix,obj,m=s.ray_cast(deps,Vector(a+[0,0,4]),Vector((0,0,-1)),distance=10);assert hit;g=float(l.z);g=min(g,a[2]-.5);center[2]=g;H=b[2]-g;assert 2.8<H<4.4, H
  rad=float(np.clip(np.median(q['rimRadiusM']),2.7,3.8));N=10;ang=2*np.pi*np.arange(N)/N;ring=np.c_[np.cos(ang),np.sin(ang),np.zeros(N)]
  # Circular masonry seat rings and tapered central stone plinth.
  def ringmesh(name,rings,mat):
   k=32;theta=2*np.pi*np.arange(k)/k;v=[];f=[]
   for rr,h in rings:v.extend((center+np.c_[rr*np.cos(theta),rr*np.sin(theta),np.full(k,h)]).tolist())
   for j in range(len(rings)-1):
    for i in range(k):f.append([j*k+i,j*k+(i+1)%k,(j+1)*k+(i+1)%k,(j+1)*k+i])
   f.extend([list(range(k-1,-1,-1)),list(range(k*(len(rings)-1),k*len(rings)))])
   o=mesh(name,v,f,mat)
   for p in o.data.polygons:p.use_smooth=len(p.vertices)==4
   return o
  ringmesh('2004 next source circular stone seating '+q['label'],[(1.32,.02),(1.36,.10),(1.36,.35),(1.32,.44),(.62,.44),(.45,.85),(.36,min(1.15,a[2]-g))],stone)
  # Black flared sculptural pole support and radial roof frame.
  frames.extend([(center+[0,0,.7],center+[0,0,H*.50],.145,.12),(center+[0,0,H*.50],center+[0,0,H*.78],.12,.08)])
  inner=b+ring*.67;outer=b+ring*rad;outer[:,2]-=.05
  crown=b+ring*(rad*.54);crown[:,2]+=.35
  for i in range(N):
   a0=center+[0,0,H*.45]+ring[i]*.12;mid=center+[0,0,H*.72]+ring[i]*(rad*.45);end=outer[i]
   frames.extend([(a0,mid,.045,.035),(mid,end,.035,.024),(outer[i],outer[(i+1)%N],.026,.026),(crown[i],outer[i],.022,.022),(crown[i],crown[(i+1)%N],.025,.025),(crown[i],b+[0,0,.15],.018,.018)])
  # Visible shallow off-white polygonal panels on roof ring, dark central
  # underside. Geometric appearance approximated, no equipment operation.
  v=np.r_[outer,crown,b[None,:]+[0,0,.12]];faces=[]
  for i in range(N):faces.append([i,(i+1)%N,N+(i+1)%N,N+i])
  mesh('2004 next source shade outer white ring '+q['label'],v,faces,white)
  mesh('2004 next source shade inner dark underside '+q['label'],v,[[N+i,N+(i+1)%N,2*N]for i in range(N)],dark)
  if q['label']=='shade2':
   # Observed large gray box above the ring is represented solely as a
   # nonfunctional decorative silhouette, with no engineering details.
   C=b+[0,0,.62];vs=[C+np.array([x*.83,y*.39,k*.45]) for k in (-1,1) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
   mesh('2004 next source shade decorative roof silhouette',vs,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],grey)
  records.append(dict(name=q['label'],groundObject=obj.name,roofRadiusM=rad,roofHeightM=H,axisMismatchM=q['axisMismatchM'],baseViews=len(q['baseErrorsPx']),roofViews=len(q['roofErrorsPx'])))
 tubes('2004 next shade modeled radial support frames',frames,dark,12);bpy.context.view_layer.update();return dict(canopies=records,limits='Source-supported visible landmarks, approximate physical roofs and seating; decorative visual-only structures.')
