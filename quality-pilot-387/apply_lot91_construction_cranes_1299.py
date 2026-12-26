"""Visual-only two stationary crane masts and representative luffing lattice
booms on the actual Lot91 as-built candidate, based on matched dusk pivot
tracks and adjacent-day close source. NOT a functional crane design and no
claim exact boom geometry/current construction state. World-fixed mesh,
dusk/day/night coherent; source transient orientations approximate."""
import bpy,json,math,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';R=json.load(open(p/'lot91-boom-1298-public.json'));G=json.load(open(p/'profile-1231-public.json'));center=np.asarray(G['centerXZ']);top=G['estimatedCoreTopY'];objects=[]
def B(P):return (float(P[0]),float(-P[2]),float(P[1]))
def norm(a):return a/max(np.linalg.norm(a),1e-8)
def mat(name,c,rough=.5,met=.4):
 m=bpy.data.materials.new('1299 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=met;return m
steel=mat('muted weathered crane lattice',(.19,.19,.18),.57,.32);structure=mat('crane machinery visual blocks',(.16,.17,.16),.65,.25);cable=mat('dark thin wire',(.045,.047,.048),.6,.4)
# One combined mesh per crane/finish avoids thousands of scene objects.
def beams_mesh(name,beams,ma):
 V=[];F=[]
 for A,Bb,r in beams:
  A=np.asarray(A);Bb=np.asarray(Bb);q=Bb-A
  if np.linalg.norm(q)<.03:continue
  t=norm(q);ref=np.array([0.,1.,0.]) if abs(t[1])<.93 else np.array([1.,0.,0.]);u=norm(np.cross(t,ref));v=np.cross(t,u);j0=len(V);K=6
  for P in [A,Bb]:
   for j in range(K):V.append(B(P+r*(u*math.cos(j*2*math.pi/K)+v*math.sin(j*2*math.pi/K))))
  F.extend([[j0+k,j0+(k+1)%K,j0+K+(k+1)%K,j0+K+k] for k in range(K)])
 me=bpy.data.meshes.new('1299 '+name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('1299 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(ma);objects.append(o)
 return len(F)
def box(name,C,dx,dy,dz,ma):
 C=np.asarray(C);V=[B(C+np.array([sx*dx/2,sy*dy/2,sz*dz/2])) for sy in [-1,1] for sx,sz in [(-1,-1),(1,-1),(1,1),(-1,1)]];F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(ma);objects.append(o)
rep=[]
for i,row in enumerate(R['rows']):
 P=np.array(row['pivotWorldM']);T=np.array(row['representativeBoomTipWorldM']);assert row['mastSiteClearanceM']>0 and P[1]>top;bottom=max(165.,top-72);w=1.35;levels=np.linspace(bottom,P[1]-1.7,int(np.ceil((P[1]-bottom)/4.8))+1);beam=[];wire=[];corners=np.array([[-w,0,-w],[w,0,-w],[w,0,w],[-w,0,w]])
 rings=np.array([np.array([P[0],y,P[2]])+corners for y in levels])
 for j in range(len(rings)-1):
  a,b=rings[j],rings[j+1]
  for k in range(4):
   l=(k+1)%4;beam.extend([(a[k],b[k],.15),(a[k],a[l],.10),(a[k],b[l],.087),(a[l],b[k],.087)])
 for k in range(4):beam.append((rings[-1,k],rings[-1,(k+1)%4],.12))
 # Physical visual anchorage ties toward the fixed core; inferred positions
 # from actual exterior mast alignment rather than unsupported floating mast.
 for yy in [bottom+6,bottom+29,min(P[1]-24,top-7)]:
  delta=norm(np.r_[center[0]-P[0],0,center[1]-P[2]]);a=np.array([P[0],yy,P[2]]);b=a+delta*max(4.,np.linalg.norm(P[[0,2]]-center)-21.);beam.extend([(a,b,.22),(a+[0,4,0],b,.16)])
 # Luffing triangular open lattice, taper visibly toward the actual
 # source-inspired selected tip. Geometry is visualization only.
 axis=norm(T-P);side=norm(np.cross(axis,[0.,1.,0.]));up=norm(np.cross(side,axis));L=np.linalg.norm(T-P);ts=np.linspace(0,1,max(8,int(L/5))+1);jib=[]
 for t in ts:
  c=P+(T-P)*t;wide=1.55*(1-t)+.30*t;hh=1.6*(1-t)+.30*t;jib.append(np.array([c+side*wide,c-side*wide,c+up*hh]))
 for j in range(len(jib)-1):
  a,b=jib[j],jib[j+1]
  for k in range(3):
   l=(k+1)%3;beam.extend([(a[k],b[k],.11),(a[k],a[l],.08),(a[k],b[l],.065)])
 for k in range(3):beam.append((jib[-1][k],jib[-1][(k+1)%3],.07))
 # Representative apex frame and visible counterweight block. No exact loads,
 # rigging or structural calculations provided.
 A=P-axis*4.8+[0,13.5,0];beam.extend([(P+side*1.3,A,.19),(P-side*1.3,A,.19),(P-axis*5,A,.13)])
 wire.append((A,T,.045));wire.append((A,P+(T-P)*.55,.035));platform=P-axis*4.5-[0,1.1,0];box(f'crane {i} machinery silhouette',platform,5.,2.5,3.8,structure)
 tri=beams_mesh(f'crane {i} actual pivot modeled lattice',beam,steel);beams_mesh(f'crane {i} representative cables',wire,cable);rep.append({'pivot':row['pivot'],'sourceEarlyMedianErrorPx':row['sourceEarlyMedianErrorPx'],'siteClearanceM':row['mastSiteClearanceM'],'visualMastLowerY':bottom,'visualBoomLengthM':L,'latticeMeshFaces':tri,'limits':'Stationary mast pivot observed; representative luffing direction, lattice sizes and anchorage geometry inferred for appearance only.'})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);show=os.getenv('BUND_LOT91_CRANES','1')=='1' and os.getenv('BUND_LOT91_VISIBLE','1')=='1'
 for ob in objects:ob.hide_render=not show
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'lot91-cranes-1299-scene-public.json').write_text(json.dumps({'rows':rep,'objectCount':len(objects),'limits':'Source-supported visual construction context, two boom directions are representative early dusk captures, adjacent-day geometry style. Not an exact machinery reconstruction.'},indent=2));print('1299 visually modeled cranes',len(objects),flush=True)
