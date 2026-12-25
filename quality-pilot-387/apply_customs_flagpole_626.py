"""Restore the measured full-height Customs flagpole to the retained crown.
Two-sided eleven-camera fit fixes height and axis. Cloth size/wind phase
inferred from source silhouette; red national flag is generated physical
mesh/textural design, not claimed captured time-varying cloth."""
import bpy,bmesh,numpy as np,math,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'customs-south-clock-592/flagpole-fit-625-private.json'));cx,cz=r['axisXZ'];lo=r['baseY'];hi=r['topY']
# Remove existing truncated pole geometry, preserving crown at measured base.
removed=[]
for part in [3,17,20]:
 o=bpy.data.objects.get(f'landmark 178407318 part {part}')
 if not o:continue
 M=o.matrix_world;bm=bmesh.new();bm.from_mesh(o.data);bad=[]
 for f in bm.faces:
  V=np.array([M@v.co for v in f.verts]);c=V.mean(0)
  if V[:,2].max()>lo+.12 and V[:,2].min()>lo-.55 and np.linalg.norm(c[:2]-np.array([cx,-cz]))<1.5:bad.append(f)
 bmesh.ops.delete(bm,geom=bad,context='FACES');bm.to_mesh(o.data);bm.free();o.data.update();removed.append({'part':part,'removedFaces':len(bad)})
def mat(name,col,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;return m
steel=mat('626 measured flagpole dark metal',(.16,.155,.145),.52);red=mat('626 red flag cloth',(.53,.015,.020),.83);gold=mat('626 flag gold stars',(.85,.56,.025),.78)
# Tapered slender solid pole, lower support socket and small finial.
V=[];F=[];K=20;profile=[(lo-.08,.11),(lo+.25,.095),(hi-.08,.037),(hi,.001)]
for y,rad in profile:
 for i in range(K):
  t=2*math.pi*i/K;V.append((cx+rad*math.cos(t),-cz-rad*math.sin(t),y))
for j in range(len(profile)-1):
 for i in range(K):
  k=(i+1)%K;F.append((j*K+i,(j+1)*K+i,(j+1)*K+k,j*K+k))
def object_mesh(name,V,F,material):
 me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('landmark 178407318 part 626 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(material);o.pass_index=6001;return o
o=object_mesh('measured full height flagpole',V,F,steel)
for f in o.data.polygons:f.use_smooth=True
# Cloth seen in actual northern views hangs to west/away from river.
# Source silhouette suggests ~2.1m long and 1.35m high.
length=2.10;height=1.40;angle=math.radians(172);D=np.array([math.cos(angle),0,math.sin(angle)]);N=np.array([-D[2],0,D[0]])
def cloth(u,v,off=0.):
 P=np.array([cx,hi-.12,cz])+D*(length*u)+[0,-height*v,0]+N*((.15*math.sin(u*math.pi*3.1-v*1.2)+.08*math.sin(u*7+v*3))*u+off)
 P[1]-=.13*u*u+.055*u*math.sin(v*math.pi)
 return (float(P[0]),float(-P[2]),float(P[1]))
V=[cloth(i/32,j/18) for j in range(19) for i in range(33)];F=[]
for j in range(18):
 for i in range(32):
  a=j*33+i;F.append((a,a+1,a+34,a+33))
o=object_mesh('modeled waving red flag',V,F,red)
for f in o.data.polygons:f.use_smooth=True
# Gold stars conform to cloth surface on both sides, no billboard.
stars=[(.16,.245,.105),(.32,.105,.035),(.38,.224,.035),(.36,.36,.035),(.28,.44,.035)]
for k,(u,v,rad) in enumerate(stars):
 for side in (-1,1):
  verts=[cloth(u,v,side*.004)]
  for i in range(10):
   ang=-math.pi/2+i*math.pi/5;rr=rad*(1 if i%2==0 else .382);verts.append(cloth(u+rr*math.cos(ang)*height/length,v+rr*math.sin(ang),side*.004))
  object_mesh(f'gold cloth star {k} {side}',verts,[(0,1+i,1+(i+1)%10) for i in range(10)],gold)
rep={'axisXZ':r['axisXZ'],'actualFitLengthM':hi-lo,'baseY':lo,'topY':hi,'medianLeaveOneCameraOutPx':r['medianLeaveOneCameraOutPx'],'removed':removed,'clothSizeEstimateM':[length,height],'limits':'Pole measured from actual camera rays; cloth geometry is historic site appearance modeled at a fixed wind phase.'};(p/'customs-tower-native-614/flagpole-scene-report-626-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-629-customs-measured-refined-candidate.blend'))
