"""Source-supported southern ornamental tree analogue, replacing only
the two mechanically repeated generic rows in the lower plaza range.
15 crown centers are based on independent stereo support. Actual branch
geometry and root positions remain inferred, not botanical scans."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';r=json.load(open(d/'ornamental-centers-879-public.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
rng=np.random.default_rng(880);V=[];F=[];MI=[];old=[]
for o in bpy.data.objects:
 if o.name.startswith('roadside botanical tree') and 155<=-o.location.y<=283:
  old.append(o.name);o.hide_render=True
assert len(old)>=15
def material(name,col,rough):
 m=bpy.data.materials.new('880 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough
 return m
mats=[material('weathered autumn bark',(.063,.045,.030),.9)]
for i,c in enumerate([(.12,.081,.030),(.17,.105,.040),(.105,.089,.044),(.22,.14,.046),(.075,.065,.033),(.12,.125,.045)]):
 mats.append(material('late autumn leaf '+str(i),c,.78))
def cyl(A,B,r0,r1,n=7):
 A=np.asarray(A);B=np.asarray(B);u=B-A;L=np.linalg.norm(u)
 if L<.01:return
 u/=L;a=np.cross(u,[0,0,1] if abs(u[2])<.95 else [1,0,0]);a/=np.linalg.norm(a);b=np.cross(u,a);k=len(V)
 for P,rr in [(A,r0),(B,r1)]:
  for t in np.linspace(0,2*np.pi,n,endpoint=False):V.append(P+rr*(np.cos(t)*a+np.sin(t)*b))
 for j in range(n):F.append((k+j,k+(j+1)%n,k+(j+1)%n+n,k+j+n));MI.append(0)
def leaf(C,length,width):
 N=rng.normal(size=3);N/=np.linalg.norm(N);u=rng.normal(size=3);u-=N*np.dot(N,u);u/=np.linalg.norm(u);v=np.cross(N,u);k=len(V)
 V.extend([C-u*length*.5,C-u*length*.11-v*width*.5,C+u*length*.5,C-u*length*.11+v*width*.5,C+N*.013])
 F.extend([(k,k+1,k+4),(k+1,k+2,k+4),(k+2,k+3,k+4),(k+3,k,k+4)]);MI.extend([int(rng.integers(1,7))]*4)
counts=[];margins=[]
for q in r['rows']:
 x,z=q['centerXZ'];h=q['modeledHeightM'];rad=q['modeledCrownRadiusM'];base=np.array([x,-z,q['groundEstimateY']]);m=float(np.interp(z,E[:,0],E[:,1])+np.interp(z,E[:,0],E[:,2])-x-rad);assert m>2.;margins.append(m)
 # Multiple spreading low stems and sparse horizontally layered branch
 # crowns: source silhouettes show a distinct open autumn branch network.
 root=base+np.array([0,0,h*.28]);trunkR=.115+rng.uniform(-.025,.035);cyl(base,root,trunkR,trunkR*.75,10)
 for j in range(int(rng.integers(5,8))):
  ang=j*2.39996+rng.uniform(-.35,.35);u=np.array([math.cos(ang),math.sin(ang),0]);A=root+np.array([0,0,rng.uniform(-.12,.16)]);B=base+u*rad*rng.uniform(.29,.46)+[0,0,h*rng.uniform(.48,.64)];C=base+u*rad*rng.uniform(.63,.84)+[0,0,h*rng.uniform(.72,.84)]
  cyl(A,B,trunkR*.59,trunkR*.31,8);cyl(B,C,trunkR*.31,trunkR*.13,7)
  for k in range(5):
   a=ang+rng.uniform(-1.35,1.35);d0=np.array([math.cos(a),math.sin(a),0]);D=B+(C-B)*rng.uniform(.25,.99);end=base+d0*rad*rng.uniform(.70,.99)+[0,0,h*rng.uniform(.77,.98)];cyl(D,end,trunkR*.19,.009,6)
   for l in range(4):
    P=D+(end-D)*rng.uniform(.35,.95);aa=a+rng.uniform(-1.4,1.4);Q=P+np.array([math.cos(aa)*rad*.18,math.sin(aa)*rad*.18,h*rng.uniform(.025,.085)]);cyl(P,Q,.009,.003,5)
    for _ in range(int(rng.integers(9,21))):
     L=P+(Q-P)*rng.random()+rng.normal(0,.12,3);rxy=np.linalg.norm(L[:2]-base[:2])
     if rxy>rad*1.05 or L[2]>base[2]+h+.12:continue
     leng=rng.uniform(.060,.125);leaf(L,leng,leng*rng.uniform(.45,.80))
 counts.append(len(F))
me=bpy.data.meshes.new('880 southern autumn ornamental crown branches');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('880 source-supported small ornamental trees',me);bpy.context.collection.objects.link(o)
for ma in mats:me.materials.append(ma)
for f,mi in zip(me.polygons,MI):f.material_index=mi;f.use_smooth=mi==0
rep={'previousGenericTreeInstancesHidden':len(old),'oldNames':old,'sourceSupportedOrnamentalTrees':len(r['rows']),'physicalTrianglesOrQuads':len(F),'leafTriangles':sum(x>0 for x in MI),'minimumPredictedWalkClearanceM':min(margins),'limits':'Actual foliage voxel positions and independently supported crown envelopes guide sparse modeled trees. Exact stems/roots/species/material and true unobserved crowns estimated. Generic mechanical row hidden only in candidate; no change to measured leaf-cluster objects or prior elsewhere. Independent validation required.'}
(d/'scene-880-public.json').write_text(json.dumps(rep,indent=2));print('880',rep,flush=True)
