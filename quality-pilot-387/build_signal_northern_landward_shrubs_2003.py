"""Source-triangulated low hedge row with a physically supported raised
planting bed. The inferred bed is bounded to observed shrub root footprints
and adjacent observed grass; do not paint or alter the walkable deck/road.
Replace old inferred shrub set only in this trial after validating all roots."""
import bpy,numpy as np,json,math,sys,collections
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';G=np.load(R/'northern-lawn-landward-support-private.npz');F,N,base=G['F'],G['N'],G['base'];grass=G['points'][:,[0,2]];h=float(G['height']);T=json.loads((R/'northern-landward-shrub-tracks-private.json').read_text())['tracks'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();rng=np.random.default_rng(2003)
C=np.load(R/'northern-lawn-landward-calibration-private.npz')['C'];route=C[44:62][:,[0,2]];a=route[:-1];d=route[1:]-a
def distpath(p):
 t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-p,axis=1)))
def ground(p):
 x,z=p;loc=Vector((x,-z,h+1.0))
 for _ in range(35):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
  if not hit:break
  if o.type=='MESH' and 0<=i<len(o.data.polygons):
   j=o.data.polygons[i].material_index;m=o.data.materials[j] if j<len(o.data.materials)else None
   if m and n.z>.70:
    if abs(l.z-h)<.06 and ('grass' in m.name.lower() or 'turf' in m.name.lower()):return 'existing',float(l.z)
    if l.z<h-1.5 and ('lower stone and city land' in m.name or 'inferred local pale plaza backing' in m.name):return 'lower',float(l.z)
    if any(k in m.name.lower()for k in ('carriageway','promenade','paving')):return 'protected',float(l.z)
  loc=l+Vector((0,0,-.025))
 return 'missing',None
# Source footprint plus physical shrub tracks: small connected capsule from
# each observed grass edge to actual triangulated center. All lower ground
# retained; a solid planted terrace is inferred at adjacent turf height.
spacing=.16;tt=np.arange(-25,12,spacing);nn=np.arange(7,14.5,spacing);t,n=np.meshgrid(tt,nn,indexing='ij');XZ=base+t[...,None]*F+n[...,None]*N;fields=np.zeros(t.shape,bool);rootInfo=[]
for k,v in enumerate(T):
 p=np.array(v['point']);xz=p[[0,2]];nearest=grass[np.argmin(np.linalg.norm(grass-xz,axis=1))];r=float(np.clip(v['medianInradiusM']+.13,.65,.95));j=xz-nearest;u=np.clip(((XZ-nearest)*j).sum(-1)/max(np.dot(j,j),1e-9),0,1);dist=np.linalg.norm(XZ-nearest-u[...,None]*j,axis=-1);fields|=(dist<r);rootInfo.append((k,p,r,nearest))
lower={};existing=set()
for i,j in zip(*np.where(fields)):
 p=XZ[i,j]
 if distpath(p)<7:continue
 typ,z=ground(p)
 if typ=='lower':lower[int(i),int(j)]=z
 if typ=='existing':existing.add((int(i),int(j)))
def adj(k):return [(k[0]+i,k[1]+j)for i,j in ((1,0),(-1,0),(0,1),(0,-1))]
front=[k for k in lower if any(v in existing for v in adj(k))];sel=set(front);q=collections.deque(front)
while q:
 k=q.popleft()
 for z in adj(k):
  if z in lower and z not in sel:sel.add(z);q.append(z)
assert sel
# Verify ninety percent of footprint cells beneath each actual shrub are
# physically supported by the new bed or existing turf. No invented roots.
valid=[]
for k,p,r,near in rootInfo:
 xz=p[[0,2]];samp=[]
 for i in range(8):
  q=xz+np.array([math.cos(i*math.pi/4),math.sin(i*math.pi/4)])*r*.50
  idx=(int(np.clip(np.rint(((q-base)@F-tt[0])/spacing),0,len(tt)-1)),int(np.clip(np.rint(((q-base)@N-nn[0])/spacing),0,len(nn)-1)));samp.append(idx in sel or idx in existing)
 if sum(samp)>=7:valid.append((k,p,r,sum(samp)))
assert len(valid)>=5,len(valid)
V=[];faces=[];mi=[];lookup={}
def vert(p):
 k=tuple(np.round(p,5))
 if k not in lookup:lookup[k]=len(V);V.append(tuple(p))
 return lookup[k]
def pos(i,j,di,dj,z):
 p=XZ[i,j]+(di*F+dj*N)*spacing*.5;return np.array([p[0],-p[1],z])
def quad(p,m):faces.append(tuple(vert(v)for v in p));mi.append(m)
for i,j in sorted(sel):
 height=h+.009;P=[pos(i,j,-1,-1,height),pos(i,j,1,-1,height),pos(i,j,1,1,height),pos(i,j,-1,1,height)]
 if np.cross(P[1]-P[0],P[2]-P[0])[2]<0:P=P[::-1]
 quad(P,0)
 for neighbor,edge in [((i,j-1),((-1,-1),(1,-1))),((i+1,j),((1,-1),(1,1))),((i,j+1),((1,1),(-1,1))),((i-1,j),((-1,1),(-1,-1)))]:
  if neighbor in sel or neighbor in existing:continue
  a,b=edge;z=lower[i,j]+.015;quad([pos(i,j,*a,height),pos(i,j,*b,height),pos(i,j,*b,z),pos(i,j,*a,z)],1)
mesh=bpy.data.meshes.new('2003 physically supported inferred shrub planting bed');mesh.from_pydata(V,[],faces);mesh.update();o=bpy.data.objects.new('2003 source supported shrub planting bed',mesh);s.collection.objects.link(o)
soil=bpy.data.materials.new('2003 low dark planting soil');soil.use_nodes=True;bs=soil.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.045,.039,.022,1);bs.inputs['Roughness'].default_value=.88;mesh.materials.append(soil);mesh.materials.append(bpy.data.materials['1718 inferred warm-neutral bounded retaining support']);mesh.polygons.foreach_set('material_index',np.array(mi,np.int32))
# Real low rounded evergreen shrubs. Small folded surfaces with a compact
# interior foliage volume, not image billboards. Actual track fixes location.
leafmat=[]
for j,c in enumerate([(.018,.055,.009),(.027,.075,.012),(.039,.105,.018),(.025,.064,.010),(.047,.12,.020),(.016,.045,.008)]):
 m=bpy.data.materials.new(f'2003 dense hedge leaf pigment {j}');m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*c,1);bs.inputs['Roughness'].default_value=.68;leafmat.append(m)
coremat=leafmat[0];created=[]
for k,p,rad,nok in valid:
 x,y,z=p;cx,cy=float(x),float(-z);hh=float(np.clip(2*(y-h),.48,.84));rx=rad;ry=rad*.80;center=np.array([cx,cy,h+hh*.45]);verts=[];polys=[];mids=[]
 for q in range(10000):
  zz=rng.uniform(-1,1);phi=rng.uniform(0,2*np.pi);vv=np.array([math.sqrt(1-zz*zz)*math.cos(phi),math.sqrt(1-zz*zz)*math.sin(phi),zz]);rr=rng.uniform(.70,1.02);loc=center+rr*vv*np.array([rx,ry,hh*.58]);loc[2]=max(loc[2],h+.035)
  v1=np.cross(vv,[0,0,1]);v1/=max(np.linalg.norm(v1),1e-6);v2=np.cross(vv,v1);ang=rng.uniform(0,2*np.pi);u=v1*math.cos(ang)+v2*math.sin(ang);v=-v1*math.sin(ang)+v2*math.cos(ang);L=rng.uniform(.018,.038);W=rng.uniform(.009,.018);i=len(verts)
  verts.extend([loc-u*L,loc+v*W,loc+u*L,loc-v*W,loc+vv*.005]);polys.extend([(i,i+1,i+4),(i+1,i+2,i+4),(i+2,i+3,i+4),(i+3,i,i+4)]);mids.extend([int(rng.integers(0,6))]*4)
 m=bpy.data.meshes.new(f'2003 calibrated shrub {k:02d} folded leaves');m.from_pydata(verts,[],polys);m.update();ob=bpy.data.objects.new(f'2003 source-triangulated shrub {k:02d} leaves',m);s.collection.objects.link(ob)
 for mat in leafmat:m.materials.append(mat)
 m.polygons.foreach_set('material_index',np.array(mids,np.int32))
 # interior ellipsoidal leaf volume to avoid transparent holes
 bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,location=center);core=bpy.context.object;core.name=f'2003 source-triangulated shrub {k:02d} inner foliage';core.scale=(rx*.78,ry*.78,hh*.44);core.data.materials.append(coremat);created.append({'sourceTrack':k,'supportProbes':nok,'heightM':hh,'horizontalRadiusM':rad})
old=bpy.data.objects.get('1718 detailed source-fit six shrub crowns')
if old and len(created)>=6:old.hide_render=True
mode=sys.argv[-1];rep={'limits':'Distinct 3–4-view source center tracks; inferred low crowns and raised soil bed attached to observed lawn and exact lower terrain. At least 7 of 8 ground footprint probes per plant. No surveyed hidden terrace profile, no walkway/road changes. Old inferred row hidden only in trial.','sourceTracks':len(T),'physicalShrubs':len(created),'created':created,'bedAreaM2':len(sel)*spacing**2,'previousShrubRowHidden':bool(old and old.hide_render),'leavesPerShrub':10000}
(R/f'northern-landward-shrub-build-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-shrubs-2003-trial.blend'),compress=False)
