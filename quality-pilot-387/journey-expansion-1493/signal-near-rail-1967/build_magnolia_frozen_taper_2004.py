"""Optional source-qualified named Magnolia upper taper. One native mesh
replacement in memory; all prior material datablocks/three UV layers, base
footprint, roof z, depth coordinate, center and other objects unchanged.
Existing atlas UV interpolation follows each original physical facade.
No new texture, light, object, or saved scene."""
import bpy,json,numpy as np,hashlib,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd()
def build():
 f=P/'magnolia-frozen-taper-candidate-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='d4551627fe1dcfde9e06b5e8f8846ba9c1bb9c38171c1aff931c1f987596da82';D=json.load(f.open());assert json.load((P/'magnolia-frozen-taper-held-validation-private.json').open())['passed'];E=json.load((P/'magnolia-native-exact-mesh-material-private.json').open());o=bpy.data.objects[E['name']];old=o.data;V=np.asarray(E['vertices']);live=np.array([list(o.matrix_world@v.co)for v in old.vertices]);assert np.max(abs(live-V))<.0001 and len(old.polygons)==len(E['faces'])==13
 center=np.array(D['centerXY']);u=np.asarray(D['sourceWidthAxis']);depth=np.asarray(D['unchangedDepthAxis']);prof=np.array(D['profile']);z0,z1=prof[0,0],prof[-1,0];verts=[];faces=[];mats=[];smooth=[];uvrows=[];original_uv=[a.name for a in old.uv_layers];origin_matrix=o.matrix_world.copy();inv=origin_matrix.inverted();maximum_depth_delta=0.;base_exact=0.;maxroof=0.
 def move(point,z,scale):
  nonlocal maximum_depth_delta
  q=np.r_[point[:2]+(scale-1)*((point[:2]-center)@u)*u,z];maximum_depth_delta=max(maximum_depth_delta,abs((q[:2]-point[:2])@depth));return q
 def add(q,mi,uv,sm):
  i=len(verts);verts.extend([list(inv@Vector(p))for p in q]);faces.append(list(range(i,i+len(q))));mats.append(mi);uvrows.append(uv);smooth.append(sm)
 for rec in E['faces']:
  k=rec['index'];f0=old.polygons[k];pts=V[rec['vertices']];assert f0.material_index==rec['material'];assert all(np.max(abs(np.array([list(old.uv_layers[name].data[i].uv)for i in f0.loop_indices])-np.array(rec['uv'][name])))<.0001 for name in original_uv)
  if len(pts)==4:
   assert np.allclose(pts[:2,2],z0) and np.allclose(pts[2:,2],z1) and np.allclose(pts[0,:2],pts[3,:2]) and np.allclose(pts[1,:2],pts[2,:2]);
   for (za,sa),(zb,sb) in zip(prof,prof[1:]):
    q=np.array([move(pts[0],za,sa),move(pts[1],za,sa),move(pts[1],zb,sb),move(pts[0],zb,sb)]);ta=(za-z0)/(z1-z0);tb=(zb-z0)/(z1-z0);uv={}
    for n in original_uv:
     a=np.asarray(rec['uv'][n]);uv[n]=[(a[0]*(1-ta)+a[3]*ta).tolist(),(a[1]*(1-ta)+a[2]*ta).tolist(),(a[1]*(1-tb)+a[2]*tb).tolist(),(a[0]*(1-tb)+a[3]*tb).tolist()]
    if za==z0:base_exact=max(base_exact,float(np.max(abs(q[:2]-pts[:2]))))
    add(q,rec['material'],uv,f0.use_smooth)
  else:
   assert len(pts)==12 and np.allclose(pts[:,2],z1);q=np.array([move(p,z1,prof[-1,1])for p in pts]);maxroof=max(maxroof,float(np.max(abs(q[:,2]-pts[:,2]))));add(q,rec['material'],rec['uv'],f0.use_smooth)
 assert base_exact==0 and maxroof==0 and maximum_depth_delta<1e-9
 m=bpy.data.meshes.new('CP1355 source-qualified upper taper temporary');m.from_pydata(verts,[],faces);m.update();assert not m.validate(verbose=False);forbidden=set()
 for mat in old.materials:m.materials.append(mat)
 for p,mi,sm in zip(m.polygons,mats,smooth):p.material_index=mi;p.use_smooth=sm
 for name in original_uv:
  uv=m.uv_layers.new(name=name)
  for p,row in zip(m.polygons,uvrows):
   for i,x in zip(p.loop_indices,row[name]):uv.data[i].uv=x
 m.uv_layers.active_index=old.uv_layers.active_index
 for a,b in zip(m.uv_layers,old.uv_layers):a.active_render=b.active_render
 # Exact world vertex-coordinate connectivity, since native face vertices are duplicated for UV seams.
 W=np.array([list(origin_matrix@v.co)for v in m.vertices]);counts=collections.Counter()
 for p in m.polygons:
  seq=[tuple(np.round(W[i],5))for i in p.vertices]
  for a,b in zip(seq,seq[1:]+seq[:1]):counts[tuple(sorted((a,b)))]+=1
 open_edges=[e for e,n in counts.items()if n==1];assert len(open_edges)==12 and all(abs(a[2]-z0)<.0001 and abs(b[2]-z0)<.0001 for a,b in open_edges);assert max(counts.values())==2
 assert all(m.materials[i]==old.materials[i]for i in range(len(old.materials)))
 o.data=m;bpy.context.view_layer.update();assert np.allclose(np.array(o.matrix_world),np.array(origin_matrix));print('Magnolia taper exact base/roof/depth',base_exact,maxroof,maximum_depth_delta,'faces',len(m.polygons),'seam incidence',collections.Counter(counts.values()),flush=True)
 return dict(object=o.name,oldVertices=len(old.vertices),newVertices=len(m.vertices),oldFaces=len(old.polygons),newFaces=len(m.polygons),baseDeltaM=base_exact,roofElevationDeltaM=maxroof,depthDeltaM=maximum_depth_delta,openBottomEdges=len(open_edges),sharedEdgeCount=sum(n==2 for n in counts.values()),sameMaterialDatablocks=True,uvLayers=original_uv,geometryChangedOnlyObject=True,lightsChanged=False,sourceQualified=True,limits='Single horizontal-axis taper of existing native tower; existing camera-source face atlas UVs carried by interpolated original coordinates. Unobserved sides inferred, no exact survey. Actual appearance/occlusion validation required.')
