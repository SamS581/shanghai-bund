"""Actual source-constrained long recessed stair cavity, separate from CP847 short
outer stair. Exact triangle clipping preserves all unchanged source geometry,
material IDs and per-corner UVs; terrain clipped ONLY inside fitted cavity
and only for known generic grade surfaces intruding above constructed floor."""
import bpy,numpy as np,json,time,math,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-recessed-stair-candidate-1739';O=J/'signal-recessed-stair-render-1742';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;fit=json.load(open(A/'stair-fit-public.json'));agg=json.load(open(A/'stair-mesh-public.json'));D=np.load(A/'recessed-stair-physical-candidate.npz')
origin=np.array(fit['originXZ']);axis=np.array(fit['axisSouthXZ']);cross=np.array(fit['axisRiverXZ']);s0,s4,t0,t1=fit['boundsVisualCandidate'];q=fit['q'];s1,s2,s3=q[2],q[4],q[6];Y0=agg['gradeJoin']['existingTopY'];Y1=q[3];Y3=q[7]
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(s0,t0,y):x,z=origin+s0*axis+t0*cross;return np.array([x,y,z])
def worldcoords(obj):
 v=np.empty(len(obj.data.vertices)*3,np.float32);obj.data.vertices.foreach_get('co',v);v=v.reshape(-1,3)
 T=np.asarray(obj.matrix_world,float);vw=v@T[:3,:3].T+T[:3,3];return v.astype(float),vw[:,[0,2,1]]*[1,1,-1]
def area(tr):return np.linalg.norm(np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]),axis=1)*.5
def split(poly,values,inside):
 if not len(poly):return []
 out=[];pr=poly[-1];a=float(pr@values);pin=a<=1e-10 if inside else a>=-1e-10
 for cur in poly:
  b=float(cur@values);cin=b<=1e-10 if inside else b>=-1e-10
  if cin!=pin:
   if abs(a-b)>1e-15:out.append(pr+(cur-pr)*(a/(a-b)))
  if cin:out.append(cur)
  pr,a,pin=cur,b,cin
 return out
def triangles(poly):return [np.array([poly[0],poly[i],poly[i+1]])for i in range(1,len(poly)-1)]if len(poly)>=3 else []
def minus(poly,plane_values):
 # disjoint exterior partition, exact barycentric coordinates.
 rem=poly;out=[]
 for v in plane_values:
  ext=split(rem,v,False);rem=split(rem,v,True);out.extend(triangles(ext))
  if not rem:break
 return out,triangles(rem)
def current_triangles(obj):
 o=obj.data;o.calc_loop_triangles();V,Vw=worldcoords(obj)
 F=np.array([p.vertices[:]for p in o.loop_triangles]);L=np.array([p.loops[:]for p in o.loop_triangles])
 mat=np.array([o.polygons[p.polygon_index].material_index for p in o.loop_triangles]);sm=np.array([o.polygons[p.polygon_index].use_smooth for p in o.loop_triangles])
 return V,Vw,F,L,mat,sm
def rebuild(obj,src,bary,material,origin_export=None):
 old=obj.data;V,Vw,F,L,mat,sm=current_triangles(obj)
 if origin_export is not None:
  assert np.array_equal(F,origin_export['F']) and np.max(np.abs(Vw-origin_export['V']))<1e-5
 assert np.max(np.abs(bary.sum(2)-1))<1e-8 and np.min(bary)>-1e-7
 assert np.array_equal(material,mat[src])
 # Preserve original exact vertices, weld NEW edge vertices only within rounded 1e-6m.
 coords=np.einsum('fij,fjk->fik',bary,V[F[src]]);newV=V.tolist();newF=[];index={}
 for k,t in enumerate(coords):
  inds=[]
  for j,pt in enumerate(t):
   b=bary[k,j];n=int(np.argmax(b))
   if b[n]>1-1e-8:
    inds.append(int(F[src[k],n]));continue
   key=tuple(np.round(pt,6));ix=index.get(key)
   if ix is None:ix=len(newV);index[key]=ix;newV.append(pt.tolist())
   inds.append(ix)
  newF.append(inds)
 new=bpy.data.meshes.new(obj.name+' 1742 exact cut');new.from_pydata(newV,[],newF);new.update()
 assert len(new.polygons)==len(src)
 for m in old.materials:new.materials.append(m)
 new.polygons.foreach_set('material_index',np.asarray(material,dtype=np.int32));new.polygons.foreach_set('use_smooth',sm[src].astype(bool))
 # Exact original loop UVs for unchanged triangles; barycentric interpolation only clipped corners.
 for layer in old.uv_layers:
  uv=np.empty(len(old.loops)*2,np.float32);layer.data.foreach_get('uv',uv);uv=uv.reshape(-1,2)
  uvn=np.einsum('fij,fjk->fik',bary,uv[L[src]]).astype(np.float32)
  z=new.uv_layers.new(name=layer.name);z.data.foreach_set('uv',uvn.ravel())
 if old.uv_layers.active is not None:new.uv_layers.active_index=old.uv_layers.active_index
 assert not old.has_custom_normals,'Unexpected custom normals; stop before replacing'
 a0=area(Vw[F]);vout=np.einsum('fij,fjk->fik',bary,Vw[F[src]]);a1=area(vout)
 obj.data=new
 ident=np.all(np.abs(bary-np.eye(3)[None,:,:])<1e-10,axis=(1,2))
 return {'object':obj.name,'originalTriangles':len(F),'newTriangles':len(newF),'oldAreaM2':float(a0.sum()),'newAreaM2':float(a1.sum()),'removedAreaM2':float(a0.sum()-a1.sum()),'exactIdentityTriangles':int(ident.sum()),'newBoundaryVertices':len(index),'uvNames':[z.name for z in new.uv_layers],'customNormals':False}
# Existing source fit requires exact previously exported triangle ordering.
upper=bpy.data.objects['1656 upper path scoped to fitted landward edge'];U=np.load(J/'signal-upper-path-geometry-1725/upper-path-triangles.npz');R=np.load(A/'upper-path-cut-barycentric-recipe.npz');rep={'limits':'Distinct approximate real recessed stair structure, source-fit mouth and lower levels; adapted upper approach grade and approximate 10+10 treads. Preserve landward bypass but no collision/navigation certification or new playable shortcut. Existing selected CP847 short outer stair untouched.','geometry':{},'actualViews':[]}
rep['geometry']['upperClip']=rebuild(upper,R['sourceTriangle'],R['barycentric'],R['material'],U)
# Exact terrain cut: confirmed three generic materials only; actual BVH showed
# old surfaces can penetrate lower corridor. For all stair subsegments, clip
# only portions above local constructed floor-5mm inside source-supported cavity.
terrain=bpy.data.objects['1656 continuous graded mapped terrain'];V,Vw,F,L,mat,sm=current_triangles(terrain);xyz=Vw[F];xz=xyz[:,:,[0,2]]-origin;st=np.stack([xz@axis,xz@cross,xyz[:,:,1]],axis=-1)
allowed={'1651 lower stone and city land, inferred grade','1651 mapped footway stone backing','1656 inferred local pale plaza backing'}
allowed_ids={i for i,m in enumerate(terrain.data.materials)if m and m.name in allowed};assert len(allowed_ids)==3
segments=[]
for sa,sb,ya,yb,ct in [(s0,s1,Y0,Y1,10),(s2,s3,Y1,Y3,10)]:
 xs=np.linspace(sa,sb,ct+1);ys=np.linspace(ya,yb,ct+1)
 segments.extend((float(xs[i]),float(xs[i+1]),float(ys[i+1])) for i in range(ct))
segments.extend([(s1,s2,Y1),(s3,s4,Y3)])
cand=np.isin(mat,list(allowed_ids))&(st[:,:,0].max(1)>=s0)&(st[:,:,0].min(1)<=s4)&(st[:,:,1].max(1)>=t0)&(st[:,:,1].min(1)<=t1)&(st[:,:,2].max(1)>Y3-.005)
sources=[];barys=[];removed=0.;touched=0;eligible=int(cand.sum())
for i in range(len(F)):
 if not cand[i]:
  sources.append(i);barys.append(np.eye(3));continue
 keep=[np.eye(3)];changed=False;coords=st[i]
 for sa,sb,fy in segments:
  if coords[:,0].max()<sa or coords[:,0].min()>sb or coords[:,2].max()<=fy-.005:continue
  # all planes <=0 inside obstruction prism
  planes=[sa-coords[:,0],coords[:,0]-sb,t0-coords[:,1],coords[:,1]-t1,(fy-.005)-coords[:,2]]
  pieces=[]
  for poly in keep:
   out,inside=minus(list(poly),planes);ar=sum(float(area((b@xyz[i])[None])[0])for b in inside)
   if ar<1e-10:pieces.append(poly);continue
   changed=True;removed+=ar;pieces.extend(b for b in out if area((b@xyz[i])[None])[0]>1e-10)
  keep=pieces
  if not keep:break
 if changed:touched+=1
 for b in keep:sources.append(i);barys.append(b)
S=np.array(sources,np.int32);B=np.array(barys);M=mat[S]
report=rebuild(terrain,S,B,M)
assert abs(report['removedAreaM2']-removed)<1e-5
report.update({'exactAllowedGenericMaterials':sorted(allowed),'eligibleTriangles':eligible,'touchedTriangles':touched,'areaConservationResidual':abs(report['removedAreaM2']-removed),'clipClearanceM':.005,'otherTerrainMaterialTrianglesUntouched':int((~np.isin(mat,list(allowed_ids))).sum())})
rep['geometry']['terrainClip']=report
# Add independently source-informed visual stair mesh, no route/collision edits.
mesh=bpy.data.meshes.new('1742 source-constrained physical recessed stair');mesh.from_pydata([tuple(w(v))for v in D['V']],[],D['F'].tolist());mesh.update()
for m in json.load(open(A/'materials-public.json'))['materials']:
 z=bpy.data.materials.new('1742 '+m['name']);z.use_nodes=True;nd=z.node_tree.nodes;lk=z.node_tree.links;p=next(n for n in nd if n.type=='BSDF_PRINCIPLED');p.inputs['Base Color'].default_value=(*m['baseColor'],1);p.inputs['Roughness'].default_value=m['roughness'];p.inputs['Metallic'].default_value=m['metallic']
 if m['id'] in [0,1,2,3,4]:
  # Subtle physical authored granite grain only (not image projection).
  geom=nd.new('ShaderNodeNewGeometry');noise=nd.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=175.;noise.inputs['Detail'].default_value=2.;lk.new(geom.outputs['Position'],noise.inputs['Vector']);r=nd.new('ShaderNodeValToRGB');b=np.array(m['baseColor']);r.color_ramp.elements[0].color=(*np.maximum(b*.77,.001),1);r.color_ramp.elements[1].color=(*np.minimum(b*1.23,.99),1);lk.new(noise.outputs['Fac'],r.inputs[0]);lk.new(r.outputs['Color'],p.inputs['Base Color']);bump=nd.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.0008;bump.inputs['Strength'].default_value=.45;lk.new(noise.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs[0],p.inputs['Normal'])
 mesh.materials.append(z)
mesh.polygons.foreach_set('material_index',D['M'].astype(np.int32));uv=mesh.uv_layers.new(name='1742 physical metric stair UV');uv.data.foreach_set('uv',D['UV'].astype(np.float32).ravel())
stair=bpy.data.objects.new('1742 source-constrained long recessed stair and guard',mesh);s.collection.objects.link(stair)
rep['geometry']['newStairTriangles']=len(mesh.polygons)
# Hide only anonymous standing instances whose audited foot lies inside cut,
# without deleting or changing shared model assets or other figures.
inventory=json.load(open(J/'signal-local-visitor-audit-1727/actual-visitor-instances-private.json'));foot={}
for name,row in inventory['groups'].items():
 if 'footXYZ'in row:foot[name]=np.array(row['footXYZ'])
for row in json.load(open(J/'signal-crowd-density-render-1733/crowd-placements-private.json')):foot[row['name']]=np.array(row['footXYZ'])
removedpeople=[]
for name,v in foot.items():
 d=v[[0,2]]-origin;u=float(d@axis);t=float(d@cross)
 if s0<=u<=s4 and t0<=t<=t1 and v[1]>Y3+.25:
  ob=bpy.data.objects.get(name)
  if ob is not None and ob.instance_collection is not None and not ob.hide_render:
   ob.hide_render=True;removedpeople.append(name)
rep['geometry']['hiddenExactVisitorRootsInsideCavity']=removedpeople
# Actual vertical floor hit audit at supplied independent physical candidate floor samples.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();test=[];mid=(t0+t1)/2
for sa,sb,fy in json.load(open(A/'candidate-floor-audit-public.json'))['floorIntervalsSTY']:
 if sb>=s4-1e-6:sb-=.22
 for uu in np.linspace(sa+.015,sb-.015,10):
  for tt in [t0+.55,t0+1.25,t1-1.25,t1-.55]:
   test.append([float(uu),float(tt),local(uu,tt,fy).tolist(),float(fy)])
hits=[];fail=[]
for uu,tt,xyz,y in test:
 h,p,n,idx,obj,T=s.ray_cast(dg,w([xyz[0],y+.15,xyz[2]]),Vector((0,0,-1)),distance=.35)
 if h and obj.name==stair.name and abs(float(p.z)-y)<.04: hits.append(float(p.z)-y)
 else:fail.append({'local':[uu,tt],'hit':obj.name if h else None,'y':float(p.z)if h else None})
rep['floorAudit']={'samples':len(test),'candidateFloorHits':len(hits),'maxAbsHeightErrorM':max(abs(x)for x in hits)if hits else None,'otherHits':fail}
(O/'stair-integration-public.json').write_text(json.dumps(rep,indent=2))
# No unsupported path claim. Reject significant old terrain occlusion.
assert len(hits)>=.95*len(test),(len(hits),len(test))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-recessed-stair-candidate-1742.blend'))
# Actual matched reserve cameras, walk along landward bypass, translated angle.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def look(C,T,W=900,H=650,F=600):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'stair-integration-public.json').write_text(json.dumps(rep,indent=2))
Dposes=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');Cs=Dposes['C'];fr=json.load(open(J/'signal-upper-paving-material-1735/owner-material-public-metadata.json'))['worldFrame'];o=np.array(fr['originXZ']);a=np.array(fr['alongSouthAxisXZ']);c=np.array(fr['crossRiverAxisXZ']);xx,zz=o+19*a-4.8*c;target=[xx,-2.8,zz]
for i in [69,70]:
 look(Cs[i],target);render(f'reserve{i}-stair-candidate')
found=[]
for st,t in [(s4-2,t0-1.6),(s0+3,t0-1.7)]:
 px,_,pz=local(st,t,0);h,p,n,idx,ob,T=s.ray_cast(dg,w([px,4,pz]),Vector((0,0,-1)),distance=10)
 if h and ob.name==upper.name:
  C0=[px,float(p.z)+1.65,pz];T0=local(st-8 if st>s2 else st+8,t+.8,float(p.z)+.1);look(C0,T0,900,600,520);render('walk-bypass-'+str(len(found)+1));found.append({'local':[st,t],'actualGround':float(p.z),'eyeHeightM':1.65})
rep['walkingPositions']=found;(O/'stair-integration-public.json').write_text(json.dumps(rep,indent=2))
assert len(found)==2,'Both bypass actual walking views required'
