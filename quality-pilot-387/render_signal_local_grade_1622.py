"""Actual candidate local sloped plaza, measured upper stair tread
intervals and real L bench. Precise local masks only; no inferred
lower stair, street/public ferry connection or navigable route."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_lower_landscape_recess_1610.py').read_text()
exec(compile(src.split('# Actual floor visibility audit')[0].replace('actual-1610','actual-1622'),'lower_1610','exec'))
J=p/'journey-expansion-1493';D3=J/'signal-local-grade-candidate';D4=J/'signal-lower-planter-candidate';O=J/'signal-local-grade-actual-1622';O.mkdir(exist_ok=True)
grade=json.load(open(D3/'local-grade-geometry-v1-public.json'));stair=json.load(open(D3/'upper-stair-visible-geometry-v1-public.json'))
Agrade=np.load(D3/'local-grade-geometry-v1-private.npz');Astep=np.load(D3/'upper-stair-visible-geometry-v1-private.npz');hull=np.array(grade['hullXZ'])
def convex(points):
 Q=sorted(set(tuple(x)for x in points))
 def cr(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
 lo=[];hi=[]
 for x in Q:
  while len(lo)>=2 and cr(lo[-2],lo[-1],x)<=0:lo.pop()
  lo.append(x)
 for x in reversed(Q):
  while len(hi)>=2 and cr(hi[-2],hi[-1],x)<=0:hi.pop()
  hi.append(x)
 return np.array(lo[:-1]+hi[:-1])
stair_hull=convex(Astep['V'][:,[0,2]])
# Exact convex hull subtraction preserving each old surface's UV and
# material. No change to outside faces or any unrelated mesh.
def clip_convex_mesh(o,poly):
 poly=np.array(poly)
 if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:poly=poly[::-1]
 old=o.data;uvnames=[u.name for u in old.uv_layers];verts=[];faces=[];mids=[];loopuv=[];changed=0
 edges=[(a,b-a) for a,b in zip(poly,np.roll(poly,-1,axis=0))]
 constraints=[lambda q,a=a,d=d:d[0]*(-q[1]-a[1])-d[1]*(q[0]-a[0])for a,d in edges]
 minxz=poly.min(0);maxxz=poly.max(0);inv=o.matrix_world.inverted()
 for face in old.polygons:
  pp=[(np.array(o.matrix_world@old.vertices[old.loops[k].vertex_index].co),np.array([list(old.uv_layers[n].data[k].uv)for n in uvnames]).reshape(-1,2))for k in face.loop_indices]
  z=np.array([a0[0]for a0 in pp]);xz=np.c_[z[:,0],-z[:,1]]
  if (xz.max(0)<minxz).any()or(xz.min(0)>maxxz).any():parts=[pp]
  else:
   # Verify actual overlap rather than writing split faces for bbox-only hit.
   inside=pp
   for func in constraints:
    if not inside:break
    inside=clip(inside,func,True)
   if inside:parts=subtract(pp,constraints);changed+=1
   else:parts=[pp]
  for pp in parts:
   z=np.array([x[0]for x in pp]);ar=sum(np.linalg.norm(np.cross(z[k]-z[0],z[k+1]-z[0]))for k in range(1,len(z)-1))
   if ar<1e-9:continue
   ix=len(verts);verts.extend([tuple(inv@Vector(x[0]))for x in pp]);faces.append(tuple(range(ix,ix+len(pp))));mids.append(face.material_index);loopuv.extend([x[1]for x in pp])
 if changed:
  me=bpy.data.meshes.new(old.name+' scoped grade1622');me.from_pydata(verts,[],faces);me.update()
  for mt in old.materials:me.materials.append(mt)
  for f,i in zip(me.polygons,mids):f.material_index=i
  for j,n in enumerate(uvnames):
   uv=me.uv_layers.new(name=n)
   for k,z in enumerate(loopuv):uv.data[k].uv=z[j]
  o.data=me
 return changed
fix={}
for ob in list(bpy.data.objects):
 if ob.type!='MESH':continue
 if ob.name in ('actual west land underlying existing promenade','extended physical Huangpu water') or ob.name.startswith(('1606 lower-terrace supported patches','1608 inferred local lower stone cell')):
  n0=clip_convex_mesh(ob,hull)
  if n0:fix[ob.name]={'grade':n0}
 if ob.name in ('actual west land underlying existing promenade','extended physical Huangpu water'):
  n0=clip_convex_mesh(ob,stair_hull)
  if n0:fix.setdefault(ob.name,{})['upperStair']=n0
def load_fixture(dir0,stem,name):
 q0=json.load(open(dir0/(stem+'-public.json')));a0=np.load(dir0/(stem+'-private.npz'));mats=[]
 for mt in q0['materials']:
  m=m0('1622 '+mt['name'],mt['rgb'],mt['roughness'],mt.get('metallic',0));N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF')
  if mt.get('observedAtlas'):
   tx=N.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(dir0/mt['observedAtlas']));tx.extension='CLIP';uv=N.new('ShaderNodeTexCoord');L.new(uv.outputs['UV'],tx.inputs['Vector']);em=N.new('ShaderNodeEmission');L.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95;mx=N.new('ShaderNodeMixShader');L.new(tx.outputs['Alpha'],mx.inputs[0]);L.new(b.outputs[0],mx.inputs[1]);L.new(em.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],N.get('Material Output').inputs[0])
  mats.append(m)
 V0=a0['V'];F0=a0['F'];M=a0['M'];U=a0['UV'];me=bpy.data.meshes.new(name);me.from_pydata([tuple(world(q))for q in V0],[],F0.tolist());me.update()
 for mt in mats:me.materials.append(mt)
 me.polygons.foreach_set('material_index',M.astype('i4'));uv=me.uv_layers.new(name='source local UV');uv.data.foreach_set('uv',U.astype('f4').ravel());ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob,len(F0)
g,ng=load_fixture(D3,'local-grade-geometry-v1','1622 bounded local sloped lower plaza')
st,nst=load_fixture(D3,'upper-stair-visible-geometry-v1','1622 eleven observed upper stair nosings')
bn,nb=load_fixture(D4,'bench-geometry-v1','1622 observed L bench candidate')
# Actual ray tests target the local grade and upper tread surfaces only.
for o0 in bpy.context.scene.objects:
 if o0.hide_render:
  try:o0.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def ray(q0):
 hit,pt,n,i,b,_=s.ray_cast(dg,world(q0+[0,5,0]),Vector((0,0,-1)),distance=5.15);return {'point':q0.tolist(),'firstHit':b.name if hit else 'no-hit','Y':float(pt.z)if hit else None}
samplesg=[]
for f in Agrade['F']:
 v=Agrade['V'][f]
 for t1,t2 in [(.2,.2),(.6,.2),(.2,.6),(.33,.33)]:
  samplesg.append(t1*v[0]+t2*v[1]+(1-t1-t2)*v[2])
samplesst=[]
for f in Astep['F']:
 v=Astep['V'][f]
 if np.ptp(v[:,1])<.002 and abs(np.cross(v[1]-v[0],v[2]-v[0])[1])>.02:samplesst.append(v.mean(0))
rep={'scopedCandidateCuts':fix,'gradeTriangles':ng,'upperStairTriangles':nst,'benchTriangles':nb,'actualGradeRayTests':[ray(q0) for q0 in samplesg],'actualStairRayTests':[ray(q0)for q0 in samplesst],'limits':'Local source-anchored candidate surfaces only; grade training points approximate and whole reserve photo position bias persists. Bench placement provisional. No lower flight or street-to-ferry access claim; no navigation.'};(O/'audit-1622-public.json').write_text(json.dumps(rep,indent=2));print({**rep,'actualGradeRayTests':{n:sum(x['firstHit']==n for x in rep['actualGradeRayTests'])for n in set(x['firstHit']for x in rep['actualGradeRayTests'])},'actualStairRayTests':{n:sum(x['firstHit']==n for x in rep['actualStairRayTests'])for n in set(x['firstHit']for x in rep['actualStairRayTests'])}},flush=True)
# Walking-height upper viewpoints looking at the measured local features.
def station_for(target):
 sta=np.linspace(float(ST[0]),float(ST[-1]),500);coords=np.array([pt(t)for t in sta]);dist=np.linalg.norm(coords-np.array(target)[[0,2]],axis=1);dist[dist<2.5]=np.inf;return float(sta[np.argmin(dist)])
target1=[194.,-5.8,547.];target2=[190.7,-3.6,512.7]
cases={'plaza-bench-dusk':(station_for(target1),target1),'upper-stair-dusk':(station_for(target2),target2)};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.07
for key in keys:
 sta,target=cases[key];po=pt(sta);C0=np.array([po[0],float(np.interp(sta,ST,YY))+1.65,po[1]]);fw=np.array(target)-C0;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'stationM':sta,'cameraWorldM':C0.tolist(),'actualRender':True,'seconds':time.time()-t0});rep['renders']=rows;(O/'audit-1622-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
