"""Actual physical expanded lower plaza candidate from connected
two-group source support, retaining the measured grade hull and bench.
Optional observed flower row shown separately; unsupported lower route
remains disconnected. No wholesale terrain deletion."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_visibility_skirt_1626.py').read_text()
exec(compile(src.split('# Render same previous')[0].replace('signal-local-visibility-1626','signal-local-visibility-1628'),'signal1626_setup','exec'))
J=p/'journey-expansion-1493';D5=J/'signal-expanded-plane-1627';D6=J/'signal-flower-planter-candidate';O=J/'signal-expanded-plaza-actual-1628';O.mkdir(exist_ok=True)
exp=json.load(open(D5/'expanded-plane-evidence-public.json'));pitch=exp['coarseTilePitchM'];rect=[(q['cellXZ'][0],q['cellXZ'][0]+pitch,q['cellXZ'][1],q['cellXZ'][1]+pitch)for q in exp['tileScores']]
# Exact coverage tile rectangles; no outside clipping or changes to
# measured grade hull, source constrained upper stairs or upper walk.
cuts={}
for ob in list(bpy.data.objects):
 if ob.type!='MESH':continue
 if ob.name in ('actual west land underlying existing promenade','extended physical Huangpu water')or ob.name.startswith(('1606 lower-terrace supported patches','1608 inferred local lower stone cell','1626 inferred near-hull visibility skirt')):
  n=clip_land(ob)
  if n:cuts[ob.name]=n
# New tiles outside existing source-fit measured hull only. Every tile
# has photometric support, uncertain plane elevation outside hull.
a1=np.load(D5/'candidate-plane-mesh-private.npz');VV=a1['vertices'];FF=a1['triangles'];U0=a1['uv'];h0=np.array(grade['hullXZ'])
if np.sum(h0[:,0]*np.roll(h0[:,1],-1)-h0[:,1]*np.roll(h0[:,0],-1))<0:h0=h0[::-1]
edges=[(a,b-a)for a,b in zip(h0,np.roll(h0,-1,axis=0))]
cons=[lambda x,v=v,d=d:d[0]*(x[2]-v[1])-d[1]*(x[0]-v[0])for v,d in edges]
V0=[];F0=[];UV0=[]
for f in FF:
 parts=subtract([(VV[i],U0[i])for i in f],cons)
 for pp in parts:
  v=np.array([z[0]for z in pp]);u=np.array([z[1]for z in pp])
  for j in range(1,len(v)-1):
   ids=[0,j,j+1];A=v[ids]
   if np.linalg.norm(np.cross(A[1]-A[0],A[2]-A[0]))<1e-8:continue
   if np.cross(A[1]-A[0],A[2]-A[0])[1]<0:ids=[0,j+1,j]
   ix=len(V0);V0.extend(v[ids]);UV0.extend(u[ids]);F0.append([ix,ix+1,ix+2])
V0=np.array(V0);F0=np.array(F0);UV0=np.array(UV0)
mat=m0('1628 actual corroborated source atlas with physical opaque fallback',(.42,.40,.37),.86);N=mat.node_tree.nodes;L=mat.node_tree.links;b=N.get('Principled BSDF');tx=N.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(D5/'candidate-source-atlas-private.png'));tx.extension='CLIP';uv=N.new('ShaderNodeTexCoord');L.new(uv.outputs['UV'],tx.inputs['Vector']);em=N.new('ShaderNodeEmission');L.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95;mx=N.new('ShaderNodeMixShader');L.new(tx.outputs['Alpha'],mx.inputs[0]);L.new(b.outputs[0],mx.inputs[1]);L.new(em.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],N.get('Material Output').inputs[0])
me=bpy.data.meshes.new('1628 connected texture-supported lower plaza tiles');me.from_pydata([tuple(world(v))for v in V0],[],F0.tolist());me.materials.append(mat);me.update();uv=me.uv_layers.new(name='source local UV');uv.data.foreach_set('uv',UV0[F0].astype('f4').ravel());ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob)
# Physical eight independently located planters; no invented extra
# row. Test visibility/ground contact separately; no broad ground
# deletion around planter positions.
planter,nt=load_fixture(D6,'signal-flower-row-geometry-v1','1628 eight source-located red flower vessels')
plan=json.load(open(D6/'signal-flower-row-geometry-v1-public.json'))
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def down(c):
 hit,pt,n,i,o,_=s.ray_cast(dg,world(c+[0,4,0]),Vector((0,0,-1)),distance=4.5);return {'point':c.tolist(),'firstHit':o.name if hit else 'no-hit','worldHitY':float(pt.z)if hit else None}
floors=[down(V0[f].mean(0))for f in F0[::max(1,len(F0)//45)]]
prow=[]
for q in plan['moduleRows']:
 x,z=q['shellCenterXZ'];target=np.array([x,q['groundFootYInferred'],z]);prow.append({'i':q['i'],'groundFootYInferred':q['groundFootYInferred'],**down(target)})
d2=grade['gradePlaneCenterXYZ'];p0=np.array([191.22304445927548,-5.865389509556713,544.9279568783442]);cams=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
def targetray(c,t):
 dd=world(t-c).normalized();orig=world(c);L=float(np.linalg.norm(t-c));hit,pt,n,i,o,_=s.ray_cast(dg,orig,dd,distance=L+.12);return {'firstHit':o.name if hit else 'no-hit','distanceM':float((pt-orig).length)if hit else None,'targetDistanceM':L}
r={'expandedTiles':len(rect),'actualExpandedMeshTriangles':len(F0),'actualFloorSamples':floors,'preservedGradeHull':True,'oldOverlapCutFaceOperations':cuts,'planterModelTriangles':nt,'planterLocalFootRayTests':prow,'benchSource65Ray':targetray(cams[65],p0),'limits':'Candidate continuation plane outside true landmark hull inferred; texture observed only alpha-supported samples, masked gaps opaque physical fallback. Flower vessels source localized, ground contact not certified. Do not infer lower grade continuity, public access or lifelike rendering.'};(O/'audit-1628-public.json').write_text(json.dumps(r,indent=2));from collections import Counter;print({**r,'actualFloorSamples':Counter(x['firstHit']for x in floors),'planterLocalFootRayTests':Counter(x['firstHit']for x in prow)},flush=True)
# Same source-trained camera65 for texture comparison and another
# exact source frame62 pointing toward the visible stair/planter row.
cases={'source65-bench':(65,np.array([191.,-5.5,546.8]),850),'source62-stair-planters':(62,np.array([191.5,-4.1,518.0]),720)}
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[];s.render.resolution_x=810;s.render.resolution_y=540;s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
for key in keys:
 idx,tar,F=cases[key];c=cams[idx];fw=tar-c;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*F/1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'sourceCameraIndex':idx,'actualRender':True,'seconds':time.time()-t});r['renders']=rows;(O/'audit-1628-public.json').write_text(json.dumps(r,indent=2));print(rows[-1],flush=True)
