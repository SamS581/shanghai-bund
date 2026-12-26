"""Candidate IFC duplicate cleanup restricted to measured legacy surfaces
inside or within 8m of independently mapped twin tower envelopes.
No global hiding, no edits saved to prior shared scene. Actual same-view
night test; geometrically sampled audit of 1589 known occluded pixels."""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_ring_apple_mall_1577.py').read_text();exec(compile(src.split("print('1562 towers")[0],'physical_ring_1577','exec'));mode(True);mode1577(True)
D=p/'journey-expansion-1493'/'ring-legacy-clips-1589';O=D/'actual-1593';O.mkdir(exist_ok=True)
fp=[np.array(row['footprintXZ'])for row in tdata['towers']]
def near(q,P,margin=8):
 # Signed halfplanes for convex footprints; use area orientation.
 a=np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1));side=np.sign(a)
 E=np.roll(P,-1,axis=0)-P;d=q-P
 return bool(np.all(side*(E[:,0]*d[:,1]-E[:,1]*d[:,0])>=-margin*np.linalg.norm(E,axis=1)))
target=['measured eastFacadeLandmarks','measured upperLandmarks']
counts={}
for name in target:
 ob0=bpy.data.objects.get(name)
 if not ob0 or ob0.type!='MESH':continue
 me=ob0.data.copy();ob0.data=me;bm=bmesh.new();bm.from_mesh(me);drop=[]
 for face in bm.faces:
  worldp=np.array([tuple(ob0.matrix_world@v.co) for v in face.verts]);pts=np.stack([worldp[:,0],-worldp[:,1]],1);yc=worldp[:,2].mean()
  if yc<-4 or yc>265:continue
  # Require entire face inside one expanded polygon so other buildings retain geometry.
  if any(all(near(x,P) for x in pts) for P in fp):drop.append(face)
 counts[name]={'removedFaces':len(drop),'priorFaces':len(bm.faces)}
 if drop:bmesh.ops.delete(bm,geom=drop,context='FACES')
 bm.to_mesh(me);bm.free();me.update()
# Check same 1589 ray pixels formerly blocked by local measured surfaces.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();C0=np.array([cx-30.,Y+1.65,cz-math.sqrt(R0*R0-30**2)]);fw=np.array([1063.,32.,93.])-C0;fw/=np.linalg.norm(fw);v0=world(fw);r0=v0.cross(Vector((0,0,1)));r0.normalize();u0=r0.cross(v0);W,H=18,12;f=W*18./36;checks=[]
for row in json.load(open(D/'hit-grid-private.json')):
 if row['object'] not in target:continue
 x,y=row['x'],row['y'];D0=v0+(x+.5-W/2)/f*r0+(H/2-y-.5)/f*u0;D0.normalize();pos=world(C0)
 for _ in range(40):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,D0,distance=20000)
  if not hit:break
  if obj.hide_render:pos=pt+D0*.04;continue
  break
 checks.append({'gridPixel':[x,y],'old':row['object'],'new':obj.name if hit else 'sky','hitWorldM':[pt.x,pt.z,-pt.y]if hit else None})
rep={'candidateClipMarginM':8,'targetObjects':counts,'sameRayChecks':checks,'limits':'Candidate only, exact mapped IFC footprints plus 8m margin; geometry first hit not photorealistic validation. Do not select without actual render.'};(O/'clip-1593-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100;s.render.use_persistent_data=False;ob.hide_render=False
cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=18.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/'ring-eye-ifc-night.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualRender']=True;rep['seconds']=time.time()-t;(O/'clip-1593-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
