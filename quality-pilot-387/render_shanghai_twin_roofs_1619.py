"""Same-camera 118F physical comparison: correct Jin Mao and SWFC
map placement/upper forms, with candidate-only old mesh scope.
No modification of selected ground-view scene or building access."""
import bpy,bmesh,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_atmosphere_1617.py').read_text()
exec(compile(src.split('keys=sys.argv')[0].replace('actual-1617','actual-1619'),'atmosphere_base','exec'))
J=p/'journey-expansion-1493';D2=J/'shanghai-twin-upper-roofs-candidate';O=D2/'actual-1619';O.mkdir(exist_ok=True)
a=json.load(open(D2/'twin-upper-roofs-public.json'));am=json.load(open(D2/'mapped-tower-footprints-public.json'));v=a['variants']['geographic']
C2=np.array([1437.408718,544.22,431.800528]);fw=np.array([.529208,-.509245,-.678681]);cam=s.camera;cam.location=world(C2);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=18.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000
for node in instances:node.inputs['Camera Position'].default_value=cam.location
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
rows=[]
def rendercase(key):
 s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);z={'case':key,'seconds':time.time()-t,'actualRender':True,'cameraWorldM':C2.tolist(),'forwardWorld':fw.tolist(),'horizontalFovDeg':90};rows.append(z);print(z,flush=True);(O/'renders-1619-public.json').write_text(json.dumps(rows,indent=2))
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['before','geographic']
if 'before'in keys:rendercase('before')
# Only remove old upper tower-specific polygons by all vertex radius,
# same selection as independently verified export; not relying on indices
# that changed due to host clipping.
old=bpy.data.objects.get('measured upperLandmarks');bm=bmesh.new();bm.from_mesh(old.data);bm.verts.ensure_lookup_table();W=np.array([tuple(old.matrix_world@w.co) for w in bm.verts]);V=np.stack([W[:,0],W[:,2],-W[:,1]],1)
JOLD=np.array([1520.48675,269.69257]);SOLD=np.array([1647.06335,341.48486]);rj=np.linalg.norm(V[:,[0,2]]-JOLD,axis=1);rs=np.linalg.norm(V[:,[0,2]]-SOLD,axis=1);rm=[];cnt=[0,0]
for f in bm.faces:
 ix=[w.index for w in f.verts]
 if max(rj[ix])<60 and min(V[ix,1])>=296-1e-3:rm.append(f);cnt[0]+=1
 elif max(rs[ix])<65 and min(V[ix,1])>=260-1e-3:rm.append(f);cnt[1]+=1
assert cnt[0]==11144 and cnt[1]==57548, cnt
bmesh.ops.delete(bm,geom=rm,context='FACES');bm.to_mesh(old.data);bm.free();old.data.update()
hidden=[]
for o in bpy.context.scene.objects:
 if o.type=='MESH' and o.name.startswith(('Jin Mao physical stepped lower tier','SWFC physical lower shell')):
  o.hide_render=True;o.hide_set(True);hidden.append(o.name)
for id0 in ['188377486','119c8e0e-bd88-4f46-bf99-8559cc7b23ac','ovt-119c8e0e-bd88-4f46-bf99-8559cc7b23ac']:
 for pre in ['solid east context ','solid building ']:
  ob=bpy.data.objects.get(pre+id0)
  if ob:ob.hide_render=True;ob.hide_set(True);hidden.append(ob.name)
# Broad generic context at actual mapped sites: exact main-tower ring,
# only all-vertex overlap. Do not remove whole Jin Mao podium footprint.
B=np.load(J/'elevated-city-1506/elevated-buildings-1510-mesh.npz');VV=B['V'];FF=B['F'];MM=B['M'];X=VV[:,[0,2]];remove=np.zeros(len(FF),bool);counts={}
def inring(points,poly,buffer=.65):
 x,z=points.T;inside=np.zeros(len(points),bool);d=np.full(len(points),np.inf)
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  dv=b-a;u=np.clip(((points-a)*dv).sum(1)/max((dv*dv).sum(),1e-12),0,1);d=np.minimum(d,np.linalg.norm(points-a-u[:,None]*dv,axis=1));inside^=((a[1]>z)!=(b[1]>z))&(x<(b[0]-a[0])*(z-a[1])/(b[1]-a[1]+1e-12)+a[0])
 return inside|(d<=buffer)
for ring in am['footprintRings']:
 if ring['id'] not in ['188377486','119c8e0e-bd88-4f46-bf99-8559cc7b23ac']:continue
 poly=np.array(ring['ringWorldXZ']);ii=np.where((X>=poly.min(0)-.66).all(1)&(X<=poly.max(0)+.66).all(1))[0];mask=np.zeros(len(X),bool);mask[ii]=inring(X[ii],poly);rm0=mask[FF].all(1);remove|=rm0;counts[ring['id']]=int(rm0.sum())
if remove.any():
 mesh0=bo.data;mats0=list(mesh0.materials);bpy.data.objects.remove(bo,do_unlink=True);bpy.data.meshes.remove(mesh0);bo=import_mesh({'V':VV,'F':FF[~remove],'M':MM[~remove]},'1619 broad exact map tower overlap removed',mats0,True)
del B,VV,FF,MM,X,remove
colors=[(.13,.20,.23),(.60,.61,.60),(.065,.075,.08),(.54,.49,.40),(.18,.28,.30),(.61,.62,.61),(.31,.32,.32),(.59,.54,.43),(.20,.17,.14)]
rough=[.26,.37,.65,.62,.24,.36,.68,.53,.30];metal=[.34,.72,.12,.18,.18,.56,.14,.45,.28];mats=[]
for i,col in enumerate(colors):
 m=basic('1619 physical roof material '+str(i),col,rough[i],metal[i]);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
 if i in (0,8):
  # Fine facade cadence on retained transformed lower mesh and upper
  # surfaces, generic physical material not a photographic texture.
  geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);fr=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['Z'],3.65));band=mathnode(n,l,'LESS_THAN',fr,.06);mix=n.new('ShaderNodeMixRGB');l.new(band,mix.inputs[0]);mix.inputs[1].default_value=(*col,1);mix.inputs[2].default_value=(.39,.40,.38,1);l.new(mix.outputs[0],b.inputs['Base Color'])
 out=n.get('Material Output');prior=out.inputs['Surface'].links[0].from_socket;node=n.new('ShaderNodeGroup');node.node_tree=grp;node.inputs['Camera Position'].default_value=cam.location;l.new(prior,node.inputs['Existing Surface']);l.new(node.outputs['Atmosphere Surface'],out.inputs['Surface']);m.cycles.emission_sampling='NONE';mats.append(m)
new=[]
for file,nm in [('upper-roofs-geographic.npz','1619 real mapped twin crown candidate'),('lower-geographic-comparison.npz','1619 retained lower twin structure geographic')]:
 A0=np.load(D2/file);ob=mesh(nm,A0['vertices'],A0['triangles'],A0['material_ids'],mats);new.append({'name':ob.name,'triangles':len(A0['triangles'])})
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def through(target):
 a0=world(C2);dir0=world(np.array(target)-C2).normalized();o=a0.copy();ss=[]
 for _ in range(10):
  hit,pt,n,idx,b,_=s.ray_cast(dg,o,dir0,distance=700)
  if not hit:break
  mi=b.data.polygons[idx].material_index if b.type=='MESH'and idx>=0 and idx<len(b.data.polygons) else -1
  ss.append({'name':b.name,'mat':mi,'distanceM':float((pt-a0).length),'positionWorld':[float(pt.x),float(pt.z),float(-pt.y)]})
  if b.name=='1609 actual 118F single-skin candidate' and mi==4:o=pt+dir0*.002
  elif b.name=='1609 transparent rendered north signage':o=pt+dir0*.002
  else:break
 return ss
targets={'jin-tip':[v['jin']['centerXZ'][0],v['jin']['topWorldY'],v['jin']['centerXZ'][1]],'jin-crown':[v['jin']['centerXZ'][0],v['jin']['crown369_6WorldY'],v['jin']['centerXZ'][1]],'swfc-crest':[v['swfc']['centerXZ'][0],v['swfc']['topWorldY'],v['swfc']['centerXZ'][1]],'swfc-97roof':[v['swfc']['centerXZ'][0],v['swfc']['lowerBridgeRoofMaxWorldY'],v['swfc']['centerXZ'][1]]}
rep={'oldUpperRemovedByIdentity':{'jin':cnt[0],'swfc':cnt[1]},'oldLowerAndExactOverlapHidden':hidden,'broadOverlapsRemovedByExactRing':counts,'newMeshes':new,'targetRayAudit':{k:through(t)for k,t in targets.items()},'limits':'Map corrected elevated candidate only. Individual local tower dimensions from design/photo informed estimates, not survey or selected ground facade alignment.'};(O/'audit-1619-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if 'geographic' in keys:rendercase('geographic')
