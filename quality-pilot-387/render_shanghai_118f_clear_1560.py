"""Actual physical Shanghai Tower 118F prototype on shared city geometry.
Source-informed deck ring, not a surveyed plan. No photo plate used.
Thin transparent glass physically approximated; atmospheric distance
blend is explicitly illustrative. No claim interior route is verified."""
import bpy,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'shanghai-118f-interior-prototype';O=D/'actual-1560';O.mkdir(exist_ok=True)
src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('# Reuse exact prior camera')[0],'context_1512','exec'))
J=p/'journey-expansion-1493';D=J/'shanghai-118f-interior-prototype';O=D/'actual-1560';O.mkdir(exist_ok=True)
a=json.load(open(D/'shanghai-118f-public.json'));A=np.load(D/'shanghai-118f-mesh.npz');center=np.array(a['centerXZ']);floor=a['deckY'];paths=np.array(a['viewerEyePathXYZ']);s=bpy.context.scene
for o in bpy.data.objects:
 if o.name=='1499 gallery':o.hide_render=True
# Hide only old tower volume intersecting the candidate visitor ring.
# Shared distant city mesh has a Shanghai Tower exclusion at 70m.
hidden0=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.name.startswith('1512 '):continue
 if o.name.startswith('Shanghai Tower physical') or o.name in ['measured ShanghaiTowerLandmark']:
  o.hide_render=True;hidden0.append(o.name);continue
 b=np.array([o.matrix_world@Vector(q) for q in o.bound_box]);cx=(b[:,0].min()+b[:,0].max())/2;cz=-(b[:,1].min()+b[:,1].max())/2
 if np.linalg.norm(np.array([cx,cz])-center)<100 and b[:,2].max()>floor-.15 and b[:,2].min()<floor+8 and np.ptp(b[:,0])<220 and np.ptp(b[:,1])<220:
  o.hide_render=True;hidden0.append(o.name)
# Remove only Shanghai Tower portion of legacy shared upper landmark
# mesh; preserve other towers in the same object. This is temporary
# render-only clipping, not a destructive change to the source scene.
legacy=bpy.data.objects.get('measured upperLandmarks');removed=0
if legacy is not None:
 import bmesh
 legacy.data=legacy.data.copy();bm=bmesh.new();bm.from_mesh(legacy.data);mat=legacy.matrix_world
 drop=[]
 for f0 in bm.faces:
  v0=np.array([mat@v.co for v in f0.verts]);mid=np.mean(v0,axis=0)
  if np.linalg.norm(np.array([mid[0],-mid[1]])-center)<100 and np.max(v0[:,2])>floor-15:drop.append(f0)
 removed=len(drop)
 if drop:bmesh.ops.delete(bm,geom=drop,context='FACES')
 bm.to_mesh(legacy.data);bm.free();legacy.data.update()
print('1560 old envelope',hidden0,'clipped legacy faces',removed,flush=True)
mats=[]
for i,q in enumerate(a['matNames']):
 m=basic('1555 118F '+q['name'],tuple(q['rgb']),q['roughness'],q['metallic']);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
 if i==4:
  # Real source shows clear thin glass. Single geometric surface, use
  # Fresnel mixture of transparent transmission and reflective tint.
  tr=n.new('ShaderNodeBsdfTransparent');tr.inputs[0].default_value=(.985,.994,1.,1.);gl=n.new('ShaderNodeBsdfGlossy');gl.inputs['Color'].default_value=(.91,.96,.98,1);gl.inputs['Roughness'].default_value=.025;fr=n.new('ShaderNodeFresnel');fr.inputs['IOR'].default_value=q.get('ior',1.45);mi=n.new('ShaderNodeMixShader');l.new(fr.outputs[0],mi.inputs[0]);l.new(tr.outputs[0],mi.inputs[1]);l.new(gl.outputs[0],mi.inputs[2]);l.new(mi.outputs[0],n.get('Material Output').inputs['Surface'])
 if i==0 or i==1:
  geo=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=22 if i==0 else 65;tex.inputs['Detail'].default_value=2;l.new(geo.outputs['Position'],tex.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12 if i==0 else .27;bump.inputs['Distance'].default_value=.012 if i==0 else .016;l.new(tex.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
  if i==1:
   # Dense ceiling perforation, inferred physical pitch. No source pixels.
   wave=n.new('ShaderNodeTexVoronoi');wave.inputs['Scale'].default_value=32;wave.distance='EUCLIDEAN';wave.feature='F1';l.new(geo.outputs['Position'],wave.inputs['Vector']);cut=mathnode(n,l,'LESS_THAN',wave.outputs['Distance'],.24);mix=n.new('ShaderNodeMixRGB');l.new(cut,mix.inputs[0]);mix.inputs[1].default_value=(*q['rgb'],1);mix.inputs[2].default_value=(.035,.038,.039,1);l.new(mix.outputs[0],b.inputs['Base Color'])
 if 'emission' in q:b.inputs['Emission Color'].default_value=(*np.array(q['emission'])/3,1);b.inputs['Emission Strength'].default_value=3.
 mats.append(m)
V=A['vertices'];F=A['triangles'];M=A['material_ids'];mesh=bpy.data.meshes.new('1555 full physical 118F candidate');mesh.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F.tolist());mesh.update()
for m in mats:mesh.materials.append(m)
mesh.polygons.foreach_set('material_index',M.astype('i4'));interior=bpy.data.objects.new('1555 transparent Shanghai Tower ring',mesh);s.collection.objects.link(interior)
# Source photograph has north / 118F / 546M on one glass bay. Exact
# lettering coordinates estimated, independently authored text.
per=np.array(a['perimeterXZ']);north=int(np.argmin(per[:,1]));V0=per[north];v1=per[(north+1)%len(per)];vv=(v1-V0)/np.linalg.norm(v1-V0);mid=(v1+V0)*.5;normal=(mid-center)/np.linalg.norm(mid-center);inside=mid-normal*.035
fontmat=basic('1555 observed green glass lettering',(.025,.19,.13),.85)
def text_on_glass(name,txt,y,size):
 cu=bpy.data.curves.new(name,'FONT');cu.body=txt;cu.align_x='CENTER';cu.align_y='CENTER';cu.size=size;cu.extrude=.001;ob=bpy.data.objects.new(name,cu);s.collection.objects.link(ob);ob.location=world([inside[0],floor+y,inside[1]])
 # Text faces into ring. screen right from local inward-facing direction.
 inward=world([-normal[0],0,-normal[1]]);ob.rotation_euler=inward.to_track_quat('Z','Y').to_euler();cu.materials.append(fontmat)
text_on_glass('1555 north directional label','NORTH',2.30,.20);text_on_glass('1555 source level label','118F',1.85,.20);text_on_glass('1555 source height label','546M',1.59,.20)
# Illustrative atmospheric perspective applied to mapped city material
# only; no photographic background, no claim of measured visibility.
for m in materials+terrain:
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeVectorMath');sep.operation='DISTANCE';l.new(g.outputs['Position'],sep.inputs[0]);sep.inputs[1].default_value=world([center[0],floor,center[1]]);fade=mathnode(n,l,'SUBTRACT',1.,mathnode(n,l,'POWER',math.e,mathnode(n,l,'MULTIPLY',sep.outputs['Value'],-.00022)));m0=n.new('ShaderNodeMixRGB');l.new(fade,m0.inputs[0]);prev=b.inputs['Base Color'];old=prev.links[0].from_socket if prev.is_linked else tuple(prev.default_value)
 if isinstance(old,tuple):m0.inputs[1].default_value=old
 else:l.new(old,m0.inputs[1])
 m0.inputs[2].default_value=(.45,.57,.66,1);l.new(m0.outputs[0],prev)
# Candidate walk centerline is closed and 123 station samples. Check
# actual first hits for floor and outward transmitted glass.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();floorHits=0;paneHits=0;block={};behindGlass={};clearBeyond=0
for j,C0 in enumerate((paths+np.roll(paths,-1,axis=0))*.5):
 c=world(C0);okay,pt,_,_,ob,_=s.ray_cast(dg,c,Vector((0,0,-1)),distance=2.0)
 if okay and ob==interior and abs((c-pt).length-1.65)<.03:floorHits+=1
 target=(np.array(a['perimeterXZ'])[j]+np.array(a['perimeterXZ'])[(j+1)%len(paths)])*.5;t=target-C0[[0,2]];t/=np.linalg.norm(t);forward=world([t[0],0,t[1]]);okay,pt,_,idx,ob,_=s.ray_cast(dg,c,forward,distance=30)
 if okay and ob==interior and mesh.polygons[idx].material_index==4:
  paneHits+=1;orig=pt+forward*.015
  for k0 in range(20):
   hit,pp,nn,ff0,o0,_=s.ray_cast(dg,orig,forward,distance=30.)
   if not hit:clearBeyond+=1;break
   if o0.hide_render:orig=pp+forward*.015;continue
   behindGlass[o0.name]=behindGlass.get(o0.name,0)+1;break
 elif okay:block[ob.name]=block.get(ob.name,0)+1
aud={'stations':len(paths),'floorFirstHits':floorHits,'outwardGlassFirstHits':paneHits,'opaqueOrOtherFirstHits':block,'clear30mBeyondGlass':clearBeyond,'behindGlassBlockingObjects':behindGlass,'hiddenOldTowerMeshes':hidden0,'clippedLegacyShanghaiTowerFaces':removed,'limits':'Actual candidate ring rays, geometry approximation, no survey of actual 118F access.'};(O/'ray-audit-1560-public.json').write_text(json.dumps(aud,indent=2));print(aud,flush=True)
s.cycles.samples=8;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.05;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_persistent_data=False
rows=[];w=s.world.node_tree.nodes.get('Background');cases=['north-window-day','west-translated-day','north-window-night']
keys=sys.argv[sys.argv.index('--')+1:] if '--'in sys.argv else cases
for key in cases:
 if key not in keys:continue
 isNight=key.endswith('night');w.inputs[0].default_value=(.08,.12,.20,1)if isNight else (.67,.78,.92,1);w.inputs[1].default_value=.16 if isNight else .9
 # Actual north and translated west view, from normal eye height
 # looking slightly downward as into the source-like high panorama.
 if key.startswith('north'):i=int(np.argmin(paths[:,2]));FW=np.array([0.,-.13,-1.])
 else:i=int(np.argmin(paths[:,0]));FW=np.array([-1.,-.14,-.2])
 C0=(paths[i]+paths[(i+1)%len(paths)])*.5;FW/=np.linalg.norm(FW);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(FW).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=24.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'prototypeNominalHeight':546.,'windowBayCountEstimated':a['windowCount'],'limits':'Actual physically rendered approximate interior and geography. No measured tower room plan, no exact glazing count, incomplete city façades, illustrative atmospheric haze and lighting. No final walkthrough claim.'};rows.append(row);(O/'report-1560-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
