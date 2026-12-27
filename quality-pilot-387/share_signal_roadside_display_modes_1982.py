"""Append the exact validated dusk wall/foundation meshes to day and night.
Convert observed dusk wall radiance to a bounded relative albedo; keep source
sign imagery and localized inferred lighting. Independent eye-height actual
Blender renders and geometry checks, no day/night source-photo accuracy claim."""
import bpy,numpy as np,json,sys,time,hashlib
from pathlib import Path
from mathutils import Vector
mode=sys.argv[-1];assert mode in ('day','night')
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
src=O/'signal-dusk-roadside-display-wall-selected-1980.blend'
D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C=Q['C'];s=bpy.context.scene;cam=s.camera
def w(v):return Vector((v[0],-v[2],v[1]))
with bpy.data.libraries.load(str(src),link=False) as (a,b):
 names=[n for n in a.objects if n.startswith('1980 ')];b.objects=names
obs=b.objects;assert len(obs)>15
for ob in obs:s.collection.objects.link(ob)
assert all(o.type=='MESH' for o in obs)
def h(o):
 p=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4')
 f=np.array([j for q in o.data.polygons for j in (*q.vertices,-1)],dtype='<i4')
 return hashlib.sha256(p.tobytes()+f.tobytes()).hexdigest()
hashes={o.name:h(o) for o in obs}
# Replace the emissive dusk wall texture with real relative stone albedo.
# Work in linear RGB; source photograph contains dusk shading, which may
# not be interpreted as measured reflectance. Preserve native alpha.
front=next(m for m in bpy.data.materials if m.name.startswith('1980 direct observed three-view wall'))
n=front.node_tree.nodes;L=front.node_tree.links
t=next(q for q in n if q.type=='TEX_IMAGE');a=t.image
p=np.empty(len(a.pixels),dtype=np.float32);a.pixels.foreach_get(p);p=p.reshape(-1,4)
mask=p[:,3]>.85;assert mask.sum()>50000
lum=p[:,:3]@np.array([.2126,.7152,.0722]);med=float(np.median(lum[mask]))
target=.26;al=np.clip(target*(lum/max(med,.02))**.72,.07,.57)
ch=np.clip(p[:,:3]/np.maximum(lum[:,None],.02),.82,1.18)
p[:,:3]=np.clip(al[:,None]*(.78+.22*ch),.02,.75)
img=bpy.data.images.new('1982 shared inferred relative wall albedo '+mode,width=a.size[0],height=a.size[1],alpha=True,float_buffer=False)
img.colorspace_settings.name='Linear Rec.709';img.pixels.foreach_set(p.ravel());img.pack();t.image=img
bs=n.get('Principled BSDF');out=n.get('Material Output')
old=bs.inputs['Base Color'].links[0].from_socket
mx=n.new('ShaderNodeMixRGB');L.new(t.outputs['Alpha'],mx.inputs[0]);L.new(old,mx.inputs[1]);L.new(t.outputs['Color'],mx.inputs[2]);L.new(mx.outputs[0],bs.inputs['Base Color']);L.new(bs.outputs[0],out.inputs['Surface'])
# Separate observed luminous display and white physical plaque.
for m in bpy.data.materials:
 if not m.name.startswith('1980 '):continue
 if m.name.startswith('1980 actual native logo'):
  n=m.node_tree.nodes;L=m.node_tree.links;t=next(q for q in n if q.type=='TEX_IMAGE');out=next(q for q in n if q.type=='OUTPUT_MATERIAL');b=n.new('ShaderNodeBsdfPrincipled');L.new(t.outputs['Color'],b.inputs['Base Color']);b.inputs['Roughness'].default_value=.53;L.new(t.outputs['Color'],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=.05 if mode=='day' else .20;L.new(b.outputs[0],out.inputs['Surface'])
 elif m.name.startswith('1980 actual native display') or m.name.startswith('1980 actual unobstructed blue'):
  for q in m.node_tree.nodes:
   if q.type=='EMISSION':q.inputs['Strength'].default_value=.48 if mode=='day' else .82
 elif m.name.startswith('1980 inferred inset ice-blue') or m.name.startswith('1980 inferred blue glass'):
  b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Emission Strength'].default_value=.09 if mode=='day' else .28
# Bounded local area source solely to simulate the actual lit sign, not
# measured photometry; no light emitted in the daytime.
lights=[]
if mode=='night':
 N=np.array(D['frontNormal']);p=np.array(S['display']['center'])
 l=bpy.data.lights.new('1982 inferred localized display wash','AREA');l.energy=21.;l.color=(.25,.62,1.0);l.shape='RECTANGLE';l.size=1.0;l.size_y=.38
 ob=bpy.data.objects.new(l.name,l);s.collection.objects.link(ob);ob.location=w(p+N*.14);ob.rotation_euler=w(N).to_track_quat('-Z','Y').to_euler();lights.append(ob)
# Actual model ray intersection checks independently in each mode.
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal'])
def at(u,y,d=0):
 v=p+U*u+N*d;v[1]=y;return v
q=json.load(open(O/'stairwell-display-wall-render-public.json'));f=[]
for a0 in q['groundRayAudit']:
 u=a0['u'];ground=a0['groundHits'][0][0];hit,loc,no,ix,o,ma=s.ray_cast(deps,w(at(u,ground+.13,.25)),-w(N),distance=.7);f.append(o.name if hit else None)
assert all(x=='1980 grounded continuous physical display wall foundation' for x in f)
panels=[]
for key,r in S.items():
 hit,loc,no,ix,o,ma=s.ray_cast(deps,w(np.array(r['center'])+N*.25),-w(N),distance=.7);panels.append(o.name if hit else None)
assert all(x and x.startswith('1980 actual rectified') for x in panels)
# Two actual matching 1.65 m arm's-length walking views, prior and candidate.
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.11;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=26;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
r=[]
for i in [65,67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  hit,p0,normal,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if normal.z>.7 and p0.z<C[i,1]-.25 and 'guard' not in o.name.lower():
   z=float(p0.z);support=o.name;break
  start=p0+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;cam.rotation_euler=(w(np.array(S['logo']['center']))-cam.location).to_track_quat('-Z','Y').to_euler()
 for on in ([False,True] if i==65 else [True]):
  for o in list(obs)+lights:o.hide_render=not on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-display-{mode}-eye{i}-{"candidate" if on else "prior"}-private.png');t0=time.time();bpy.ops.render.render(write_still=True)
  r.append({'walkingStation':i,'variant':'candidate' if on else 'prior','eyeHeightM':1.65,'support':support,'seconds':time.time()-t0})
for o in list(obs)+lights:o.hide_render=False
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
report={'limits':'Actual exact copied dusk structure; modeled lights and inferred lighting-neutral albedo. No independent day or night foreground reference; translated actual walking views only.','mode':mode,'objects':len(obs),'geometryHashes':hashes,'foundationHits':len(f),'panelHits':len(panels),'observedTexels':int(mask.sum()),'sourceLinearMedian':med,'targetLinearReflectance':target,'inferredLocalAreaLightWatts':21 if mode=='night' else 0,'views':r}
(O/f'stairwell-display-shared-{mode}-public.json').write_text(json.dumps(report,indent=2))
bpy.ops.file.pack_all();bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-roadside-display-wall-1982-trial.blend'))
