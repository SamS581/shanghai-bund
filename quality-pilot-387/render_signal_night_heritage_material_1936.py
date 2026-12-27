"""Night-only heritage treatment: stop dusk photograph from glowing neutral white.
Training nearby amber appearance from four real photos, no reserve color fit.
Approximate local source pose and actual translated walking eye; no geometry changed.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-night-city-lighting-1927';O=J/'signal-night-heritage-material-1936';O.mkdir(exist_ok=True)
S=json.load(open(J/'signal-night-calibrated-1934/night-manual-groundconstrained-public.json'));R=json.load(open(A/'nearby-warm-architecture-color-public.json'));G=json.load(open(A/'north-architecture-material-audit-public.json'));E=json.load(open(A/'night-city-lighting-public.json'))
s=bpy.context.scene;c=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def setup(W,H,fx,spp):
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*fx/ W;c.data.shift_x=c.data.shift_y=0;s.cycles.samples=spp;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False
 s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
rep={'limits':'Night-only bounded trial on actual high-coverage Asia/Club material hit groups. Training amber color from four neighboring sources, not measured absolute flux or building-specific exact fixture survey. Approximate night source camera derived from four hand landmarks and existing ground, one reserved landmark; do not claim exact aligned pixel comparison. Original geometry and prior masts unchanged.','materials':[],'spots':[],'views':[]}
def source_pose(q):
 c.location=w(q['cameraCentreXYZ']);rot=np.asarray(q['worldToCamera']);M=np.array([[1,0,0],[0,0,-1],[0,1,0]])
 c.rotation_euler=Matrix(np.column_stack([M@rot[0],-M@rot[1],-M@rot[2]])).to_euler()
 setup(800,600,q['focalAt1200']*800/1200,24)
def eye_pose():
 q=next(q for q in E['views']if q['label']=='north' and q['candidate']=='baseline');C=np.asarray(q['eyeXYZ']);d=np.asarray(q['direction']);c.location=w(C);c.rotation_euler=(w(C+30*d)-c.location).to_track_quat('-Z','Y').to_euler();setup(960,600,960*620/1050,32)
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'actualSeconds':time.time()-t});(O/'night-heritage-material-public.json').write_text(json.dumps(rep,indent=2))
source=next(q for q in S['poses']if q['role']=='reserve appearance');source_pose(source);render('approx-night-source-baseline')
# Actual building specific visible dusk atlas/roof materials only, derive amber hue,
# not a generic exposure shift or changes to the ground lighting.
names={q['material'] for q in G['grouped']if q['object']=='1651 Asia and Club licensed reference geometry' and any(n['type']=='EMISSION' and n.get('colorLinked') for n in q['nodes'])}
for name in sorted(names):
 m=bpy.data.materials[name];nodes=m.node_tree.nodes;links=m.node_tree.links
 for em in [n for n in nodes if n.type=='EMISSION' and n.inputs['Color'].is_linked]:
  src=em.inputs['Color'].links[0].from_socket
  sat=nodes.new('ShaderNodeMixRGB');sat.name='1936 training appearance warm illumination multiplier';sat.blend_type='MULTIPLY';sat.inputs[0].default_value=1.;sat.inputs[2].default_value=(1.,.455,.105,1.);links.new(src,sat.inputs[1]);links.new(sat.outputs[0],em.inputs['Color'])
  old=float(em.inputs['Strength'].default_value);em.inputs['Strength'].default_value=old*.68
  rep['materials'].append({'name':name,'oldEmissionStrength':old,'newEmissionStrength':float(em.inputs['Strength'].default_value),'linearWarmTint':[1,.455,.105]})
# Physically illuminate geometry with localized upward architectural spots, from inferred
# facade-adjacent positions toward observed wall hit centroid (not along the user's walkway).
col=bpy.data.collections.new('1936 optional modeled night heritage facade floodlights');s.collection.children.link(col)
for j,q in enumerate([q for q in G['grouped'] if q['object']=='1651 Asia and Club licensed reference geometry' and q['count']>18 and q['material'] in names]):
 X=np.asarray(q['medianXYZ']); toward=np.array([242.3-X[0],586.7-X[2]]);toward/=np.linalg.norm(toward)
 p=[float(X[0]+7*toward[0]),-1.2,float(X[2]+7*toward[1])];target=[float(X[0]),float(X[1]),float(X[2])]
 l=bpy.data.lights.new(f'1936 inferred amber architecture wash {j}','SPOT');l.energy=5500;l.color=(1,.56,.18);l.spot_size=np.radians(55);l.spot_blend=.82;l.shadow_soft_size=.6
 ob=bpy.data.objects.new(l.name,l);col.objects.link(ob);ob.location=w(p);ob.rotation_euler=(w(target)-ob.location).to_track_quat('-Z','Y').to_euler()
 rep['spots'].append({'name':ob.name,'sourceXYZ':p,'targetXYZ':target,'estimatedPowerW':l.energy})
assert len(rep['materials'])>=3 and len(rep['spots'])>=3
bpy.context.view_layer.update();render('approx-night-source-candidate');eye_pose();render('walking-north-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-heritage-material-trial-1936.blend'))
