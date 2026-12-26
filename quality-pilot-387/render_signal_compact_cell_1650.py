"""Standalone west-bank plaza component, no giant scene dependency.
World coordinates preserved. Diagnostic views isolate the reconstructed
pavement, stairs, trees and benches; surrounding city not yet loaded.
Not a final walking view or independent photometric comparison."""
import bpy,numpy as np,json,math,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-compact-cell-actual-1650';O.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def m0(name,rgb,roughness,metallic=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=roughness;b.inputs['Metallic'].default_value=metallic;return m
D8=J/'signal-plaza-paving-bands-candidate';D9=J/'signal-seating-groups-candidate';D10=J/'signal-paving-preserved-atlas-1646';G=J/'signal-local-grade-candidate'
q=json.load(open(D8/'continuous-plaza-geometry-v1-public.json'));a=np.load(D8/'continuous-plaza-geometry-v1-private.npz');V=a['V'];F=a['F'];M=a['M'];U=a['UV'];ST0=a['ST']
src=(p/'render_signal_paving_bands_1637.py').read_text()
block=src[src.index('mats=[];atlas='):src.index('bpy.context.view_layer.update();dg=')].replace("D8/'plaza-observed-dusk-private.png'","D10/'plaza-observed-reused-old-private.png'")
exec(compile(block,'isolated-ground','exec'))
src=(p/'render_signal_local_grade_1622.py').read_text()
exec(compile(src[src.index('def load_fixture('):src.index('g,ng=load_fixture')],'isolated-fixture','exec'))
gr,ng=load_fixture(G,'local-grade-geometry-v1','1650 bounded measured lower plaza')
st,ns=load_fixture(G,'upper-stair-visible-geometry-v1','1650 measured upper stair nosings')
tr,nt=load_fixture(D9,'five-young-tree-groups-geometry-v1','1650 five tree groups')
be,nb=load_fixture(D9,'four-located-seating-groups-geometry-v1','1650 four seating groups')
for m in tr.data.materials:m.use_backface_culling=False
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();samples=[]
for n,r in json.load(open(D9/'five-young-tree-groups-geometry-v1-public.json'))['groups'].items():
 a0=np.array(r['renderGroundRootXYZ']);a0[0]+=.55
 h,pt,no,i,b,_=s.ray_cast(dg,world(a0+[0,.45,0]),Vector((0,0,-1)),distance=.85)
 samples.append({'tree':n,'hit':b.name if h else None,'heightDeltaM':float(pt.z-a0[1])if h else None})
camd=bpy.data.cameras.new('1650 component camera');cam=bpy.data.objects.new(camd.name,camd);s.collection.objects.link(cam);s.camera=cam;camd.lens=27;camd.clip_end=300
# Explicitly diagnostic source-adjacent eye heights, not certified walk route.
views=[([195,-4.68,531],[177,-4.5,532]),([195,-4.68,542],[177,-4.5,543])]
s.world=bpy.data.worlds.new('neutral diagnostic sky');s.world.use_nodes=True;b=s.world.node_tree.nodes.get('Background');b.inputs[0].default_value=(.65,.73,.9,1);b.inputs[1].default_value=.55
ld=bpy.data.lights.new('soft physical daylight','SUN');ld.energy=2;ld.angle=.15;lo=bpy.data.objects.new(ld.name,ld);s.collection.objects.link(lo);lo.rotation_euler=(.5,-.45,-.7)
s.render.engine='CYCLES';s.cycles.samples=16;s.cycles.adaptive_threshold=.1;s.cycles.use_denoising=False;s.cycles.max_bounces=5;s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.view_settings.view_transform='AgX'
rep={'components':{'paving':len(F),'measuredLocalGrade':ng,'stair':ns,'trees':nt,'seating':nb},'floorRays':samples,'views':[],'limits':'isolated component, no full surrounding city or route, source root/grade discrepancies remain; diagnostic light not calibrated day/night'}
for k,(c,t) in enumerate(views):
 cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'component-view-{k}.png');start=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'camera':c,'target':t,'seconds':time.time()-start})
 (O/'compact-cell-public.json').write_text(json.dumps(rep,indent=2))
# Save light-weight editable module with source textures packed, not a full world.
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-cell-1650.blend'))
