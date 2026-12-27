"""Suppress artificial warm water emission; retain physical Fresnel and existing ripples.
Training-only neutral river appearance suggests current peach emission too bright/red.
Test independent local source57 and actual eye, no geometry changes.
"""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-reintegrated-context-1941';O=J/'signal-north-water-1951';O.mkdir(exist_ok=True);Q=json.load(open(A/'north-context-reserve57-public.json'));s=bpy.context.scene;c=s.camera
m=bpy.data.materials['1689 physical Huangpu satin-ripple'];n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');old={'base':list(b.inputs['Base Color'].default_value),'roughness':float(b.inputs['Roughness'].default_value),'emissionColor':list(b.inputs['Emission Color'].default_value),'emissionLinked':b.inputs['Emission Strength'].is_linked,'ior':float(b.inputs['IOR'].default_value)}
assert b.inputs['Emission Strength'].is_linked
n['Math'].inputs[1].default_value=.155
b.inputs['Emission Color'].default_value=(.47,.435,.414,1);b.inputs['Base Color'].default_value=(.045,.061,.065,1);b.inputs['Roughness'].default_value=.13
# Existing wind/capillary/broad normal chain was disconnected by the later satin normal override.
# Reconnect at the first satin normal; moderate strengths to retain plausible gentle wave crests.
n['1670 wind wave normal'].inputs['Strength'].default_value=.30
n['1670 capillary ripple normal'].inputs['Strength'].default_value=.40
n['Bump'].inputs['Strength'].default_value=.28
l.new(n['Bump'].outputs['Normal'],n['Bump.001'].inputs['Normal'])
# All wave normal nodes and actual water geometry remain untouched; turbid diffuse
# scatter represented by muted gray-blue water color, physical index retained.
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def w(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':name,'actualSeconds':time.time()-t});(O/'water-physical-trial-public.json').write_text(json.dumps(rep,indent=2))
rep={'limits':'Source-training color suggests a weaker neutral unresolved reflected-light proxy, not zero. Existing physically dimensioned wind/capillary chain reconnected and moderated; geometry and IOR unchanged. Approximation, not a physical scattering measurement. No reserve fit.','old':old,'newBaseColor':[.045,.061,.065],'newRoughness':.13,'emissionScale':.155,'emissionColor':[.47,.435,.414],'reconnectedWindNormal':True,'views':[]}
c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-balanced-water')
# actual river-facing translated eye near north raised path
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];xz=np.array([192.,504.]);iv=ob.matrix_world.inverted();ok,p,no,ix=ob.ray_cast(iv@w([xz[0],10,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;C=np.array([xz[0],float((ob.matrix_world@p).z)+1.65,xz[1]]);target=C+np.array([.82*25,.2,-.57*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;render('eye-river')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-balanced-water-1951.blend'))
