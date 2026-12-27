"""Train relative night appearance from nearby uncalibrated photos. No absolute photometry.
Test physical mast power and approximate diffuse-only urban bounce while preserving visible sky.
All modes retain exact geometry; fixed camera and render settings for each pair.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-light-test-1831';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
def w(v):return Vector((v[0],-v[2],v[1]))
def eye(xz,heading,up=.65):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,xz
 loc=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=loc+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(loc);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();return loc.tolist()
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=48;s.cycles.adaptive_threshold=.075;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=640;s.render.resolution_y=400;c.data.lens=36*620/1050
# Fixed viewpoints: west view and translated forward promenade view, expected to show actual light pools.
views=[('west',[242.58,581.85],[-1,.32]),('forward',[240.0,582.3],[.57,.82])]
masts=[o for o in s.objects if o.type=='LIGHT' and o.name.startswith('1807 bounded visual mast illumination')];assert len(masts)==3
origin=[o.data.energy for o in masts];report={'limits':'Nearby night photos are not geometrically/exposure registered. Effective scene powers are appearance estimates; diffuse-only urban bounce represents omitted offcamera lighting and does not change visible sky. No absolute lux or physically measured lamp output. Same eye geometry and exposure across tests.','masts':[{'name':o.name,'baseEnergy':o.data.energy,'XYZ':[o.location.x,o.location.z,-o.location.y]}for o in masts],'views':[],'variants':[]}
def render(lab):
 for name,xz,d in views:
  xyz=eye(xz,d);s.render.filepath=str(O/f'{lab}-{name}.png');t=time.time();bpy.ops.render.render(write_still=True);report['views'].append({'variant':lab,'label':name,'cameraXYZ':xyz,'seconds':time.time()-t})
  (O/'night-light-render-public.json').write_text(json.dumps(report,indent=2))
render('baseline')
world=s.world;nodes=world.node_tree.nodes;links=world.node_tree.links;bg=nodes.get('Background');out=nodes.get('World Output');assert bg and out
b2=nodes.new('ShaderNodeBackground');b2.name='1831 inferred diffuse urban bounce';b2.inputs[0].default_value=bg.inputs[0].default_value
if bg.inputs[0].is_linked:links.new(bg.inputs[0].links[0].from_socket,b2.inputs[0])
baseStrength=bg.inputs['Strength'].default_value;lp=nodes.new('ShaderNodeLightPath');mix=nodes.new('ShaderNodeMixShader');mix.name='1831 separate direct sky and diffuse bounce';links.new(lp.outputs['Is Diffuse Ray'],mix.inputs[0]);links.new(bg.outputs[0],mix.inputs[1]);links.new(b2.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],out.inputs['Surface'])
for lab,factor,bounce in [('A',4.0,3.0),('B',8.0,5.0)]:
 for o,v in zip(masts,origin):o.data.energy=v*factor
 b2.inputs['Strength'].default_value=baseStrength*bounce
 report['variants'].append({'name':lab,'mastEnergyMultiplier':factor,'diffuseEnvironmentMultiplier':bounce,'cameraSkyStrengthUnchanged':baseStrength})
 render(lab)
 # Save distinct candidates (same meshes, small exact deltas from synced night if selected).
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-night-light-{lab}-1831.blend'))
(O/'night-light-render-public.json').write_text(json.dumps(report,indent=2))
