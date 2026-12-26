"""Camera-visible world environment trial. Keep original diffuse lighting
and glossy sky nodes unchanged, blend only broad camera sky in night mode.
Same world-fixed angular gradient for all camera translations/headings.
This isolates exposure appearance rather than changing PBR lighting."""
from pathlib import Path
import bpy,json
p=Path.cwd()/'quality-pilot-387';d=p/'modern-west-night-1187';s=bpy.context.scene;n=s.world.node_tree.nodes;l=s.world.node_tree.links
cam=n['Camera sky radiance'];primary=next(x for x in n if x.type=='TEX_ENVIRONMENT' and not x.name.startswith('766 secondary'))
before=cam.inputs['Color'].links[0].from_socket
env=n.new('ShaderNodeTexEnvironment');env.name='1194 broad modern west haze';env.image=bpy.data.images.load(str(d/'night-sky-west-1194.png'),check_existing=True);env.projection=primary.projection;env.interpolation=primary.interpolation
if primary.inputs['Vector'].is_linked:l.new(primary.inputs['Vector'].links[0].from_socket,env.inputs['Vector'])
else:env.inputs['Vector'].default_value=primary.inputs['Vector'].default_value
mix=n.new('ShaderNodeMixRGB');mix.name='1194 camera sky only';mix.blend_type='MIX';mix.inputs[0].default_value=0;l.new(before,mix.inputs[1]);l.new(env.outputs['Color'],mix.inputs[2]);l.new(mix.outputs['Color'],cam.inputs['Color'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);mix.inputs[0].default_value=float(m=='night')
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'night-sky-1194-scene-public.json').write_text(json.dumps({'cameraSkyOnly':True,'diffuseLightingUnchanged':True,'glossSkyUnchanged':True,'nightOnly':True,'limits':'Isolated appearance/exposure test; lighting and reflection consistency requires further real-scene tests before adoption.'},indent=2));print('1194 camera-only night haze configured',flush=True)
