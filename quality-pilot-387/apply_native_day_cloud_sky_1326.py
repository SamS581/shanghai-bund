"""World-aligned cloud-detail map from actual train sky rays, with
fixed low-frequency prior color blend. Camera-only DAY trial: retain
existing global illumination/physical water reflection until actual
appearance benchmark verifies sky orientation and texture. Other modes
unchanged. No camera-facing panorama billboard."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/native-day-sky-1324';s=bpy.context.scene;n=s.world.node_tree.nodes;l=s.world.node_tree.links;cam=n['Camera sky radiance'];primary=next(x for x in n if x.type=='TEX_ENVIRONMENT' and not x.name.startswith('766 secondary'));assert cam.inputs['Color'].is_linked
prior=cam.inputs['Color'].links[0].from_socket;env=n.new('ShaderNodeTexEnvironment');env.name='1326 observed native day cloud detail';env.image=bpy.data.images.load(str(p/'native-cloud-detail-1325.png'),check_existing=True);env.projection=primary.projection;env.interpolation=primary.interpolation
if primary.inputs['Vector'].is_linked:l.new(primary.inputs['Vector'].links[0].from_socket,env.inputs['Vector'])
else:env.inputs['Vector'].default_value=primary.inputs['Vector'].default_value
mix=n.new('ShaderNodeMixRGB');mix.name='1326 camera sky detail only';mix.inputs[0].default_value=0;l.new(prior,mix.inputs[1]);l.new(env.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],cam.inputs['Color'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);mix.inputs[0].default_value=float(m=='day' and os.getenv('BUND_CLOUD_DETAIL','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1326-public.json').write_text(json.dumps({'skyImage':'native-cloud-detail-1325.png','nativeResolution':[3072,1536],'cameraOnly':True,'originalPhysicalLightingRetained':True,'mode':'day only','limits':'World angular observed cloud detail. The map-level reserve improved but actual renderer test required. Lighting/reflection consistency separately tested before final adoption.'},indent=2));print('1326 fixed native cloud detail candidate',flush=True)
