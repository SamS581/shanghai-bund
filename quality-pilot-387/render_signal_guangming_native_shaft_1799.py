"""Try sharp direct-native shaft texture in the already validated physical model."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-guangming-1768';A=J/'signal-guangming-native-shaft-1798';O=J/'signal-guangming-native-render-1799';O.mkdir(exist_ok=True);data=json.load(open(A/'native-shaft-public.json'));s=bpy.context.scene;c=s.camera;cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};crop=[390,100,710,755];res=[62,69,70]
rep={'limits':'Replace only three fixed shaft appearance images using direct native spherical sampling. Geometry and crown surfaces unchanged; exact previous CP895 renders available for independent comparison. No reserve color or navigation changes.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
for item in data['faces']:
 i=item['edge'][0];o=bpy.data.objects['1788 fixed corroborated shaft appearance '+str(i)];m=o.data.materials[0];n=[q for q in m.node_tree.nodes if q.type=='TEX_IMAGE'];assert len(n)==1;im=bpy.data.images.load(str(A/item['texturePrivateFile']));im.pack();n[0].image=im
rep['supportedTexels']=sum(q['supportedTexels']for q in data['faces'])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'native-shaft-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(str(i)+'-native')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=818;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-native-shaft-1799.blend'))
