"""Replace patchy baked paving with coherent physical stripes; add triangulated visual lamp mast."""
import bpy,numpy as np,json,time,shutil
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-stone-parapet-1767';C=J/'signal-south-parapet-views-1769';WIDE=J/'signal-south-roadside-wide-1762';P=J/'signal-south-stone-parapet-render-1771';O=J/'signal-south-parapet-physical-1774';O.mkdir(exist_ok=True)
F=json.load(open(D/'parapet-lamp-fit-public.json'));cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(WIDE/'foliage-camera-public.json'))['views'] if q['row']in [69,70]});s=bpy.context.scene;c=s.camera;res=[70,72];crop=[200,470,1050,800]
rep={'limits':'Same measured wall/deck geometry as trial 1771. Removes patchy source radiance from deck and renders physically coherent joints and two training-derived stripe bands. Stripe width/reflectance approximate; source-derived centers conditional. Lamp axis/top/base triangulated, visual mesh not fixture engineering. No navigation change.','localReserves':res,'cropXYXY':crop,'actualViews':[],'stripeFit':[{'uIntercept':.64125886,'uSlopeAcross':-.10734106,'widthU':.075,'supportedRows':36},{'uIntercept':.7398558,'uSlopeAcross':.05082762,'widthU':.05,'supportedRows':135}]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();WW,HH=q['W'],q['H'];c.data.lens=36*q['F']/WW;s.render.resolution_x=WW;s.render.resolution_y=HH;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/WW;s.render.border_max_x=x1/WW;s.render.border_min_y=(HH-y1)/HH;s.render.border_max_y=(HH-y0)/HH
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-tt});(O/'parapet-physical-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 shutil.copyfile(P/(str(i)+'-baseline.png'),O/(str(i)+'-baseline.png'));shutil.copyfile(P/(str(i)+'-candidate.png'),O/(str(i)+'-atlas-trial.png'))
# Replace only the emission-mixed floor shader, keep all floor/wall geometry.
m=bpy.data.materials['1771 neutral physical stone slab fallback'];nd=m.node_tree.nodes;lk=m.node_tree.links;b=next(x for x in nd if x.type=='BSDF_PRINCIPLED');out=next(x for x in nd if x.type=='OUTPUT_MATERIAL');lk.new(b.outputs[0],out.inputs['Surface']);grout=next(x for x in nd if x.type=='MIX_RGB')
uv=nd.new('ShaderNodeTexCoord');sep=nd.new('ShaderNodeSeparateXYZ');lk.new(uv.outputs['UV'],sep.inputs[0])
def math(op,a=None,b=None):
 n=nd.new('ShaderNodeMath');n.operation=op
 for k,val in enumerate([a,b]):
  if val is None:continue
  if isinstance(val,(int,float)):n.inputs[k].default_value=val
  else:lk.new(val,n.inputs[k])
 return n.outputs[0]
vv=math('SUBTRACT',1.,sep.outputs['Y']);bands=[]
for q in rep['stripeFit']:
 center=math('ADD',q['uIntercept'],math('MULTIPLY',vv,q['uSlopeAcross']));diff=math('ABSOLUTE',math('SUBTRACT',sep.outputs['X'],center));bands.append(math('LESS_THAN',diff,q['widthU']/2))
mix=nd.new('ShaderNodeMixRGB');lk.new(math('MAXIMUM',*bands),mix.inputs[0]);mix.inputs[1].default_value=(.34,.34,.335,1);mix.inputs[2].default_value=(.18,.195,.195,1);lk.new(mix.outputs[0],grout.inputs[1]);grout.inputs[2].default_value=(.17,.177,.18,1)
# Physical approximate lamp mast, no electrical control. Source triangulation and exact cap position.
base=np.array(F['features']['base']['worldXYZ']);head=np.array(F['features']['light_center']['worldXYZ']);top=np.array(F['features']['top']['worldXYZ'])
assert np.linalg.norm(base[[0,2]]-top[[0,2]])<.01
V=[];faces=[];M=[]
def box(x,y,z,dx,dy,dz,mi):
 o=np.array([x-dx/2,y,z-dz/2]);off=len(V);v=[o+[dx*i,dy*j,dz*k] for k in [0,1]for j in [0,1]for i in [0,1]];V.extend(v)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:faces.append([off+i for i in q]);M.append(mi)
def mat(name,rgb,rough,metal=0,em=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em:b.inputs['Emission Color'].default_value=(*rgb,1);b.inputs['Emission Strength'].default_value=em
 return m
x,z=base[[0,2]];box(x,base[1]-.06,z,.38,.09,.34,0);box(x,base[1],z,.15,head[1]-.14-base[1],.15,0);box(x,head[1]-.16,z,.18,.35,.18,1);box(x,head[1]+.19,z,.154,top[1]-head[1]-.19,.154,0);box(x,top[1]-.04,z,.175,.045,.18,0)
# small pale panel and darker trim on physical shaft observed in photo
box(x+.082,base[1]+.46,z,.012,.50,.082,2);box(x,head[1]-.185,z,.192,.025,.192,0);box(x,head[1]+.19,z,.192,.025,.192,0)
me=bpy.data.meshes.new('1774 source-aligned visual rectangular lamp mast');me.from_pydata([tuple(w(v))for v in V],[],faces);me.update();mats=[mat('1774 gray matte lamp finish',[.23,.245,.245],.58,.35),mat('1774 softly emitting rectangular diffuser',[.86,.88,.70],.39,.0,2.4),mat('1774 lower pale visual label',[.48,.48,.44],.65)]
for m in mats:me.materials.append(m)
for q,i in zip(me.polygons,M):q.material_index=i
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['lampHeightM']=F['heightM'];rep['lampReserveResidualPx']=[F['features'][k]['reserveResidualPx']for k in ['base','light_center','top']]
for i in res:look(i);render(str(i)+'-candidate')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=695;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-physical-parapet-1774.blend'))
