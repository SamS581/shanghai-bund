"""Calibrate the physically shaded window colors from TRAINING crops only.
Candidate 1911 is experimental; no reserve-guided material tuning or selection.
"""
import bpy,numpy as np,json,time
from PIL import Image
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';T=J/'signal-south-historic-body-atlas-1908';O=J/'signal-south-historic-glass-fit-1913';O.mkdir(exist_ok=True);R=json.load(open(T/'body-atlas-public.json'));P=np.asarray(R['centreXZ']);t=np.asarray(R['alongXZ']);n=np.asarray(R['facingXZ']);u0,u1,y0,y1=R['uvBounds'];centres=[u0+(u1-u0)*x/R['atlasWH'][0]for x in [46,112,179,245,313,380]];cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};s=bpy.context.scene;c=s.camera
crop=(800,170,1100,350);rows=[73,75,77];s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def w(p):return Vector((p[0],-p[2],p[1]))
def proj(i,X):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.array([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z])
def look(i):
 q=cams[i];assert q['role']=='training';c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(i,label):
 look(i);s.render.filepath=str(O/f'{i}-{label}.png');bpy.ops.render.render(write_still=True)
for i in rows:
 if not (O/f'{i}-baseline.png').exists():render(i,'baseline')
names=['1909 upper dark reflective window','1909 cool green reflective lower glazing'];mats=[bpy.data.materials[name].node_tree.nodes.get('Principled BSDF')for name in names]
# Sample actual rendered window facets and source corresponding projected position, excluding foliage, saturated lamps and weakly matching locations.
# Source colors may include view-dependent reflection; estimate low/high window diffuse proxy only, no emission.
data={x:[]for x in names};dg=bpy.context.evaluated_depsgraph_get()
for i in rows:
 source=np.asarray(Image.open(A/f'{i}-source-private.png').crop(crop).convert('RGB'),np.float32)/255;render0=np.asarray(Image.open(O/f'{i}-baseline.png').convert('RGB'),np.float32)/255;q=cams[i];C=np.array(q['C']);Cw=w(C)
 for u in centres:
  for du in [-.9,.35,.9]:
   for y,key in [(27.1,names[0]),(27.6,names[0]),(24.7,names[1]),(23.6,names[1])]:
    X=np.array([P[0]+t[0]*(u+du)+n[0]*.164,y,P[1]+t[1]*(u+du)+n[1]*.164]);Xw=w(X);d=Xw-Cw;hit,loc,no,face,ob,mat=s.ray_cast(dg,Cw,d.normalized(),distance=d.length+.75)
    if not hit or not ob.name.startswith('1909 native photo-constrained'):continue
    if not 0<=face<len(ob.data.polygons):continue
    if ob.data.materials[ob.data.polygons[face].material_index].name!=key:continue
    x,y0px=proj(i,X)-[crop[0],crop[1]];x,y0px=round(x),round(y0px)
    if not(2<x<source.shape[1]-2 and 2<y0px<source.shape[0]-2):continue
    src=np.median(source[y0px-1:y0px+2,x-1:x+2],axis=(0,1));cur=np.median(render0[y0px-1:y0px+2,x-1:x+2],axis=(0,1));r,g,b=src;lum=src.mean()
    if lum<.1 or lum>.92 or (g>r*.98 and g>b*1.2 and lum<.6) or max(src)-min(src)>.30 or cur.mean()<.035:continue
    data[key].append({'row':i,'source':src.tolist(),'render':cur.tolist()})
rep={}
for key,bs in zip(names,mats):
 d=data[key]
 if len(d)<8:rep[key]={'samples':len(d),'status':'insufficient; no change'};continue
 src=np.median([q['source']for q in d],axis=0);cur=np.median([q['render']for q in d],axis=0);base=np.array(bs.inputs['Base Color'].default_value[:3]);ratio=np.clip((src/(cur+.025))**1.6,.60,4.)
 # Conservative non-emissive color adjustment, no tuning using reserve pixels.
 revised=np.clip(base*ratio,.025,.75);bs.inputs['Base Color'].default_value=(*revised,1);rep[key]={'samples':len(d),'sourceMedian':src.tolist(),'baselineMedian':cur.tolist(),'oldBase':base.tolist(),'newBase':revised.tolist(),'ratio':ratio.tolist()}
(O/'glass-fit-public.json').write_text(json.dumps({'limits':'Actual training-only projected window facet samples and physical shader color adjustment. Source reflections view-dependent, no emissive photo. No independent release until actual reserves tested.','results':rep},indent=2));print(rep,flush=True)
for i in rows:render(i,'candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-historic-glass-1913.blend'))

