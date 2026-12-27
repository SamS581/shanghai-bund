"""Recover source-supported lighter distant curtain wall without shifting tower geometry.
Dusk training five separate source crops; day uses prior licensed overcast visual study.
Source exposure/haze confounds intrinsic albedo; bounded physical material candidate only.
"""
import bpy,json,numpy as np,sys,time,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-reintegrated-context-1941';mode=sys.argv[-1];assert mode in ('day','dusk')
S=bpy.context.scene;c=S.camera;tower=bpy.data.objects['solid north context 442978949'];m=tower.data.materials[0];assert m.name.startswith('1941 Magnolia fixed physical curtain wall')
n=m.node_tree.nodes;b=n.get('Principled BSDF');mix=b.inputs['Base Color'].links[0].from_node;assert mix.type=='MIX_RGB';geom=np.array([tuple(v.co)for v in tower.data.vertices]);before=hashlib.sha256(geom.astype('<f4').tobytes()).hexdigest()
d=json.load(open(O/'magnolia-dusk-training-color-public.json'))
base=np.asarray(d['linearApprox'])if mode=='dusk'else np.asarray([.149,.195,.218]) # 1155 actual overcast observation converted to linear.
low=np.clip(base*.88,0,1);high=np.clip(base*1.35,0,1)
mix.inputs[1].default_value=(*low,1);mix.inputs[2].default_value=(*high,1);b.inputs['Roughness'].default_value=.40;b.inputs['Metallic'].default_value=.14
# Small uniform distant airlight approximation at dusk, not an image projection
# or a duplicate emissive facade. Day no artificial emission.
if mode=='dusk':b.inputs['Emission Color'].default_value=(*base,1);b.inputs['Emission Strength'].default_value=.08
else:b.inputs['Emission Strength'].default_value=0.
assert before==hashlib.sha256(np.array([tuple(v.co)for v in tower.data.vertices],dtype='<f4').tobytes()).hexdigest()
S.render.resolution_percentage=100;S.render.use_border=S.render.use_crop_to_border=False;S.render.use_simplify=True;S.cycles.texture_limit_render='1024';S.cycles.samples=24;S.cycles.adaptive_threshold=.12;S.cycles.use_denoising=False
def w(p):return Vector((p[0],-p[2],p[1]))
if mode=='dusk':
 q=json.load(open(O/'north-context-reserve57-public.json'));c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();S.render.resolution_x=q['W'];S.render.resolution_y=q['H'];c.data.lens=36*q['F']/q['W']
else:
 # Same actual north walking position as integrated day candidate.
 S.render.resolution_x=960;S.render.resolution_y=600;c.data.lens=36*620/1050
S.render.filepath=str(O/f'{mode}-magnolia-refined.png');now=time.time();bpy.ops.render.render(write_still=True)
rep={'mode':mode,'limits':'Source-derived estimated diffuse color, not calibrated glass albedo. Material only, no geometry movement. Dusk tiny airlight proxy; actual camera render validation needed.','estimatedBaseColorLinear':base.tolist(),'roughness':.4,'metallic':.14,'sameGeometryHash':before,'seconds':time.time()-now}
(O/f'{mode}-magnolia-material-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-restored-context-magnolia-refined-1944.blend'))
