"""Actual 118F architectural fixture and material comparison on the
source-informed single-skin gallery and geographically corrected
elevated city. Candidate only, no asserted public route/elevator plan."""
import bpy,bmesh,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_twin_roofs_1619.py').read_text()
exec(compile(src.split("if 'geographic' in keys:rendercase('geographic')")[0].replace('actual-1619','actual-1632-setup'),'twin_geographic_setup','exec'))
J=p/'journey-expansion-1493';D7=J/'shanghai-118f-fixture-materials-candidate';O=D7/'actual-1632';O.mkdir(exist_ok=True)
fc=json.load(open(D7/'fixture-cameras-public.json'));ca=next(x for x in fc if x['name']=='fixture-wide-panel40');C3=np.array(ca['cameraWorldXYZ']);fw3=np.array(ca['forwardWorld'])
cam=s.camera;cam.location=world(C3);cam.rotation_euler=world(fw3).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36/(2*math.tan(math.radians(ca['horizontalFovDeg'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000
# All direct-view atmosphere group nodes use the current camera.
for mt in bpy.data.materials:
 if mt.use_nodes:
  for node in mt.node_tree.nodes:
   if node.type=='GROUP' and node.node_tree==grp:node.inputs['Camera Position'].default_value=cam.location
s.cycles.samples=16;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075;rows2=[]
def renderfixture(k):
 s.render.filepath=str(O/(k+'.png'));t=time.time();bpy.ops.render.render(write_still=True);r={'case':k,'actualRender':True,'cameraWorldXYZ':C3.tolist(),'seconds':time.time()-t};rows2.append(r);(O/'actual-renders-public.json').write_text(json.dumps(rows2,indent=2));print(r,flush=True)
if 'fixture-before' in sys.argv or '--'not in sys.argv:renderfixture('fixture-before')
# Only original ceiling/proxy recess and binocular material groups
# 7,8,9 removed. Floor, glazing and other structural geometry preserved.
old=bpy.data.objects.get('1609 actual 118F single-skin candidate');bm=bmesh.new();bm.from_mesh(old.data);rm=[f for f in bm.faces if f.material_index in [7,8,9]];cnt=len(rm);bmesh.ops.delete(bm,geom=rm,context='FACES');bm.to_mesh(old.data);bm.free();old.data.update()
matdesc=json.load(open(D7/'materials-public.json'));mats=[]
def tex(n,l,key,name,cs):
 im=bpy.data.images.load(str(D7/name),check_existing=True);im.colorspace_settings.name=cs;t=n.new('ShaderNodeTexImage');t.image=im;t.extension='REPEAT';return t
for i in range(9):
 q=matdesc[str(i)];m=basic('1632 '+q['name'],q.get('baseColorLinear',[.35,.35,.35]),q.get('roughness',.5)if isinstance(q.get('roughness',.5),(int,float))else .5,q.get('metallic',0));n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');uv=n.new('ShaderNodeTexCoord')
 if q.get('albedo'):
  t=tex(n,l,'albedo',q['albedo'],'sRGB');l.new(uv.outputs['UV'],t.inputs[0]);l.new(t.outputs['Color'],b.inputs['Base Color'])
  if q.get('emissionStrength'):l.new(t.outputs['Color'],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=q['emissionStrength']
 if q.get('rough') and isinstance(q['rough'],str):
  t=tex(n,l,'rough',q['rough'],'Non-Color');l.new(uv.outputs['UV'],t.inputs[0]);l.new(t.outputs['Color'],b.inputs['Roughness'])
 if q.get('metal') and isinstance(q['metal'],str):
  t=tex(n,l,'metal',q['metal'],'Non-Color');l.new(uv.outputs['UV'],t.inputs[0]);l.new(t.outputs['Color'],b.inputs['Metallic'])
 if q.get('normal'):
  t=tex(n,l,'normal',q['normal'],'Non-Color');l.new(uv.outputs['UV'],t.inputs[0]);nm=n.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.65;nm.uv_map='1632 supplied vertex UV';l.new(t.outputs['Color'],nm.inputs['Color']);l.new(nm.outputs['Normal'],b.inputs['Normal'])
 if q.get('ior'):b.inputs['IOR'].default_value=q['ior']
 m.cycles.emission_sampling='NONE';mats.append(m)
A1=np.load(D7/'gallery-fixture-mesh.npz');V1=A1['vertices'];F1=A1['triangles'];M1=A1['material_ids'];U1=A1['vertex_uv'];ob=mesh('1632 physical gallery fixture materials',V1,F1,M1,mats);uv=ob.data.uv_layers.new(name='1632 supplied vertex UV');uv.data.foreach_set('uv',U1[F1].astype('f4').ravel())
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Recheck actual four tower targets through glazing from same validated
# camera C2, without moving that established camera.
v=json.load(open(J/'shanghai-twin-upper-roofs-candidate/twin-upper-roofs-public.json'))['variants']['geographic']
targets={'jin-tip':[v['jin']['centerXZ'][0],v['jin']['topWorldY'],v['jin']['centerXZ'][1]],'jin-crown':[v['jin']['centerXZ'][0],v['jin']['crown369_6WorldY'],v['jin']['centerXZ'][1]],'swfc-crest':[v['swfc']['centerXZ'][0],v['swfc']['topWorldY'],v['swfc']['centerXZ'][1]],'swfc-97roof':[v['swfc']['centerXZ'][0],v['swfc']['lowerBridgeRoofMaxWorldY'],v['swfc']['centerXZ'][1]]}
# v is geographic report object from twin setup if still present, fixed
# via explicit lookup below for robust script use.
r={'oldFixtureTrianglesRemoved':cnt,'newFixtureTriangles':len(F1),'actualFourTowerTargetRays':{k:through(t)for k,t in targets.items()},'camera':ca,'limits':'Original procedural PBR material textures, reference-informed dimensions and locations, not exact surveyed current gallery or actual 118F elevator connection.'};(O/'fixture-integration-audit-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
# Bounded CPU preview: cap GPU/CPU texture working sets after two prior OOMs.
# Retain original native textures on disk; this is not the quality target.
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.samples=16;s.cycles.use_denoising=False
r['boundedPreviewTextureLimit']=1024;(O/'fixture-integration-audit-public.json').write_text(json.dumps(r,indent=2))
if 'fixture-after'in sys.argv or '--'not in sys.argv:renderfixture('fixture-after')
