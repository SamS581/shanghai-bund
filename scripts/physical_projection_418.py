"""Expanded physical city: 16-bit exact authored mesh visibility with stable
multiview east photography, native west context projection, independent
height-corrected mapped city and optional registered native landmark textures.
No view-facing planes and no camera-driven source swaps."""
import bpy,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387'
# Reuse tested shader group functions, replacing the previous 8-bit identity
# decode with a separate 16-bit texture. No other source weight changes.
s=(p/'physical_projection_404.py').read_text();a=s.index('def scalar');b=s.index('groups={mode:');funcs=s[a:b]
old="ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID"
new="idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID"
assert old in funcs;funcs=funcs.replace(old,new);exec(compile(funcs,'16bit_visibility_shader','exec'))
E=p/'physical-sources-413-east';W=p/'physical-sources-406-west';ecfg=json.load(open(p/'far-measurement-gate-415/manifest.json'))['sources'];wcfg=json.load(open(p/'measurement-gates-411/west-manifest.json'))['sources'];evis=json.load(open(E/'visibility-report.json'));wvis=json.load(open(W/'visibility-report.json'));groups={mode:make_group(mode,[q for q in ecfg if q['mode']==mode]) for mode in ('dusk','day','night')};groups['west-dusk']=make_group('west-dusk',wcfg)
# Restore any raw rejected façade overlay in the inherited physical scene.
for mat in bpy.data.materials:
 if not mat.name.startswith('landmark ') or not mat.use_nodes:continue
 n=mat.node_tree.nodes;l=mat.node_tree.links;output=next((q for q in n if q.type=='OUTPUT_MATERIAL'),None)
 if output and output.inputs['Surface'].is_linked:
  mo=output.inputs['Surface'].links[0].from_node
  if mo.type=='MIX_SHADER' and mo.inputs[2].is_linked and mo.inputs[2].links[0].from_node.type=='EMISSION' and mo.inputs[1].is_linked:l.new(mo.inputs[1].links[0].from_socket,output.inputs['Surface'])
# Two validated historic photograph pairs registered to their native atlas.
westreg=json.load(open(p/'registered-west-401/report.json'))['results'];westweights=[]
for r in westreg:
 if not r['accepted']:continue
 key=f"landmark {r['id']} part {r['part']}";ma=bpy.data.materials.get(key)
 if not ma:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;output=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=output.inputs['Surface'].links[0].from_socket;uv=n.new('ShaderNodeUVMap');uv.uv_map='UVMap';im=image(n,p/'registered-west-401'/f"{r['id']}-{r['part']}-registered.png",uv.outputs[0]);em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.94;l.new(im.outputs['Color'],em.inputs[0]);val=n.new('ShaderNodeValue');val.outputs[0].default_value=.65;westweights.append(val);w=scalar(n,l,'MULTIPLY',im.outputs['Alpha'],val.outputs[0]);m=n.new('ShaderNodeMixShader');l.new(w,m.inputs[0]);l.new(old,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],output.inputs['Surface'])
# Explicit geometry identity. Each west building group shares an ID with
# its facade relief; east mapped object IDs are independently assigned.
east=[];west=[]
for name,i in evis['objectNames'].items():
 o=bpy.data.objects.get(name);assert o is not None,name;o.pass_index=i;east.append(o)
for name,i in wvis['objectNames'].items():
 o=bpy.data.objects.get(name);assert o is not None,name;o.pass_index=i
 if o.name.startswith('solid building '):west.append(o)
oldmats={o.name:list(o.data.materials) for o in east+west};modeMats={}
def fallback_windows(n,l,bs):
 uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0]);u=scalar(n,l,'FRACT',sep.outputs[0]);v=scalar(n,l,'FRACT',sep.outputs[1]);u0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',u,.18),scalar(n,l,'LESS_THAN',u,.82));v0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',v,.20),scalar(n,l,'LESS_THAN',v,.80));win=scalar(n,l,'MULTIPLY',u0,v0);noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=.7;l.new(uv.outputs['Object'],noise.inputs['Vector']);random=scalar(n,l,'GREATER_THAN',noise.outputs['Fac'],.54);strength=scalar(n,l,'MULTIPLY',scalar(n,l,'MULTIPLY',win,random),.8);bs.inputs['Emission Color'].default_value=(.7,.52,.25,1);l.new(strength,bs.inputs['Emission Strength'])
def make_materials(bank,mode,objs,group):
 copies={};baseDir=E if bank=='east' else W;tintMode=mode if bank=='east' else 'dusk';tintFile=baseDir/(tintMode+'-building-tint.png');sz=json.load(open(baseDir/'encoded-visibility-report.json'))['tintTextureWidth']
 for obj in objs:
  for mat in oldmats[obj.name]:
   if mat is None or not mat.use_nodes or mat.name in copies:continue
   ma=mat.copy();ma.name=f'407 {bank} {mode} '+mat.name;copies[mat.name]=ma;n=ma.node_tree.nodes;l=ma.node_tree.links;output=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=output.inputs['Surface'].links[0].from_socket;bs=next((q for q in n if q.type=='BSDF_PRINCIPLED'),None)
   # Only generic material colors: source-pixel median moderates missing
   # photograph context, preserving existing window-relief pattern.
   if bs and 'context' in mat.name:
    oi=n.new('ShaderNodeObjectInfo');u=scalar(n,l,'DIVIDE',scalar(n,l,'ADD',oi.outputs['Object Index'],.5),float(sz));uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);uv.inputs[1].default_value=.5;q=image(n,tintFile,uv.outputs[0]);q.interpolation='Closest';q.image.colorspace_settings.name='sRGB'
    fac=scalar(n,l,'MULTIPLY',q.outputs['Alpha'],.30 if mode!='night' else .18);rgbboost=n.new('ShaderNodeVectorMath');rgbboost.operation='SCALE';l.new(q.outputs['Color'],rgbboost.inputs[0]);rgbboost.inputs['Scale'].default_value=2.5
    mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';l.new(fac,mul.inputs[0])
    if bs.inputs['Base Color'].is_linked:l.new(bs.inputs['Base Color'].links[0].from_socket,mul.inputs[1])
    else:mul.inputs[1].default_value=bs.inputs['Base Color'].default_value
    l.new(rgbboost.outputs[0],mul.inputs[2]);l.new(mul.outputs[0],bs.inputs['Base Color'])
    if mode=='night':fallback_windows(n,l,bs)
   if group:
    q=n.new('ShaderNodeGroup');q.node_tree=group;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);mix0=n.new('ShaderNodeMixShader');w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.94 if bank=='east' else .82);l.new(w,mix0.inputs[0]);l.new(base,mix0.inputs[1]);l.new(em.outputs[0],mix0.inputs[2]);l.new(mix0.outputs[0],output.inputs['Surface'])
 return copies
for mode in ('dusk','day','night'):
 modeMats['east',mode]=make_materials('east',mode,east,groups[mode]);modeMats['west',mode]=make_materials('west',mode,west,groups['west-dusk'] if mode=='dusk' else None)
for d in modeMats.values():
 for ma in d.values():ma.use_fake_user=True
def setmode(mode):
 for bank,objs in [('east',east),('west',west)]:
  for o in objs:
   o.hide_render=False
   for i,old in enumerate(oldmats[o.name]):
    if old is not None and old.name in modeMats[bank,mode]:o.data.materials[i]=modeMats[bank,mode][old.name]
 for q in bpy.data.objects:
  if q.name.startswith(('fixed source-material far skyline','fixed longitudinal city')):q.hide_render=True
  if q.name.startswith(('clipped geographic longitudinal','measured gap surface')):q.hide_render=mode!='dusk'
 for val in westweights:val.outputs[0].default_value=.65 if mode=='dusk' else 0.
exec(compile((p/'longitudinal_context_416.py').read_text(),'longitudinal416','exec'))
exec(compile((p/'physical_water_417.py').read_text(),'water417','exec'))
exec(compile((p/'insert_stereo_gap_mesh_418.py').read_text(),'gap418','exec'))
setmode('dusk')
exec(compile((p/'physical_ground_414.py').read_text(),'ground414','exec'))
rep={'eastPhysicalObjects':len(east),'westPhysicalShells':len(west),'westDetailedLandmarkGroupsIncludedInVisibility':len(wvis['objectNames']),'sourceCounts':{'eastDusk':5,'eastDay':2,'eastNight':1,'westDusk':7},'exactIdentityBits':16,'selection':'static multiview source angle/distance, exact authored physical depth and identity, alpha mask, sharpest color on disagreement; no viewer-dependent selection','limits':'Mapped heights/footprints plus approximate detailed geometry, not a city survey. West day/night missing source radiance beyond native atlas; fallback PBR with estimated color. Incomplete texture coverage.'};(p/'physical418-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-418-gap-surface-test.blend'))
# Real renders at geographic endpoints and west/longitudinal.
src=(p/'render_fullroute_398.py').read_text();prefix=src.split('Q=[(-175,')[0]
# Avoid prefix removing the registered (now valid) West mixes.
a=prefix.index('# Raw projected west radiance');b=prefix.index('path=sorted',a);prefix=prefix[:a]+prefix[b:];exec(compile(prefix,'shared_setup407','exec'))
scene.render.use_persistent_data=True;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.02;scene.cycles.use_denoising=False
Q=[(229.18,'east','dusk'),(-175.,'east','dusk'),(229.18,'east','day'),(-175.,'east','day'),(229.18,'east','night'),(-170.,'east','night'),(229.18,'west','dusk'),(-90.,'west','dusk'),(100.,'north','dusk'),(100.,'south','dusk')]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];Q=[Q[int(x)] for x in args] if args else Q
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));pass_nodes=add_passes()
reports=[]
for z,head,mode in Q:
 pos=eye(z,head);lighting(mode);setmode(mode)
 if mode=='night':
  illum.inputs['Strength'].default_value=3.8
  for lo in bpy.data.objects:
   if lo.type=='LIGHT' and lo.name.startswith('lamp light external'):lo.data.energy=160
 for o in bpy.data.objects:
  if o.name.startswith('synthetic visitor'):o.hide_render=True
 name=f'physical418-{z:g}-{head}-{mode}-512.png';scene.render.resolution_x=scene.render.resolution_y=512;scene.render.resolution_percentage=100;scene.cycles.samples=32;scene.render.filepath=str(p/name);pass_path(pass_nodes,p/'actual-passes-418'/name.removesuffix('.png'));t=time.time();bpy.ops.render.render(write_still=True)
 assert (p/name).stat().st_size>10000;reports.append({'name':name,'position':pos,'mode':mode,'seconds':time.time()-t,'limits':'One shared continuous mapped city geometry; source visibility static. No photorealism claim.'});(p/'benchmark-physical418-report.json').write_text(json.dumps(reports,indent=2));print(reports[-1],flush=True)
