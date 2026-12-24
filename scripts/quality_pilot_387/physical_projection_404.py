"""Shared true-geometry projected appearance with exact model visibility.
Eight calibrated licensed source cameras, physical mesh ray-depth/object-ID
gate, source-static angular confidence and sharpest-source selection when
colors disagree. No camera-facing billboard or viewer-driven source switch.
Missing observations keep physically modeled material. Not a survey."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';sourcesDir=p/'physical-sources-403';cfg=json.load(open(sourcesDir/'manifest.json'))['sources'];vis=json.load(open(sourcesDir/'visibility-report.json'));objectNames=vis['objectNames']
def scalar(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(int,float)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def vmath(n,l,op,a,b=None):
 q=n.new('ShaderNodeVectorMath');q.operation=op
 for i,v in enumerate([a,b]):
  if v is None:continue
  if isinstance(v,(tuple,list)):q.inputs[i].default_value=v
  elif isinstance(v,(int,float)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs['Value' if op in ('DOT_PRODUCT','LENGTH','DISTANCE') else 'Vector']
def scale(n,l,a,w):
 q=n.new('ShaderNodeVectorMath');q.operation='SCALE';l.new(a,q.inputs[0]);l.new(w,q.inputs['Scale']);return q.outputs[0]
def mix(n,l,w,a,b):
 q=n.new('ShaderNodeMixRGB');l.new(w,q.inputs[0]);l.new(a,q.inputs[1]);l.new(b,q.inputs[2]);return q.outputs[0]
def image(n,filepath,uv,noncolor=False):
 q=n.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(filepath),check_existing=True);q.extension='CLIP';q.interpolation='Closest' if noncolor else 'Linear'
 if noncolor:q.image.colorspace_settings.name='Non-Color'
 l=n.id_data.links;l.new(uv,q.inputs[0]);return q
def make_group(mode,ss):
 g=bpy.data.node_groups.new('403 exact source visibility '+mode,'ShaderNodeTree')
 g.interface.new_socket(name='Observed radiance',in_out='OUTPUT',socket_type='NodeSocketColor');g.interface.new_socket(name='Supported weight',in_out='OUTPUT',socket_type='NodeSocketFloat')
 n=g.nodes;l=g.links;geo=n.new('ShaderNodeNewGeometry');obj=n.new('ShaderNodeObjectInfo');out=n.new('NodeGroupOutput')
 colors=[];weights=[]
 for s in ss:
  C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);fx,fy,cx,cy=s['intrinsicsNormalized'];diff=vmath(n,l,'SUBTRACT',geo.outputs['Position'],(float(C[0]),float(-C[2]),float(C[1])));xyz=[]
  for row in R:xyz.append(vmath(n,l,'DOT_PRODUCT',diff,(float(row[0]),float(-row[2]),float(row[1]))))
  Z=scalar(n,l,'MAXIMUM',xyz[2],.05);u=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',xyz[0],Z),fx),cx);v=scalar(n,l,'SUBTRACT',1.,scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',xyz[1],Z),fy),cy));uvn=n.new('ShaderNodeCombineXYZ');l.new(u,uvn.inputs[0]);l.new(v,uvn.inputs[1]);uv=uvn.outputs[0]
  photo=image(n,s['sourceFile'],uv);depth=image(n,s['visibilityTexture'],uv,True);sep=n.new('ShaderNodeSeparateColor');l.new(depth.outputs['Color'],sep.inputs[0]);D=scalar(n,l,'MULTIPLY',scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',sep.outputs[0],255*256),scalar(n,l,'MULTIPLY',sep.outputs[1],255)),3500/65535);ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID=scalar(n,l,'LESS_THAN',scalar(n,l,'ABSOLUTE',scalar(n,l,'SUBTRACT',ID,obj.outputs['Object Index'])),.65)
  distance=vmath(n,l,'LENGTH',diff);depDiff=scalar(n,l,'ABSOLUTE',scalar(n,l,'SUBTRACT',distance,D));tol=scalar(n,l,'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02));depthok=scalar(n,l,'LESS_THAN',depDiff,tol);zok=scalar(n,l,'GREATER_THAN',xyz[2],140.)
  direction=vmath(n,l,'NORMALIZE',diff);angle=scalar(n,l,'ABSOLUTE',vmath(n,l,'DOT_PRODUCT',direction,geo.outputs['Normal']));angle=scalar(n,l,'ADD',.20,scalar(n,l,'MULTIPLY',angle,.80));ds=scalar(n,l,'DIVIDE',distance,1200.);distw=scalar(n,l,'DIVIDE',1.,scalar(n,l,'ADD',1.,scalar(n,l,'MULTIPLY',ds,ds)))
  w=scalar(n,l,'MULTIPLY',sameID,depthok);w=scalar(n,l,'MULTIPLY',w,zok);w=scalar(n,l,'MULTIPLY',w,photo.outputs['Alpha']);w=scalar(n,l,'MULTIPLY',w,angle);w=scalar(n,l,'MULTIPLY',w,distw);colors.append(photo.outputs['Color']);weights.append(w)
 # Static, source-facing weights only. Use weighted mean if colors agree,
 # sharp best-source if they disagree. No viewer motion in color selection.
 bestC=colors[0];bestW=weights[0];sumW=weights[0];sumC=scale(n,l,colors[0],weights[0])
 for col,w in zip(colors[1:],weights[1:]):
  choose=scalar(n,l,'GREATER_THAN',w,bestW);bestC=mix(n,l,choose,bestC,col);bestW=scalar(n,l,'MAXIMUM',bestW,w);sumW=scalar(n,l,'ADD',sumW,w);sumC=vmath(n,l,'ADD',sumC,scale(n,l,col,w))
 mean=scale(n,l,sumC,scalar(n,l,'DIVIDE',1.,scalar(n,l,'MAXIMUM',sumW,.00001)));diff=vmath(n,l,'DISTANCE',mean,bestC);select=scalar(n,l,'GREATER_THAN',diff,.075);result=mix(n,l,select,mean,bestC)
 coverage=scalar(n,l,'MINIMUM',1.,scalar(n,l,'MULTIPLY',bestW,3.0));l.new(result,out.inputs['Observed radiance']);l.new(coverage,out.inputs['Supported weight']);return g
groups={mode:make_group(mode,[q for q in cfg if q['mode']==mode]) for mode in ('day','dusk','night')}
city=[]
for name,i in objectNames.items():
 o=bpy.data.objects.get(name)
 if o is None:raise RuntimeError('physical geometry missing: '+name)
 o.pass_index=i;city.append(o)
# Make physically derived per-mode materials without altering original objects
# that share the old generic west context material.
oldmats={o.name:[q for q in o.data.materials] for o in city};modeMats={}
for mode,g in groups.items():
 copies={}
 for obj in city:
  for mat in oldmats[obj.name]:
   if mat is None or not mat.use_nodes or mat.name in copies:continue
   ma=mat.copy();ma.name='404 '+mode+' '+mat.name;copies[mat.name]=ma;n=ma.node_tree.nodes;l=ma.node_tree.links;output=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=output.inputs['Surface'].links[0].from_socket;bs=next((q for q in n if q.type=='BSDF_PRINCIPLED'),None)
   if bs and mode=='night' and 'context' in mat.name:
    uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0]);u=scalar(n,l,'FRACT',sep.outputs[0]);v=scalar(n,l,'FRACT',sep.outputs[1]);u0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',u,.18),scalar(n,l,'LESS_THAN',u,.82));v0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',v,.20),scalar(n,l,'LESS_THAN',v,.80));win=scalar(n,l,'MULTIPLY',u0,v0);noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=.7;l.new(uv.outputs['Object'],noise.inputs['Vector']);random=scalar(n,l,'GREATER_THAN',noise.outputs['Fac'],.54);strength=scalar(n,l,'MULTIPLY',scalar(n,l,'MULTIPLY',win,random),.8);bs.inputs['Emission Color'].default_value=(.7,.52,.25,1);l.new(strength,bs.inputs['Emission Strength'])
   q=n.new('ShaderNodeGroup');q.node_tree=g;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);m=n.new('ShaderNodeMixShader');w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.94);l.new(w,m.inputs[0]);l.new(base,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],output.inputs['Surface'])
 modeMats[mode]=copies
# Reject previous raw off-building west overlay, then use the registered
# two high-confidence actual images for dusk. They are independent of city.
for mat in bpy.data.materials:
 if not mat.name.startswith('landmark ') or not mat.use_nodes:continue
 n=mat.node_tree.nodes;l=mat.node_tree.links;output=next((q for q in n if q.type=='OUTPUT_MATERIAL'),None)
 if output and output.inputs['Surface'].is_linked:
  mix0=output.inputs['Surface'].links[0].from_node
  if mix0.type=='MIX_SHADER' and mix0.inputs[2].is_linked and mix0.inputs[2].links[0].from_node.type=='EMISSION' and mix0.inputs[1].is_linked:l.new(mix0.inputs[1].links[0].from_socket,output.inputs['Surface'])
# Original stable scene names maintained, user can choose mode without
# switching city geometry.
def setmode(mode):
 for obj in city:
  obj.hide_render=False
  for i,old in enumerate(oldmats[obj.name]):
   if old is not None and old.name in modeMats[mode]:obj.data.materials[i]=modeMats[mode][old.name]
 for q in bpy.data.objects:
  if q.name.startswith(('fixed source-material far skyline','fixed longitudinal city')):q.hide_render=True
setmode('dusk')
stats={'cityObjects':len(city),'sourceCount':len(cfg),'sourceGroups':{k:len([q for q in cfg if q['mode']==k]) for k in groups},'visibilityGate':'nearest exact physical triangle ray hit object identity and forward-independent metric distance; tolerance max(8m,2%)','selection':'fixed surface angular/distance confidence, source alpha and exact modeled visibility; weighted blend when radiance close, sharpest when disagreements','materialsByMode':{k:len(v) for k,v in modeMats.items()},'limits':'Actual 3D model geometry, not a real city survey. Source occlusion synthetic; source illumination baked onto physical surfaces. Missing source support falls back to estimated PBR. No viewer-dependent source choice.'}
(p/'physical404-report.json').write_text(json.dumps(stats,indent=2));print(stats,flush=True)
# Save actual dusk physical variant for continuation; mode groups and material
# copies retained as fake users and chosen on subsequent render.
for d in modeMats.values():
 for ma in d.values():ma.use_fake_user=True
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-404-physical.blend'))
# Actual full scene renders. Reuse previous mode illumination and walkway
# camera code, then override city materials so geometry remains unchanged.
src=(p/'render_fullroute_398.py').read_text();prefix=src.split('Q=[(-175,')[0];exec(compile(prefix,'fullroute_setup','exec'))
# Prefix contains rejected raw west filter but no rendering. Avoid old
# depth layers after mode switch.
scene.render.use_persistent_data=True;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.018;scene.cycles.use_denoising=False
Q=[(229.18,'east','dusk'),(-175.,'east','dusk'),(229.18,'east','day'),(-175.,'east','day'),(229.18,'east','night'),(-170.,'east','night')]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];Q=[Q[int(x)] for x in args] if args else Q
reports=[]
for z,head,mode in Q:
 pos=eye(z,head);lighting(mode);setmode(mode)
 if mode=='night':
  illum.inputs['Strength'].default_value=3.8
  for lo in bpy.data.objects:
   if lo.type=='LIGHT' and lo.name.startswith('lamp light external'):lo.data.energy=160
 for obj in bpy.data.objects:
  if obj.name.startswith('synthetic visitor'):obj.hide_render=False
 name=f'physical404-{z:g}-{head}-{mode}-512.png';scene.render.resolution_x=scene.render.resolution_y=512;scene.render.resolution_percentage=100;scene.cycles.samples=24;scene.render.filepath=str(p/name);t=time.time();bpy.ops.render.render(write_still=True)
 assert (p/name).stat().st_size>10000;reports.append({'name':name,'position':pos,'mode':mode,'seconds':time.time()-t,'limits':'Same explicit city geometry in all views and lighting. Exact physical visibility cache used; not measured real geometry.'});(p/'benchmark-physical404-report.json').write_text(json.dumps(reports,indent=2));print(reports[-1],flush=True)
