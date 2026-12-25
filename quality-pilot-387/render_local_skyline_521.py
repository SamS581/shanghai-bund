"""Render actual independent novel views of local bracketing TRAIN source
radiance on a shared depth-varying far-only proxy. The foreground is actual
physical scene geometry. Viewer-local texture interpolation is explicit:
this is NOT globally reconstructed terrain or an unrestricted city model."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'));exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_modes','exec'));s=bpy.context.scene;p=Path.cwd()/'quality-pilot-387';mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
r=p/'skyline-local-519';manifest=json.load(open(r/'manifest-private.json'));sources=manifest['sources'];brackets=manifest['testBrackets']
qa=p/'skyline-local-521-actual';qa.mkdir(exist_ok=True);report=json.load(open(qa/'report.json')) if (qa/'report.json').exists() else []
def sc(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate((a,b)):
  if isinstance(x,(int,float)):q.inputs[i].default_value=x
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
def project(n,l,sr):
 C=sr['C'];W,H=sr['nativeTextureSize'];f=W/(2*math.tan(math.radians(95)/2));cy=H*.77
 pos=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(C[0],-C[2],C[1]);l.new(pos.outputs['Position'],sub.inputs[0]);sep=n.new('ShaderNodeSeparateXYZ');l.new(sub.outputs[0],sep.inputs[0]);X,Y,Z=sep.outputs
 u=sc(n,l,'ADD',sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',Y,X),-f/W),.5);v=sc(n,l,'ADD',sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',Z,X),f/H),1-cy/H)
 uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1])
 return uv.outputs[0],u,v,X,sub
def tx(n,l,file,uv,noncolor=False):
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(file),check_existing=True);t.image.colorspace_settings.name='Non-Color' if noncolor else 'sRGB';t.extension='CLIP';l.new(uv,t.inputs[0]);return t
def new_source_nodes(n,l,k,with_occ=False):
 uv,u,v,X,sub=project(n,l,sources[k]);im=tx(n,l,r/(k+'-refined-rgba.png'),uv)
 occ=tx(n,l,r/(k+'-occ.png'),uv,True) if with_occ else None
 return im,occ,u,v,X
def make_proxy(lo,hi,t,nearest):
 a=np.load(r/(nearest+'-proxy-private.npz'));V=a['positions'];mesh=bpy.data.meshes.new('521 local depth proxy');mesh.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],-1).tolist(),[],a['triangles'].tolist());mesh.update();o=bpy.data.objects.new('521 local distant proxy',mesh);bpy.context.collection.objects.link(o)
 ma=bpy.data.materials.new('521 bracketing source radiance');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');A,_,_,_,_=new_source_nodes(n,l,lo);B,_,_,_,_=new_source_nodes(n,l,hi)
 w0=sc(n,l,'MULTIPLY',A.outputs['Alpha'],1-t);w1=sc(n,l,'MULTIPLY',B.outputs['Alpha'],t);den=sc(n,l,'MAXIMUM',sc(n,l,'ADD',w0,w1),.00001);mix=n.new('ShaderNodeMixRGB');l.new(sc(n,l,'DIVIDE',w1,den),mix.inputs[0]);l.new(A.outputs['Color'],mix.inputs[1]);l.new(B.outputs['Color'],mix.inputs[2])
 em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(mix.outputs[0],em.inputs[0]);alpha=sc(n,l,'MAXIMUM',A.outputs['Alpha'],B.outputs['Alpha']);tr=n.new('ShaderNodeBsdfTransparent');mix2=n.new('ShaderNodeMixShader');l.new(alpha,mix2.inputs[0]);l.new(tr.outputs[0],mix2.inputs[1]);l.new(em.outputs[0],mix2.inputs[2]);l.new(mix2.outputs[0],out.inputs['Surface']);mesh.materials.append(ma);return o
# Save prior actual surfaces before adding local cutout. When both bracketing
# photos are occluded, the original physical city is retained.
def add_cut(lo,hi,variant):
 restore=[]
 for ma in bpy.data.materials:
  if not ma.name.startswith('407 east dusk ') or not ma.use_nodes:continue
  n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket;prior=set(n);combined=0.;skyEvidence=[]
  for k in (lo,hi):
   im,occ,u,v,X=new_source_nodes(n,l,k,True)
   obs=im.outputs['Alpha']
   if variant.startswith('local-gated'):
    uv,u2,v2,X2,_=project(n,l,sources[k]);sk=tx(n,l,r/(k+'-sky-known.png'),uv,True);skyEvidence.append(sc(n,l,'MULTIPLY',sk.outputs['Color'],sc(n,l,'GREATER_THAN',X2,300.)))
   if variant=='local-full':
    # Actual source crop proves open sky above horizon outside the foreground
    # matte. Avoid replacing geometry in explicit lamp exclusion regions.
    # Broad gate limited to valid far observation frustum; no near geometry.
    gate=sc(n,l,'MULTIPLY',sc(n,l,'GREATER_THAN',u,.009),sc(n,l,'LESS_THAN',u,.991))
    gate=sc(n,l,'MULTIPLY',gate,sc(n,l,'GREATER_THAN',v,.225))
    gate=sc(n,l,'MULTIPLY',gate,sc(n,l,'LESS_THAN',v,.994))
    obs=sc(n,l,'MULTIPLY',gate,sc(n,l,'SUBTRACT',1.,occ.outputs['Color']))
   gate=sc(n,l,'MULTIPLY',obs,sc(n,l,'GREATER_THAN',X,300.));combined=sc(n,l,'MAXIMUM',combined,gate)
  if len(skyEvidence)==2:combined=sc(n,l,'MAXIMUM',combined,sc(n,l,'MINIMUM',skyEvidence[0],skyEvidence[1]))
  tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');l.new(combined,mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(tr.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);restore.append((n,l,out,old,list(set(n)-prior)))
 return restore
def add_water(lo,hi,t,feather=False):
 ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket;prior=set(n)
 im=[]
 for k in (lo,hi):
  uv,u,v,X,_=project(n,l,sources[k]);a=tx(n,l,r/(k+('-water-feather.png' if feather else '-water.png')),uv);im.append(a)
 A,B=im;w0=sc(n,l,'MULTIPLY',A.outputs['Alpha'],1-t);w1=sc(n,l,'MULTIPLY',B.outputs['Alpha'],t);den=sc(n,l,'MAXIMUM',sc(n,l,'ADD',w0,w1),.00001);mix=n.new('ShaderNodeMixRGB');l.new(sc(n,l,'DIVIDE',w1,den),mix.inputs[0]);l.new(A.outputs['Color'],mix.inputs[1]);l.new(B.outputs['Color'],mix.inputs[2]);em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(mix.outputs[0],em.inputs[0]);weight=sc(n,l,'MULTIPLY',sc(n,l,'ADD',w0,w1) if feather else sc(n,l,'MAXIMUM',A.outputs['Alpha'],B.outputs['Alpha']),.82 if feather else .72);m=n.new('ShaderNodeMixShader');l.new(weight,m.inputs[0]);l.new(old,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface']);return (n,l,out,old,list(set(n)-prior))

def clear(o,restore):
 for n,l,out,old,added in restore:
  l.new(old,out.inputs['Surface'])
  for node in added:n.remove(node)
 me=o.data;mat=me.materials[0];bpy.data.objects.remove(o,do_unlink=True);bpy.data.meshes.remove(me);bpy.data.materials.remove(mat)
args=sys.argv[sys.argv.index('--')+1:];variants=args[0].split(',');labels=args[1:];cases={q['label']:q for q in json.load(open(p/'skyline-holdouts-506/cases-private.json'))}
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
crowdState={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor'))}
for name in crowdState:bpy.data.objects[name].hide_render=True
for label in labels:
 name=label.split(':')[0];q=cases[name]
 for nm,hidden in crowdState.items():bpy.data.objects[nm].hide_render=hidden if ':' in label else True;cam=s.camera;C=Vector(q['C']);R=Matrix(q['RworldToCamera']);b=min(brackets,key=lambda q:abs(q['stationZ']-C.z));lo=b['lower'];hi=b['upper'];t=np.clip((C.z-sources[lo]['C'][2])/(sources[hi]['C'][2]-sources[lo]['C'][2]),0,1)
 if ':' in label:
  # Real lateral translated eye-height view, source brackets unchanged.
  C.x+=float(label.split(':')[1]);C.y=gy(C.x,C.z)+1.65
 cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(85)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant in variants:
  file=qa/(label.replace(':','-')+'-'+variant+'.png')
  if file.exists() and file.stat().st_size>5000:continue
  if variant!='base':
   o=make_proxy(lo,hi,float(t),lo if t<.5 else hi);restore=add_cut(lo,hi,variant)
   if variant.endswith(('-water','-feather')):restore.append(add_water(lo,hi,float(t),variant.endswith('-feather')))
  s.render.filepath=str(file);t0=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>5000
  report.append({'case':label,'variant':variant,'actual':True,'sourceSpanM':b['trainingSpanM'],'seconds':time.time()-t0});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
  if variant!='base':clear(o,restore)
