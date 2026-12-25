"""Route-scalable four-neighbor distant radiance renderer. Only the far city
and optional observed river appearance depend on local source cameras.
Reconstruct the same metric depth proxy from the closest TRAIN source;
additional neighbors fill occlusions. Solid near geometry remains unchanged,
as do day/night (this renderer is a dusk quality trial).
No withheld photo is read, including evaluation masks."""
import bpy, json, math, sys, time, os, numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387'
# Reuse exact tested world projection, shader math and physical-mode setup.
src=(p/'render_local_skyline_521.py').read_text();exec(compile(src.split("args=sys.argv")[0],'route_shared', 'exec'))
r=p/'skyline-route-525';manifest=json.load(open(r/'manifest-private.json'));sources={q['sourceId']:{**q,'nativeTextureSize':q['nativeSize']} for q in manifest['sources']}
qa=p/('skyline-route-534-diverse-actual' if os.environ.get('BUND_DIVERSIFY_CROWD')=='1' else 'skyline-route-527-actual');qa.mkdir(exist_ok=True);report=json.load(open(qa/'report.json')) if (qa/'report.json').exists() else []
def select(z,smooth=False):
 # Require complete bracketing training positions before choosing extra
 # neighbors; future full route uses all 144 sources. No missing wide gaps.
 nearest=sorted(sources.values(),key=lambda q:abs(q['C'][2]-z))[:5];q=nearest[:4];assert len(q)==4 and min(x['C'][2] for x in q)<=z<=max(x['C'][2] for x in q)
 assert max(abs(x['C'][2]-z) for x in q)<20.
 ds=np.array([abs(x['C'][2]-z) for x in q]);w=1/(ds+1.5)**1.75
 if smooth and len(nearest)==5:
  d5=abs(nearest[4]['C'][2]-z);t=np.clip((d5-ds)/max(1.5,.4*d5),0,1);w*=t*t*(3-2*t)
 w/=w.sum()
 return [x['sourceId'] for x in q],w.tolist()
def source_projection(n,l,k,water=False,confidence=False):
 uv,u,v,X,_=project(n,l,sources[k]);im=tx(n,l,r/(k+('-water-feather.webp' if water else '-city.webp')),uv)
 conf=tx(n,l,r/(k+'-confidence.png'),uv,True) if confidence else None
 return im,conf,X
def blend_sources(n,l,ids,weights,water=False):
 color=None;total=0.;union=0.
 for k,w in zip(ids,weights):
  im,_,X=source_projection(n,l,k,water=water)
  a=im.outputs['Alpha'];weight=sc(n,l,'MULTIPLY',a,w);new=sc(n,l,'ADD',total,weight);union=sc(n,l,'MAXIMUM',union,a)
  if color is None:color=im.outputs['Color']
  else:
   m=n.new('ShaderNodeMixRGB');l.new(sc(n,l,'DIVIDE',weight,sc(n,l,'MAXIMUM',new,.00001)),m.inputs[0]);l.new(color,m.inputs[1]);l.new(im.outputs['Color'],m.inputs[2]);color=m.outputs[0]
  total=new
 return color,total if water else union
def new_proxy(ids,weights,virtualC=None):
 k=ids[0];C=np.array(sources[k]['C'] if virtualC is None else virtualC);W,H=sources[k]['nativeTextureSize'];f=W/(2*math.tan(math.radians(95)/2));cy=.77*H
 a=np.load(r/(k+'-depth-private.npz'));Z=a['worldXQuarterM'].astype('f4')/4.
 # Sampled depth-varying surface; geometry derived from only supported
 # source depth and a deliberately inferred completion. Virtual mode
 # uses a camera-local metric ray grid with smoothly weighted original
 # source proxy depths rather than switching entire nearest geometry.
 U,V=np.meshgrid(np.r_[np.arange(0,W,6),W-1],np.arange(120,850,6))
 Xworld=Z[np.clip(V//2,0,Z.shape[0]-1),np.clip(U//2,0,Z.shape[1]-1)].copy()
 if virtualC is not None:
  grids=[np.load(r/(name+'-depth-private.npz'))['worldXQuarterM'].astype('f4')/4 for name in ids]
  def sample(g,x,y):
   x=np.clip(x,0,g.shape[1]-1.001);y=np.clip(y,0,g.shape[0]-1.001);i=x.astype('i4');j=y.astype('i4');dx=x-i;dy=y-j
   return (1-dy)*((1-dx)*g[j,i]+dx*g[j,i+1])+dy*((1-dx)*g[j+1,i]+dx*g[j+1,i+1])
  for _ in range(4):
   d0=Xworld-C[0];py=C[1]+(cy-V-.5)/f*d0;pz=C[2]+(U+.5-W/2)/f*d0;vals=[];ws=[]
   for name,g,w in zip(ids,grids,weights):
    srcC=np.array(sources[name]['C']);dx=np.maximum(Xworld-srcC[0],60);u=(f*(pz-srcC[2])/dx+W/2-.5)/2;v=(cy-f*(py-srcC[1])/dx-.5)/2
    ok=(u>=0)&(u<g.shape[1]-1)&(v>=0)&(v<g.shape[0]-1);vals.append(sample(g,u,v));ws.append(w*ok)
   vals=np.stack(vals);ws=np.stack(ws);med=np.median(vals,axis=0);ws*=1/(1+(abs(vals-med)/85)**2);pred=(vals*ws).sum(0)/np.maximum(ws.sum(0),1e-8);Xworld=np.where(ws.sum(0)>1e-8,.55*Xworld+.45*pred,Xworld)
 d=Xworld-C[0];pos=np.stack([Xworld,C[1]+(cy-V-.5)/f*d,C[2]+(U+.5-W/2)/f*d],-1).reshape(-1,3)
 g=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([g[:-1,:-1],g[1:,:-1],g[:-1,1:]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)])
 mesh=bpy.data.meshes.new('527 depth-varying local city proxy');mesh.from_pydata(np.stack([pos[:,0],-pos[:,2],pos[:,1]],-1).tolist(),[],T.tolist());mesh.update();o=bpy.data.objects.new('527 local city proxy',mesh);bpy.context.collection.objects.link(o)
 ma=bpy.data.materials.new('527 local four-source city radiance');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');color,alpha=blend_sources(n,l,ids,weights);em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(color,em.inputs[0]);tr=n.new('ShaderNodeBsdfTransparent');m=n.new('ShaderNodeMixShader');l.new(alpha,m.inputs[0]);l.new(tr.outputs[0],m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface']);mesh.materials.append(ma);return o
def cut_solid(ids):
 restore=[]
 for ma in bpy.data.materials:
  if not ma.name.startswith('407 east dusk ') or not ma.use_nodes:continue
  n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket;prior=set(n);alphaUnion=0.;sky=0.
  for k in ids:
   im,conf,X=source_projection(n,l,k,confidence=True);sep=n.new('ShaderNodeSeparateColor');l.new(conf.outputs['Color'],sep.inputs[0]);far=sc(n,l,'GREATER_THAN',X,300.)
   alphaUnion=sc(n,l,'MAXIMUM',alphaUnion,sc(n,l,'MULTIPLY',im.outputs['Alpha'],far));sky=sc(n,l,'ADD',sky,sc(n,l,'MULTIPLY',sep.outputs[0],far))
  gate=sc(n,l,'MAXIMUM',alphaUnion,sc(n,l,'GREATER_THAN',sky,2.5));tr=n.new('ShaderNodeBsdfTransparent');m=n.new('ShaderNodeMixShader');l.new(gate,m.inputs[0]);l.new(old,m.inputs[1]);l.new(tr.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface']);restore.append((n,l,out,old,list(set(n)-prior)))
 return restore
def water_sources(ids,weights,consensus=False):
 ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket;prior=set(n);color,alpha=blend_sources(n,l,ids,weights,water=True)
 if consensus:
  # Suppress inconsistent photographed radiance from moving/wave/boat
  # occlusions. Retain PBR when neighboring views disagree, not a ghost.
  mean=n.new('ShaderNodeRGBToBW');l.new(color,mean.inputs[0]);variance=0.
  for k,w in zip(ids,weights):
   im,_,_=source_projection(n,l,k,water=True);v=n.new('ShaderNodeRGBToBW');l.new(im.outputs['Color'],v.inputs[0]);diff=sc(n,l,'SUBTRACT',v.outputs[0],mean.outputs[0]);weight=sc(n,l,'MULTIPLY',im.outputs['Alpha'],w);variance=sc(n,l,'ADD',variance,sc(n,l,'MULTIPLY',sc(n,l,'MULTIPLY',diff,diff),weight))
  std=sc(n,l,'SQRT',sc(n,l,'DIVIDE',variance,sc(n,l,'MAXIMUM',alpha,.0001)),0.)
  gate=n.new('ShaderNodeMapRange');gate.clamp=True;gate.inputs['From Min'].default_value=.025;gate.inputs['From Max'].default_value=.12;gate.inputs['To Min'].default_value=1.;gate.inputs['To Max'].default_value=0.;l.new(std,gate.inputs['Value']);alpha=sc(n,l,'MULTIPLY',alpha,gate.outputs[0])
 em=n.new('ShaderNodeEmission');l.new(color,em.inputs[0]);m=n.new('ShaderNodeMixShader');l.new(sc(n,l,'MULTIPLY',alpha,.82),m.inputs[0]);l.new(old,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface']);return (n,l,out,old,list(set(n)-prior))
args=sys.argv[sys.argv.index('--')+1:];variants=args[0].split(',');labels=args[1:];cases={q['label']:q for q in json.load(open(p/'skyline-holdouts-506/cases-private.json'))};s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
if os.environ.get('BUND_DIVERSIFY_CROWD')=='1':exec(compile((p/'apply_crowd_diversity_534.py').read_text(),'crowd_diversity','exec'))
crowdState={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor'))}
for label in labels:
 q=cases[label.split(':')[0]];C=Vector(q['C']);R=Matrix(q['RworldToCamera'])
 if ':' in label:
  parts=label.split(':');C.x+=float(parts[1]);C.z+=float(parts[2]) if len(parts)>2 else 0.;C.y=gy(C.x,C.z)+1.65
 for nm,hidden in crowdState.items():bpy.data.objects[nm].hide_render=hidden if ':' in label else True
 ids,weights=select(C.z);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(85)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant in variants:
  ids,weights=select(C.z,smooth='smooth' in variant)
  file=qa/(label.replace(':','_')+'-'+variant+'.png')
  if file.exists() and file.stat().st_size>5000:continue
  if variant!='base':
   o=new_proxy(ids,weights,virtualC=C if 'virtual' in variant else None);restore=cut_solid(ids)
   if variant.endswith('-water'):restore.append(water_sources(ids,weights,consensus='consensus' in variant))
  s.render.filepath=str(file);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>5000
  report.append({'case':label,'variant':variant,'actual':True,'nearestSourceDistanceM':float(abs(sources[ids[0]]['C'][2]-C.z)),'sourceSpanM':float(max(sources[k]['C'][2] for k in ids)-min(sources[k]['C'][2] for k in ids)),'sourceCount':len(ids),'seconds':time.time()-t});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
  if variant!='base':clear(o,restore)
