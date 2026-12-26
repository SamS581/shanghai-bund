"""Actual mapped intermediate tower footprint and source-triangulated roof,
with source-derived fixed upper facade UV and explicitly modeled unknown
surfaces. Physical 3D shell, no camera-facing billboard or full survey claim."""
import bpy,os,json,math,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';D=p/'intermediate-fallbacks-1262';G=json.load(open(p/'intermediate-tower-1260-private.json'));A=json.load(open(D/'fallback-1262-public.json'));V=np.asarray(G['footprint']);top=float(G['roofY']);base=-3.4;N=len(V);lookup={r['file']:r for r in A['faces']};switches=[]
def lin(c):return tuple(float(z) for z in np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4))+(1.,)
def sc(n,l,op,a,b=0):
 x=n.new('ShaderNodeMath');x.operation=op
 for i,q in enumerate([a,b]):
  if isinstance(q,(int,float)):x.inputs[i].default_value=q
  else:l.new(q,x.inputs[i])
 return x.outputs[0]
def mat_for(k,L,roof=False):
 m=bpy.data.materials.new(f'1263 mapped intermediate facade {k}');m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;n.clear();o=n.new('ShaderNodeOutputMaterial');b=n.new('ShaderNodeBsdfPrincipled')
 b.inputs['Base Color'].default_value=(.11,.14,.17,1);b.inputs['Roughness'].default_value=.31;b.inputs['Metallic'].default_value=.37
 if roof:
  b.inputs['Base Color'].default_value=(.075,.085,.105,1);b.inputs['Metallic'].default_value=.1;b.inputs['Roughness'].default_value=.72;l.new(b.outputs[0],o.inputs['Surface']);return m
 uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);u,v=s.outputs['X'],s.outputs['Y']
 # 4.1m inferred floor-to-floor rhythm, not known actual story count.
 columns=max(2,round(L/2.2));floors=round((top-base)/4.1);U=sc(n,l,'MULTIPLY',u,columns);Y=sc(n,l,'MULTIPLY',v,floors);uf=sc(n,l,'FRACT',U);vf=sc(n,l,'FRACT',Y);grid=sc(n,l,'MAXIMUM',sc(n,l,'LESS_THAN',uf,.08),sc(n,l,'LESS_THAN',vf,.16))
 c=n.new('ShaderNodeMixRGB');l.new(grid,c.inputs[0]);c.inputs[1].default_value=(.075,.12,.16,1);c.inputs[2].default_value=(.23,.25,.27,1);l.new(c.outputs[0],b.inputs['Base Color'])
 # Use source facade dark/lit colors as modeled unknown-glass appearance.
 q=lookup.get(f'face-{k}-rgba.png');palette=A['sharedSRGBPalette'] if not q else {'dark':q['sRGBDark'],'median':q['sRGBMedian'],'lit':q['sRGBLit']}
 coords=n.new('ShaderNodeCombineXYZ');l.new(sc(n,l,'FLOOR',U),coords.inputs[0]);l.new(sc(n,l,'FLOOR',Y),coords.inputs[1]);coords.inputs[2].default_value=float(k);noise=n.new('ShaderNodeTexWhiteNoise');noise.noise_dimensions='3D';l.new(coords.outputs[0],noise.inputs[0])
 mask=sc(n,l,'MULTIPLY',sc(n,l,'GREATER_THAN',noise.outputs['Value'],.63),sc(n,l,'SUBTRACT',1.,grid))
 c2=n.new('ShaderNodeMixRGB');l.new(mask,c2.inputs[0]);c2.inputs[1].default_value=lin(palette['dark']);c2.inputs[2].default_value=lin(palette['lit']);em=n.new('ShaderNodeEmission');l.new(c2.outputs[0],em.inputs[0]);em.inputs[1].default_value=1.
 mode=n.new('ShaderNodeValue');mode.name='1263 unobserved radiance gate';mode.outputs[0].default_value=0
 m0=n.new('ShaderNodeMixShader');l.new(mode.outputs[0],m0.inputs[0]);l.new(b.outputs[0],m0.inputs[1]);l.new(em.outputs[0],m0.inputs[2]);current=m0.outputs[0]
 g=None;e=None
 if q:
  tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(D/q['file']),check_existing=True);tex.extension='CLIP';l.new(uv.outputs['UV'],tex.inputs[0]);e=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],e.inputs[0]);e.inputs[1].default_value=.97
  g=n.new('ShaderNodeValue');g.name='1263 source fixed radiance gate';g.outputs[0].default_value=0.;w=sc(n,l,'MULTIPLY',tex.outputs['Alpha'],g.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(current,mix.inputs[1]);l.new(e.outputs[0],mix.inputs[2]);current=mix.outputs[0]
 l.new(current,o.inputs['Surface']);switches.append((mode,g,e,em));return m
verts=[(float(x),float(-z),float(h)) for h in [base,top] for x,z in V];F=[];uvs=[];mats=[]
area=np.sum(V[:,0]*np.roll(V[:,1],-1)-V[:,1]*np.roll(V[:,0],-1));ccw=area<0 # after coordinate handedness conversion
for k in range(N):
 j=(k+1)%N;f=[k,j,j+N,k+N];u=[(0,0),(1,0),(1,1),(0,1)]
 if not ccw:f=f[::-1];u=u[::-1]
 F.append(f);uvs.append(u);mats.append(mat_for(k,float(np.linalg.norm(V[j]-V[k]))))
F.append(list(range(N,2*N)) if ccw else list(range(N,2*N))[::-1]);uvs.append([(0,0)]*N);mats.append(mat_for(N,1.,True))
F.append(list(range(N))[::-1] if ccw else list(range(N)));uvs.append([(0,0)]*N);mats.append(mat_for(N+1,1.,True))
me=bpy.data.meshes.new('1263 OSM1352843193 shared closed structure');me.from_pydata(verts,[],F);me.update();o=bpy.data.objects.new('1263 mapped intermediate tower 1352843193',me);bpy.context.collection.objects.link(o);uv=me.uv_layers.new(name='1263 fixed physical facade')
for i,(f,coord) in enumerate(zip(me.polygons,uvs)):
 me.materials.append(mats[i]);f.material_index=i
 for j,xy in zip(f.loop_indices,coord):uv.data[j].uv=xy
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);o.hide_render=not (os.getenv('BUND_INTERMEDIATE_VISIBLE','1')=='1')
 for g,t,e,em in switches:
  g.outputs[0].default_value={'day':0.,'dusk':.80,'night':.58}.get(m,0)
  em.inputs[1].default_value=.52 if m=='night' else 1.
  if t:t.outputs[0].default_value={'day':0.,'dusk':.93,'night':.64}.get(m,0);e.inputs[1].default_value=.69 if m=='night' else .97
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'intermediate-tower-1263-scene-public.json').write_text(json.dumps({'object':o.name,'mappedFootprintVertices':N,'roofY':top,'faceCount':len(F),'fixedDuskFacadeFaces':len(lookup),'limits':'Closed fixed 3D geometry based on mapped footprint and training roof fit. Unknown lower levels physically modeled with source palette. Estimated floor rhythm, no direct roof/side survey. Night inferred from dusk; not final.'},indent=2));print('1263 mapped tower',o.name,len(F),flush=True)
