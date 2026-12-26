"""Two actual Raffles City The Bund towers, official 263m / 50 storeys.
East mapped footprint, west source-constrained inferred footprint.
Physically shaded glass/mullion grid, partial static native dusk radiance,
unobserved/day/night material explicitly modeled. No fabricated tower
names or completed skyline claim."""
import bpy,math,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';d=p/'raffles-sharp-fallbacks-1266';r=json.load(open(p/'raffles-1246-private.json'));info=json.load(open(p/'raffles-atlas-1264/atlas-1264-public.json'));palette=json.load(open(d/'fallback-1266-public.json'));pf={z['file']:z for z in palette['faces']};lookup={(q['tower'],q['face']):q for q in info['rows']};top=float(r['topY']);bottom=top-263.;objects=[];switches=[]
def scalar(n,l,op,a,b=0):
 x=n.new('ShaderNodeMath');x.operation=op
 for i,z in enumerate([a,b]):
  if isinstance(z,(int,float)):x.inputs[i].default_value=float(z)
  else:l.new(z,x.inputs[i])
 return x.outputs[0]
def lin(c):
 c=np.asarray(c);return tuple(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4))+(1.,)
def face_mat(tower,k,L,roof=False):
 ma=bpy.data.materials.new(f'1266 {tower} face {k}');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Metallic'].default_value=.48;bs.inputs['Roughness'].default_value=.27;bs.inputs['Specular IOR Level'].default_value=.36
 if roof:
  bs.inputs['Base Color'].default_value=(.075,.084,.096,1);bs.inputs['Roughness'].default_value=.65;l.new(bs.outputs[0],out.inputs['Surface']);return ma
 uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y'];columns=max(2,round(L/1.75));col=scalar(n,l,'MULTIPLY',U,columns);floor=scalar(n,l,'MULTIPLY',V,50.);uf=scalar(n,l,'FRACT',col);vf=scalar(n,l,'FRACT',floor);mullion=scalar(n,l,'MAXIMUM',scalar(n,l,'LESS_THAN',uf,.075),scalar(n,l,'LESS_THAN',vf,.15))
 b=n.new('ShaderNodeMixRGB');l.new(mullion,b.inputs[0]);b.inputs[1].default_value=(.095,.15,.20,1);b.inputs[2].default_value=(.23,.25,.26,1);l.new(b.outputs[0],bs.inputs['Base Color'])
 # Structured window illumination, deterministic per actual floor and bay.
 comb=n.new('ShaderNodeCombineXYZ');l.new(scalar(n,l,'FLOOR',col),comb.inputs[0]);l.new(scalar(n,l,'FLOOR',floor),comb.inputs[1]);comb.inputs[2].default_value=float(k+(0 if tower=='east' else 35));noise=n.new('ShaderNodeTexWhiteNoise');noise.noise_dimensions='3D';l.new(comb.outputs[0],noise.inputs['Vector']);lit=scalar(n,l,'GREATER_THAN',noise.outputs['Value'],.43);mask=scalar(n,l,'MULTIPLY',lit,scalar(n,l,'SUBTRACT',1.,mullion));gate=n.new('ShaderNodeValue');gate.name='1266 window illumination';gate.outputs[0].default_value=0.;power=scalar(n,l,'MULTIPLY',scalar(n,l,'MULTIPLY',mask,gate.outputs[0]),.55);l.new(power,bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(1.,.72,.39,1.)
 current=bs.outputs[0];q=lookup.get((tower,k));texGate=None;em=None
 # Unknown areas use a low-contrast modeled grid with the actually sampled
 # facade palette, instead of a high-contrast arbitrary black/yellow base.
 z=pf.get(q['file']) if q else None;pal=palette['sharedSRGBPalette'] if not z else {'dark':z['sRGBDark'],'median':z['sRGBMedian'],'lit':z['sRGBLit']}
 c2=n.new('ShaderNodeMixRGB');l.new(mask,c2.inputs[0]);c2.inputs[1].default_value=lin(pal['median']);c2.inputs[2].default_value=lin(pal['lit'])
 c3=n.new('ShaderNodeMixRGB');l.new(mullion,c3.inputs[0]);l.new(c2.outputs[0],c3.inputs[1]);c3.inputs[2].default_value=lin(pal['dark'])
 fall=n.new('ShaderNodeEmission');l.new(c3.outputs[0],fall.inputs[0]);fall.inputs[1].default_value=1.
 fg=n.new('ShaderNodeValue');fg.name='1266 source palette fallback';fg.outputs[0].default_value=0
 m1=n.new('ShaderNodeMixShader');l.new(fg.outputs[0],m1.inputs[0]);l.new(current,m1.inputs[1]);l.new(fall.outputs[0],m1.inputs[2]);current=m1.outputs[0]
 if q and q['twoViewTexels']>100:
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(d/q['file']),check_existing=True);tx.extension='CLIP';l.new(uv.outputs['UV'],tx.inputs[0]);em=n.new('ShaderNodeEmission');em.inputs[1].default_value=.96
  # Narrow physical mullion modulation adds crisp detail without trying to
  # invent new high-frequency photographed patterns over the source colors.
  mod=n.new('ShaderNodeMixRGB');mod.blend_type='MULTIPLY';mod.inputs[0].default_value=.14;l.new(tx.outputs['Color'],mod.inputs[1]);shade=scalar(n,l,'SUBTRACT',1.,scalar(n,l,'MULTIPLY',mullion,.26));l.new(shade,mod.inputs[2]);l.new(mod.outputs[0],em.inputs[0])
  texGate=n.new('ShaderNodeValue');texGate.name='1266 fixed source radiance';texGate.outputs[0].default_value=0.;w=scalar(n,l,'MULTIPLY',tx.outputs['Alpha'],texGate.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(current,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);current=mix.outputs[0]
 l.new(current,out.inputs['Surface']);switches.append((gate,texGate,em,fg,fall));return ma
def tower(name,V):
 V=np.asarray(V);K=len(V);verts=[];faces=[];UV=[];mats=[]
 for i in range(K):
  j=(i+1)%K;a,b=V[i],V[j];k0=len(verts);verts.extend([(float(a[0]),float(-a[1]),bottom),(float(b[0]),float(-b[1]),bottom),(float(b[0]),float(-b[1]),top),(float(a[0]),float(-a[1]),top)]);faces.append([k0,k0+1,k0+2,k0+3]);UV.append([(0,0),(1,0),(1,1),(0,1)]);mats.append(face_mat(name,i,float(np.linalg.norm(b-a))))
 start=len(verts);verts.extend([(float(z[0]),float(-z[1]),top)for z in V]);faces.append(list(range(start,start+K)));UV.append([(0,0)]*K);mats.append(face_mat(name,K,1.,roof=True))
 me=bpy.data.meshes.new('1266 Raffles '+name+' mapped source-fit footprint');me.from_pydata(verts,[],faces);me.update();o=bpy.data.objects.new('1266 Raffles '+name+' tower',me);bpy.context.collection.objects.link(o);objects.append(o);u=me.uv_layers.new(name='physical façade bay UV')
 for i,(fa,uv) in enumerate(zip(me.polygons,UV)):
  me.materials.append(mats[i]);fa.material_index=i
  for j,xy in zip(fa.loop_indices,uv):u.data[j].uv=xy
tower('east',r['east']);tower('west',r['west'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);show=os.getenv('BUND_RAFFLES_VISIBLE','1')=='1'
 for o in objects:o.hide_render=not show
 for gate,tex,em,fg,fall in switches:
  gate.outputs[0].default_value={'day':0.,'dusk':.85,'night':1.}.get(m,0.)
  fg.outputs[0].default_value={'day':0.,'dusk':.86,'night':.58}.get(m,0.);fall.inputs[1].default_value=.58 if m=='night' else .98
  if tex:tex.outputs[0].default_value={'day':0.,'dusk':.96,'night':.73}.get(m,0.);em.inputs[1].default_value=.75 if m=='night' else .99
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-raffles-1266-public.json').write_text(json.dumps({'towers':len(objects),'publishedHeightM':263,'publishedFloorCount':50,'sourceSupportedFaces':len(lookup),'sourceTexels':info['twoViewSupportedTotal'],'limits':'East OSM exact footprint, west inferred source/parcel fit. Glass grid physically modeled, source fixed higher-contrast upper/middle dusk colors and source-derived lower palette, day and night appearance partly inferred. Actual 3D render tests required.'},indent=2));print('1266 Raffles towers prepared',len(objects),flush=True)
