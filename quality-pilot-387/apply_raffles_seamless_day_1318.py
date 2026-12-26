"""Day-only coherent physical Raffles curtain walls. Fixed source-derived
57.5 band rhythm and per-tower/face palette; modest native relative detail,
not absolute photographic radiance. No hard atlas rectangles or source
foreground ghost fragments. Preserve original dusk/night maps and topology."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/aia-raffles-day-1287';d=p/'relative-detail-1317';A=json.load(open(d/'relative-1317-public.json'));G=json.load(open(p.parent/'lot91-1227/raffles-1246-private.json'));rows={(r['tower'],r['face']):r for r in A['rows']};freq=A['sourceBandRepeatCount'];gates=[];report=[]
def lin(c):
 a=np.asarray(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
for ob in bpy.data.objects:
 if not ob.name.startswith('1266 Raffles ') or ob.type!='MESH':continue
 tower='east' if 'east' in ob.name else 'west' if 'west' in ob.name else None
 if tower is None:continue
 V0=np.asarray(G[tower]);ob.data=ob.data.copy()
 for i,ma0 in enumerate(list(ob.data.materials)):
  if not ma0 or not ma0.use_nodes or not ma0.name.startswith('1266 '+tower+' face '):continue
  face=int(ma0.name.split('face ')[-1].split('.')[0]);q=rows.get((tower,face));ps=[f for f in ob.data.polygons if f.material_index==i]
  if not ps or face>=len(V0) or any(len(f.vertices)!=4 for f in ps):continue
  # Per-face independently supported source palette but shrink towards
  # per-tower palette so nearby faces never become disconnected patches.
  pal=A['palettesByTower'][tower]
  if q:pal={k:(.70*np.asarray(pal[k])+.30*np.asarray(q['perFacePaletteSRGB'][k])).tolist() for k in pal}
  m=ma0.copy();ob.data.materials[i]=m;m.name='1318 physical day '+tower+' face '+str(face);n=m.node_tree.nodes;l=m.node_tree.links;o=next(z for z in n if z.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
  uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y'];L=float(np.linalg.norm(V0[(face+1)%len(V0)]-V0[face]));cols=max(2,round(L/2.25));uf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',U,cols));vf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',V,float(freq)));h=sc(n,l,'LESS_THAN',vf,.135);v=sc(n,l,'MULTIPLY',sc(n,l,'LESS_THAN',uf,.045),.45);pat=sc(n,l,'MAXIMUM',h,v)
  # Native photos show prominent pale slab strips, darker reflective glass.
  # Relative material estimates only, preserve physical sun/sky response.
  low=.77*lin(pal['dark'])+.23*lin(pal['mid']);high=.25*lin(pal['mid'])+.75*lin(pal['lit'])
  bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Metallic'].default_value=.10;bs.inputs['Roughness'].default_value=.31;bs.inputs['IOR'].default_value=1.48;bs.inputs['Specular IOR Level'].default_value=.46
  cc=n.new('ShaderNodeMixRGB');l.new(pat,cc.inputs[0]);cc.inputs[1].default_value=tuple(low*.87)+(1.,);cc.inputs[2].default_value=tuple(np.minimum(high*1.05,.85))+(1.,);l.new(cc.outputs[0],bs.inputs['Base Color'])
  if q:
   im=bpy.data.images.load(str(d/q['file']),check_existing=True);im.colorspace_settings.name='Non-Color';tn=n.new('ShaderNodeTexImage');tn.image=im;tn.extension='EXTEND';l.new(uv.outputs['UV'],tn.inputs[0]);scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=2.;l.new(tn.outputs['Color'],scale.inputs[0]);mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;l.new(cc.outputs[0],mul.inputs[1]);l.new(scale.outputs[0],mul.inputs[2]);l.new(mul.outputs[0],bs.inputs['Base Color'])
  gate=n.new('ShaderNodeValue');gate.name='1318 seamless day gate';gate.outputs[0].default_value=0.;mix=n.new('ShaderNodeMixShader');l.new(gate.outputs[0],mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(bs.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],o.inputs['Surface']);gates.append(gate);report.append({'tower':tower,'face':face,'relativeSourceTexels':q['featheredTexels'] if q else 0})
assert len(gates)>12
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for g in gates:g.outputs[0].default_value=float(m=='day' and os.getenv('BUND_RAFFLES_SEAMLESS','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1318-public.json').write_text(json.dumps({'materials':report,'totalRelativeSourceTexels':sum(q['relativeSourceTexels'] for q in report),'sourceBandRepeatCount':freq,'limits':'Fixed 3D façade bands and source-inferred relative color detail, no emissive patch, isolated day mode. Actual reserve and walk comparison required.'},indent=2));print('1318 physical Raffles seamless day',len(gates),flush=True)
