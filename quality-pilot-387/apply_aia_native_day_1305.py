"""AIA as-built source-informed physical glass and upper visible UV.
Unknown sides receive restrained material inferred from real training source
palette. All other lighting modes remain on the earlier material."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/aia-day-1294/day-atlas-1304';A=json.load(open(p/'atlas-1304-public.json'));rows={z['face']:z for z in A['rows']};palette=A['observedFacadePaletteSRGB'];gates=[];report=[]
def lin(c):
 a=np.asarray(c);return tuple(float(z) for z in np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4))
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=x
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
for ob in bpy.data.objects:
 if not ob.name.startswith('1263 mapped intermediate tower') or ob.type!='MESH':continue
 ob.data=ob.data.copy()
 for i,ma0 in enumerate(list(ob.data.materials)):
  if not ma0 or not ma0.use_nodes or not ma0.name.startswith('1263 mapped intermediate facade '):continue
  face=int(ma0.name.rsplit(' ',1)[-1].split('.')[0]);q=rows.get(face);ps=[f for f in ob.data.polygons if f.material_index==i]
  if not ps or any(len(f.vertices)!=4 for f in ps):continue
  m=ma0.copy();ob.data.materials[i]=m;m.name=f'1305 native day AIA face {face}';n=m.node_tree.nodes;l=m.node_tree.links;o=next(z for z in n if z.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
  uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y'];edge=ob.data.vertices[ps[0].vertices[1]].co-ob.data.vertices[ps[0].vertices[0]].co;L=max(1,float(np.linalg.norm(edge)))
  # Fine but subdued seam rhythm from curtain wall visual references; no
  # exact architectural schedule inferred. Avoid unrealistic thick white bands.
  col=max(2,round(L/1.65));uf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',U,col));vf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',V,44.));pat=sc(n,l,'MAXIMUM',sc(n,l,'LESS_THAN',uf,.055),sc(n,l,'MULTIPLY',sc(n,l,'LESS_THAN',vf,.08),.65))
  bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Metallic'].default_value=.42;bs.inputs['Roughness'].default_value=.30;bs.inputs['IOR'].default_value=1.47
  colm=n.new('ShaderNodeMixRGB');l.new(pat,colm.inputs[0]);colm.inputs[1].default_value=tuple(np.asarray(lin(palette['dark']))*.84)+(1.,);colm.inputs[2].default_value=tuple(np.asarray(lin(palette['lit']))*.76)+(1.,);l.new(colm.outputs[0],bs.inputs['Base Color']);cur=bs.outputs[0]
  if q:
   tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(p/q['file']),check_existing=True);tex.extension='CLIP';l.new(uv.outputs['UV'],tex.inputs[0]);em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.93
   # Source view color includes haze; modestly mix only corroborated alpha.
   alpha=sc(n,l,'MULTIPLY',tex.outputs['Alpha'],.62);mix=n.new('ShaderNodeMixShader');l.new(alpha,mix.inputs[0]);l.new(cur,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);cur=mix.outputs[0]
  g=n.new('ShaderNodeValue');g.name='1305 native day gate';g.outputs[0].default_value=0.;gates.append(g);mix=n.new('ShaderNodeMixShader');l.new(g.outputs[0],mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(cur,mix.inputs[2]);l.new(mix.outputs[0],o.inputs['Surface']);report.append({'face':face,'sourceTexels':q['corroboratedTexels'] if q else 0})
assert gates
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for g in gates:g.outputs[0].default_value=float(m=='day' and os.getenv('BUND_AIA_NATIVE_DAY','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1305-public.json').write_text(json.dumps({'materials':report,'sourceTexels':sum(z['sourceTexels'] for z in report),'limits':'Fixed geometry; real upper-day source-facing partial texture only. Unknown orientations physically modeled from training palette. Day only, no change dusk/night; appearance tests required.'},indent=2));print('1305 AIA native day material candidates',len(gates),flush=True)
