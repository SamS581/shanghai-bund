"""Actual registered daylight facade appearance on the fixed Raffles 1266
geometry. Native source-facing atlas, feathered edge support. Unknown faces
use physically shaded curtain-wall material with observed palette and
~4.57m facade band rhythm (not an assertion of 57 stories). Preserve prior
dusk/night material; no private source images in code or runtime dependency
outside the fixed derived atlas."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/aia-raffles-day-1287/day-atlas-1291';A=json.load(open(p/'atlas-1291-public.json'));R=json.load(open(p/'rhythm-1292-public.json'));rows={(z['tower'],z['face']):z for z in A['rows']};palette=A['observedFacadePaletteSRGB'];freq=R['medianDetectedRepeats'];gates=[];updated=[]
def lin(c):
 c=np.asarray(c);return tuple(float(z) for z in np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4))+(1.,)
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=x
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
for ob in bpy.data.objects:
 if not ob.name.startswith('1266 Raffles ') or ob.type!='MESH':continue
 tower='east' if 'east' in ob.name else 'west' if 'west' in ob.name else None
 if tower is None:continue
 ob.data=ob.data.copy()
 for i,ma0 in enumerate(list(ob.data.materials)):
  if not ma0 or not ma0.use_nodes or not ma0.name.startswith('1266 '+tower+' face '):continue
  face=int(ma0.name.split('face ')[-1].split('.')[0]);q=rows.get((tower,face));polys=[f for f in ob.data.polygons if f.material_index==i]
  if not polys or any(len(f.vertices)>4 for f in polys):continue # roof
  m=ma0.copy();m.name='1293 day source '+tower+' face '+str(face);ob.data.materials[i]=m;n=m.node_tree.nodes;l=m.node_tree.links;o=next(z for z in n if z.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
  uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y']
  # Existing source clearly has horizontal white curtain-wall strips. Actual
  # inferred pitch from repeated bands, separate from official story count.
  edge=ob.data.vertices[polys[0].vertices[1]].co-ob.data.vertices[polys[0].vertices[0]].co;L=max(1,float(np.linalg.norm(edge)));col=max(2,round(L/2.35))
  uf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',U,col));vf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',V,freq));horizontal=sc(n,l,'LESS_THAN',vf,.14);vertical=sc(n,l,'LESS_THAN',uf,.045)
  pat=sc(n,l,'MAXIMUM',horizontal,sc(n,l,'MULTIPLY',vertical,.65))
  # Blue-grey glass from observed palette; inferred exposure-normalized
  # reflectance, physically shaded with real sky specular response.
  bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Metallic'].default_value=.40;bs.inputs['Roughness'].default_value=.26;bs.inputs['IOR'].default_value=1.48
  cc=n.new('ShaderNodeMixRGB');l.new(pat,cc.inputs[0]);low=np.array(lin(palette['dark']));hi=np.array(lin(palette['lit']));cc.inputs[1].default_value=tuple(low[:3]*.70)+(1.,);cc.inputs[2].default_value=tuple(hi[:3]*.83)+(1.,);l.new(cc.outputs[0],bs.inputs['Base Color']);cur=bs.outputs[0]
  if q:
   tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(p/q['file']),check_existing=True);tex.extension='CLIP';l.new(uv.outputs['UV'],tex.inputs[0])
   em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95
   # Actual camera-consistent source appearance, only observed alpha; all
   # other directions keep physical curtain wall, never camera billboard.
   alpha=sc(n,l,'MULTIPLY',tex.outputs['Alpha'],.76);mix=n.new('ShaderNodeMixShader');l.new(alpha,mix.inputs[0]);l.new(cur,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);cur=mix.outputs[0]
  gate=n.new('ShaderNodeValue');gate.name='1293 native day mode';gate.outputs[0].default_value=0.;gates.append(gate);mix=n.new('ShaderNodeMixShader');l.new(gate.outputs[0],mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(cur,mix.inputs[2]);l.new(mix.outputs[0],o.inputs['Surface'])
  updated.append({'tower':tower,'face':face,'actualSourceTexels':q['corroboratedTexels'] if q else 0})
assert gates
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for g in gates:g.outputs[0].default_value=float(m=='day' and os.getenv('BUND_RAFFLES_NATIVE_DAY','1')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1293-public.json').write_text(json.dumps({'materials':updated,'sourceTexels':sum(z['actualSourceTexels'] for z in updated),'observedRhythmRepeatCount':freq,'publishedStoreys':50,'mode':'day only','limits':'Fixed source day color only where directly corroborated; physically modeled other walls with measured palette and approximate facade band rhythm. Exposure and reflectance estimated; actual render test required.'},indent=2));print('1293 physical day curtain walls',len(updated),flush=True)
