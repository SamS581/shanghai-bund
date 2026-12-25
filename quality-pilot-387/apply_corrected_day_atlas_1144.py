"""Apply the actual 1143 day photo atlas on corrected modeled quads.
Fixed UV per face, source-appearance radiance where cross-station support
exists, previous physical/1142 projection fallback where not observed.
No change to the mesh topology, dusk or night. Observed pixels only.
"""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';root=p/'north-context-1016';d=root/'joint-bank-1091';atlas=d/'corrected-day-atlas-1143';r=json.load(open(atlas/'report-1143-private.json'));G=json.load(open(d/'geometry-1091-private.json'));G0=json.load(open(root/'actual-north-context-1029-private.json'));groups={}
for q in r['faces']:groups.setdefault(q['object'],[]).append(q)
rows=[]
for name,faces in groups.items():
 o=bpy.data.objects[name];o.data=o.data.copy();me=o.data;orig=[q.material_index for q in me.polygons];new=orig.copy();uv=me.uv_layers.new(name='1144 corrected real day atlas UV');count=0
 for q in faces:
  fi=q['face'];poly=me.polygons[fi];assert set(int(i) for i in poly.vertices)==set(q['vertexIndices']),(name,fi)
  old=me.materials[orig[fi]]
  if not old or not old.use_nodes:continue
  mc=old.copy();mc.name=f"1144 observed fixed day {q['objectId']}:{fi}";n=mc.node_tree.nodes;l=mc.node_tree.links;output=next(t for t in n if t.type=='OUTPUT_MATERIAL');assert output.inputs['Surface'].is_linked
  base=output.inputs['Surface'].links[0].from_socket
  VV=np.asarray(G.get(str(q['objectId']),G0[q['objectId']])['V']);P=np.asarray(q['cornersWorld']);uvs=[(0,0),(1,0),(1,1),(0,1)]
  for li in poly.loop_indices:
   vi=me.loops[li].vertex_index;j=int(np.argmin(np.linalg.norm(P-VV[vi],axis=1)));assert np.linalg.norm(P[j]-VV[vi])<.01
   uv.data[li].uv=uvs[j]
  tex=n.new('ShaderNodeTexImage');tex.name='1144 actual day consensus';tex.image=bpy.data.images.load(str(atlas/q['texture']),check_existing=True);tex.extension='CLIP';tex.interpolation='Linear';t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;l.new(t.outputs[0],tex.inputs[0]);em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(tex.outputs['Color'],em.inputs[0]);m=n.new('ShaderNodeMixShader');alpha=n.new('ShaderNodeMath');alpha.operation='MULTIPLY';alpha.inputs[1].default_value=.92;l.new(tex.outputs['Alpha'],alpha.inputs[0]);l.new(alpha.outputs[0],m.inputs[0]);l.new(base,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],output.inputs['Surface'])
  mi=len(me.materials);me.materials.append(mc);new[fi]=mi;count+=1
 if count:rows.append((o,orig,new,count))
assert sum(q[3] for q in rows)==r['qualifiedFaces']
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o,old,new,_ in rows:o.data.polygons.foreach_set('material_index',new if mode=='day' else old);o.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
report={'objects':len(rows),'faces':sum(q[3] for q in rows),'observedSourceTexels':r['observedSourceTexels'],'inferredTexels':0,'mode':'fixed public day appearance atlas over corrected projection/physical fallback; reversible','limits':'Actual observed display colors only where cross-station and modeled visibility support. Not measured diffuse albedo, unsupported surfaces retained. Actual registered reserve and translated eye-height render tests required.'};(atlas/'scene-1144-public.json').write_text(json.dumps(report,indent=2));print('1144 fixed day atlas',report,flush=True)
