"""Independent direct-route dusk source lights on actual fixed low-bank model
faces. Preserve existing surfaces and day mode; no billboard. Night optional
representative lighting inferred from dusk, not measured nighttime photometry.
Check authored world face matches each baked plane when mode is applied."""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-native-low-lights-1183';A=d/'atlas-1184';D=json.load(open(d/'native-low-lights-1183-private.json'));R=json.load(open(A/'report-1184-public.json'));modes=set(os.getenv('BUND_LOW_LIGHT_MODES','dusk').split(','));created=[];power=[];rows=[]
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
for q in R['rows']:
 f=D['faces'][str(q['faceKey'])];o=bpy.data.objects.get(q['object'])
 if not o or o.type!='MESH':continue
 P=np.array(f['A']);T=np.array(f['T']);N=np.array(f['N']);P=P.copy();P[1]=f['y0'];w=f['widthM'];h=f['y1']-f['y0'];S=P+N*.045;corners=[S,S+T*w,S+T*w+[0,h,0],S+[0,h,0]]
 name=f'1185 native low bank source light face {q["faceKey"]}';me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in corners],[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='1185 fixed metric source UV')
 for li,co in zip(me.polygons[0].loop_indices,[(0,0),(1,0),(1,1),(0,1)]):uv.data[li].uv=co
 ob=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(ob);ob.hide_render=True;ob.hide_viewport=True;ob.visible_shadow=False
 mat=bpy.data.materials.new(name);mat.use_nodes=True;me.materials.append(mat);n=mat.node_tree.nodes;n.clear();l=mat.node_tree.links;out=n.new('ShaderNodeOutputMaterial');uvn=n.new('ShaderNodeUVMap');uvn.uv_map=uv.name;tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(A/q['texture']),check_existing=True);tex.extension='CLIP';tex.interpolation='Linear';l.new(uvn.outputs[0],tex.inputs[0]);m=n.new('ShaderNodeMath');m.operation='MULTIPLY';l.new(tex.outputs['Alpha'],m.inputs[0]);gate=n.new('ShaderNodeValue');gate.outputs[0].default_value=0.;l.new(gate.outputs[0],m.inputs[1]);em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.;trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');l.new(m.outputs[0],mix.inputs[0]);l.new(trans.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 created.append((ob,o,f,gate,em));rows.append({'faceKey':q['faceKey'],'object':q['object'],'cells':q['cells']})
assert len(created)==len(R['rows'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(which):
 prev(which);used=[];invalid=[];enabled=which in modes
 for ob,src,f,gate,em in created:
  ref=np.array(f['cornersWorld']);poly=src.data.polygons[f['face']];actual=np.array([src.matrix_world@src.data.vertices[i].co for i in poly.vertices])[:,[0,2,1]]*[1,1,-1]
  dist=float(np.max(np.min(np.linalg.norm(actual[:,None,:]-ref[None,:,:],axis=-1),axis=1)))
  on=enabled and dist<.16 and not src.hide_render;ob.hide_render=not on;ob.hide_viewport=not on
  if on:used.append(ob.name)
  elif enabled:invalid.append({'name':ob.name,'cornerErrorM':dist})
  gate.outputs[0].default_value=.90 if which=='dusk' else .92 if which=='night' else 0.
  em.inputs['Strength'].default_value=.97 if which=='dusk' else 1.25 if which=='night' else 0.
 (A/f'actual-mode-{which}-1185-public.json').write_text(json.dumps({'mode':which,'eligibleFaces':len(used),'skippedNonmatchingGeometry':invalid,'limits':'Direct source colors for dusk, inferred representative night light state. Fixed world geometry and no source projection on mismatched geometry.'},indent=2));print('1185 enabled',which,len(used),'skip',len(invalid),flush=True)
bpy.app.driver_namespace['apply_selected_923']=mode
print('1185 created',len(created),'fixed surface light atlases',flush=True)
