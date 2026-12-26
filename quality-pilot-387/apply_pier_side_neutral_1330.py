"""Neutral continuous gray granite on the actual pier sides and cap;
same underlying stone reflectance on horizontal and vertical faces lets
physical sky illumination create the observed lighter cap. Preserve measured
front photographs and separately tested maintenance panel. Day-only trial."""
import bpy,os,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320';A=json.load(open(p/'measure-1320-public.json'));c=np.asarray(A['paletteSRGB']['body']);c=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);c=np.clip(c*2.30,.04,.23)
ma=bpy.data.materials.new('1330 neutral granite cap and sides actual source palette');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.78;bs.inputs['Metallic'].default_value=0.
P=n.new('ShaderNodeNewGeometry');no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=37.;no.inputs['Detail'].default_value=2.8;no.inputs['Roughness'].default_value=.62;l.new(P.outputs['Position'],no.inputs['Vector']);ca=n.new('ShaderNodeMixRGB');l.new(no.outputs['Fac'],ca.inputs[0]);ca.inputs[1].default_value=tuple(c*.79)+(1.,);ca.inputs[2].default_value=tuple(c*1.23)+(1.,);l.new(ca.outputs[0],bs.inputs['Base Color']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.14;bump.inputs['Distance'].default_value=.003;l.new(no.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
rows=[]
for ob in bpy.data.objects:
 if ob.type!='MESH' or not ob.name.startswith(('493 stone cap','493 lamp anchored inferred pier','493 measured pier')):continue
 ob.data=ob.data.copy();me=ob.data;old=[q.material_index for q in me.polygons];iscap='stone cap' in ob.name;faces=[q.index for q in me.polygons if iscap or q.index!=0]
 if not faces:continue
 ix=len(me.materials);me.materials.append(ma);rows.append((ob,old,faces,ix))
assert len(rows)>40,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 for ob,old,faces,ix in rows:
  for i in faces:ob.data.polygons[i].material_index=old[i]
 prev(m)
 if m=='day' and os.getenv('BUND_PIER_SIDE_NEUTRAL','0')=='1':
  for ob,old,faces,ix in rows:
   for i in faces:ob.data.polygons[i].material_index=ix
   ob.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'access-panel-1328/scene-1330-public.json').write_text(json.dumps({'objects':len(rows),'sideCapFaces':sum(len(q[2]) for q in rows),'estimatedPhysicalBaseLinearRGB':c.tolist(),'limits':'Same neutral stone reflectance on cap/sides, source palette and inferred fine grain. No front face or other mode changed; actual comparison required.'},indent=2));print('1330 neutral side/cap objects',len(rows),flush=True)
