"""One fixed world-space diffuse gain map shared by audited upper-path
material slots. Existing geometry, UV detail, normal, roughness and nav
unchanged. All private atlas data loaded at runtime."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'upper-path-spatial-gain-atlas-private.json'));o=bpy.data.objects[D['objectName']];m=o.data;before=hashlib.sha256(np.asarray([tuple(v.co)for v in m.vertices],dtype='<f4').tobytes()).hexdigest()
 group=bpy.data.node_groups.new('2004 measured upper path spatial diffuse gain','ShaderNodeTree');group.interface.new_socket(name='Gain',in_out='OUTPUT',socket_type='NodeSocketColor');N=group.nodes;L=group.links;out=N.new('NodeGroupOutput');geo=N.new('ShaderNodeNewGeometry');sep=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sep.inputs[0]);lo=D['worldMin'];hi=D['worldMax']
 def math(op,a,b):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,q in enumerate((a,b)):
   if isinstance(q,(float,int)):n.inputs[i].default_value=q
   else:L.new(q,n.inputs[i])
  return n.outputs[0]
 x=math('DIVIDE',math('SUBTRACT',sep.outputs['X'],lo[0]),hi[0]-lo[0]);y=math('SUBTRACT',1.,math('DIVIDE',math('SUBTRACT',sep.outputs['Y'],lo[1]),hi[1]-lo[1]));co=N.new('ShaderNodeCombineXYZ');L.new(x,co.inputs['X']);L.new(y,co.inputs['Y'])
 im=bpy.data.images.load(str(R/'upper-path-spatial-gain-atlas-private.png'),check_existing=True);im.colorspace_settings.name='Non-Color';im.pack();t=N.new('ShaderNodeTexImage');t.image=im;t.extension='EXTEND';L.new(co.outputs[0],t.inputs['Vector']);v=N.new('ShaderNodeVectorMath');v.operation='SCALE';v.inputs['Scale'].default_value=D['encodingScale'];L.new(t.outputs['Color'],v.inputs[0]);L.new(v.outputs['Vector'],out.inputs['Gain'])
 changed=0;copies={}
 for slot in o.material_slots:
  old=slot.material
  if old is None or old.name not in D['materials'] or not old.use_nodes:continue
  if old.name not in copies:
   mat=old.copy();mat.name=old.name+' calibrated continuous spatial gain';N=mat.node_tree.nodes;L=mat.node_tree.links;g=N.new('ShaderNodeGroup');g.node_tree=group
   for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
    c=p.inputs['Base Color'];mul=N.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;L.new(g.outputs['Gain'],mul.inputs[2])
    if c.is_linked:L.new(c.links[0].from_socket,mul.inputs[1])
    else:mul.inputs[1].default_value=c.default_value
    L.new(mul.outputs[0],c)
   copies[old.name]=mat
  slot.link='OBJECT';slot.material=copies[old.name];changed+=1
 assert changed>0 and before==hashlib.sha256(np.asarray([tuple(v.co)for v in m.vertices],dtype='<f4').tobytes()).hexdigest()
 return dict(changedSlots=changed,weightedAreaM2=D['weightedAreaM2'],geometryChanged=False,limits=D['limits'])
