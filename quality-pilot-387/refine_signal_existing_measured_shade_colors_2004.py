"""Dusk-only bounded material correction of two ray-confirmed pre-existing
opal shades. Source photographs show distinctly luminous pale yellow rather
than grey-white. No positions, energy objects, geometry or other shades changed."""
import bpy,json,sys
from pathlib import Path
def apply_shades(gradient=False):
 targets=[('1712 measured B opal shade','1712 opal tapered shade (dusk/night enabled separately)'),('1743 C grounded pole-shade','1743 opal tapered shade (dusk/night enabled separately)')]
 report=[]
 for object_name,material_name in targets:
  obj=bpy.data.objects[object_name];assert obj.type=='MESH'
  slots=[j for j,m in enumerate(obj.data.materials)if m and m.name==material_name];assert slots
  # Only the actual shade-bearing mesh receives copy; do not modify material shared by other fixtures.
  if obj.data.users>1: obj.data=obj.data.copy()
  prior=bpy.data.materials[material_name];mat=prior.copy();mat.name='2004 source luminous dusk shade '+object_name
  p=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
  old={'base':list(p.inputs['Base Color'].default_value),'emission':list(p.inputs['Emission Color'].default_value),'strength':float(p.inputs['Emission Strength'].default_value)}
  assert abs(old['strength']-.25)<.01, 'Dusk prior required'
  p.inputs['Base Color'].default_value=(.68,.75,.24,1);p.inputs['Emission Color'].default_value=(.94,1.,.20,1);p.inputs['Emission Strength'].default_value=.72
  if gradient:
   vv=[obj.matrix_world@obj.data.vertices[k].co for face in obj.data.polygons if face.material_index in slots for k in face.vertices]
   z0,z1=min(v.z for v in vv),max(v.z for v in vv);assert .2<z1-z0<1.5
   nd=mat.node_tree.nodes;ln=mat.node_tree.links;g=nd.new('ShaderNodeNewGeometry');z=nd.new('ShaderNodeSeparateXYZ');ln.new(g.outputs['Position'],z.inputs[0]);mp=nd.new('ShaderNodeMapRange');mp.clamp=True;mp.inputs['From Min'].default_value=z0;mp.inputs['From Max'].default_value=z1;ln.new(z.outputs['Z'],mp.inputs['Value'])
   r=nd.new('ShaderNodeValToRGB');r.name='2004 vertical opal diffuser tint';r.color_ramp.interpolation='LINEAR'
   e=r.color_ramp.elements;e[0].position=0.;e[0].color=(1.,.96,.21,1);e[1].position=1.;e[1].color=(1.,1.,.84,1)
   e.new(.65).color=(1.,.96,.27,1);e.new(.87).color=(1.,1.,.68,1)
   ln.new(mp.outputs['Result'],r.inputs['Fac']);ln.new(r.outputs['Color'],p.inputs['Emission Color']);p.inputs['Base Color'].default_value=(.70,.69,.27,1.)
  for j in slots:obj.data.materials[j]=mat
  report.append({'object':object_name,'prior':old,'revised':{'base':list(p.inputs['Base Color'].default_value),'emission':list(p.inputs['Emission Color'].default_value),'strength':float(p.inputs['Emission Strength'].default_value)},'changedMaterialSlots':len(slots)})
 return {'shades':report,'geometryChanged':False,'mode':'dusk','verticalDiffuserGradient':bool(gradient),'limits':'Source display-referred color, not measured photometric intensity; trial changes only two explicitly ray-confirmed dusk shade meshes.'}
if __name__=='__main__':
 report=apply_shades(gradient="--gradient" in sys.argv);print(json.dumps(report),flush=True)
 if '--save-as' in sys.argv:
  out=Path(sys.argv[sys.argv.index('--save-as')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
