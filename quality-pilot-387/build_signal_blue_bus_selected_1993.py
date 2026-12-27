"""Source-informed representative blue bus and fuller flower row; retain
qualified CP984 stone (source-color trial regressed). Only fully overlapping
generic car instances are hidden, no destructive source geometry changes."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
# Keep the qualified CP984 curb/stone; append only the fuller flowers.
name='1993 source-inspired dense red planter flowers'
with bpy.data.libraries.load(str(O/'signal-dusk-lower-plaza-curb-flower-detail-1993-trial.blend'),link=False)as (src,dst):
 assert name in src.objects;dst.objects=[name]
s.collection.objects.link(dst.objects[0])
# Source-selected representative road position and whole generic vehicle roots.
D=np.load(O/'blue-transit-source-placement-private.npz');ctr=D['center'];F=D['forward'];R=D['right'];fit=D['grade'];L,W,H=D['dimensions'];up=np.array([0.,1.,0.])
def w(v):return Vector((v[0],-v[2],v[1]))
replace=json.load(open(O/'blue-transit-replace-proxies-private.json'))['replaceWholeGenericRoots']
for n in replace:
 o=s.objects[n];assert o.type=='EMPTY';o.hide_render=True;o.hide_set(True)
before=set(bpy.data.objects);asset=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988/mint-city-transit-bus.glb';bpy.ops.import_scene.gltf(filepath=str(asset));new=[o for o in bpy.data.objects if o not in before and o.type=='MESH'];assert len(new)==1
o=new[0];o.name='1993 CC0 representative blue city transit bus';P=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);lo=P.min(0);hi=P.max(0);dim=hi-lo;mid=(lo+hi)/2
F2=F+up*fit[0];R2=R+up*fit[1]
# GLTF import source front at local -Y (standalone visual audit).
M=np.column_stack([np.array(w(R2))*W/dim[0],-np.array(w(F2))*L/dim[1],np.array(w(up))*H/dim[2]])
origin=np.array(w(ctr))-M@np.array([mid[0],mid[1],lo[2]]);T=Matrix.Identity(4)
for x in range(3):
 for y in range(3):T[x][y]=M[x,y]
 T[x][3]=origin[x]
o.matrix_world=T@o.matrix_world
# Source asset already light blue/white; a selective blue-panel tint produces
# richer observed blue, retaining dark glazing and white roof.
for m in o.data.materials:
 n=m.node_tree.nodes;l=m.node_tree.links;b=next(x for x in n if x.type=='BSDF_PRINCIPLED');src=b.inputs['Base Color'].links[0].from_socket
 sep=n.new('ShaderNodeSeparateColor');l.new(src,sep.inputs[0]);sub=n.new('ShaderNodeMath');sub.operation='SUBTRACT';l.new(sep.outputs['Blue'],sub.inputs[0]);l.new(sep.outputs['Red'],sub.inputs[1]);ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.025;ramp.color_ramp.elements[1].position=.18;l.new(sub.outputs[0],ramp.inputs[0]);mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[2].default_value=(.25,.55,.88,1);l.new(ramp.outputs[0],mul.inputs[0]);l.new(src,mul.inputs[1]);l.new(mul.outputs[0],b.inputs['Base Color'])
bpy.context.view_layer.update();rep={'limits':'Representative static city bus generated CC0 asset, approximate source fit and audited vacant road after two entire generic proxy roots hidden. Source timing not reconstructed. Retained CP984 paving; extra photo-color trial not selected. Fuller modeled flowers separate.','license':'CC0','source':'https://mint.gg/free-3d-models/city-transit-bus','dimensionsM':[float(L),float(W),float(H)],'replacedProxyCount':len(replace),'triangleCount':len(o.data.polygons)}
(O/'blue-transit-flower-trial-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-flowers-bluebus-1993-trial.blend'))
