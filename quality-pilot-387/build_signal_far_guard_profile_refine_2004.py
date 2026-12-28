"""Refine only the new CP1002 guard using three rectified training views.
Observed solid stone base, thick dark top cap, four main uprights and thin
horizontal members. Exact measured endpoints/base support from prior fit;
profile thickness/depth inferred, not a safety-rated structure."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text());s=bpy.context.scene
top=np.array([D[k]['point'] for k in ('topLeft','topRight')]);base=np.array([D[k]['point'] for k in ('baseLeft','baseRight')]);W=lambda p:Vector((p[0],-p[2],p[1]))
old=[o for o in s.objects if o.name.startswith('2003 far guard ')]
assert len(old)==12,len(old)
for o in old:bpy.data.objects.remove(o,do_unlink=True)
metal=bpy.data.materials.new('2004 source profile black coated ferric guard');metal.use_nodes=True;bs=metal.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.018,.023,.027,1);bs.inputs['Metallic'].default_value=.55;bs.inputs['Roughness'].default_value=.44
stone=bpy.data.materials.new('2004 source profile weathered granite base');stone.use_nodes=True;nt=stone.node_tree;bs=nt.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.88
tex=nt.nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=38;tex.inputs['Detail'].default_value=3;tex.inputs['Roughness'].default_value=.7;co=nt.nodes.new('ShaderNodeTexCoord');nt.links.new(co.outputs['Object'],tex.inputs['Vector']);ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.18;ramp.color_ramp.elements[0].color=(.08,.087,.09,1);ramp.color_ramp.elements[1].position=.82;ramp.color_ramp.elements[1].color=(.21,.225,.23,1);nt.links.new(tex.outputs['Fac'],ramp.inputs['Fac']);nt.links.new(ramp.outputs['Color'],bs.inputs['Base Color']);b=nt.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.22;b.inputs['Distance'].default_value=.0012;nt.links.new(tex.outputs['Fac'],b.inputs['Height']);nt.links.new(b.outputs['Normal'],bs.inputs['Normal'])
created=[]
def at(t,f):
 # Retain source top horizontal line; interpolate measured base elevation.
 p=top[0]*(1-t)+top[1]*t;h=base[0,1]*(1-t)+base[1,1]*t
 return W(np.array([p[0],h+f*(p[1]-h),p[2]]))
span=at(1,0)-at(0,0);along=span.copy();along.z=0;along.normalize();normal=Vector((-along.y,along.x,0));up=Vector((0,0,1))
def beam(a,b,w,d,mat,name):
 v=b-a;length=v.length
 bpy.ops.mesh.primitive_cube_add(size=1,location=(a+b)*.5);o=bpy.context.object;o.name=name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.dimensions=(w,d,length);o.data.materials.append(mat);created.append(o)
def rod(a,b,r,mat,name):
 v=b-a;bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=r,depth=v.length,location=(a+b)*.5);o=bpy.context.object;o.name=name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(mat);created.append(o)
# The observed lower strip is a solid continuous stone plinth, not open rail.
v=[]
for t in (0,1):
 for f in (0,.30):
  for n in (-.155,.155):v.append(tuple(at(t,f)+n*normal))
m=bpy.data.meshes.new('2004 source profile continuous stone plinth mesh');m.from_pydata(v,[],[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]);m.update()
o=bpy.data.objects.new('2004 source profile far guard stone plinth',m);s.collection.objects.link(o);m.materials.append(stone);created.append(o)
# Broad, slightly rounded top member; its visible dark bar is centered near
# f=.92 in all three fitting rectifications, not exactly on the outer edge.
beam(at(0,.935),at(1,.935),.10,.10,metal,'2004 source profile far guard top member')
# Four thicker main posts at the observed roughly one-third spacings.
for j,t in enumerate((.025,.33,.65,.975)):
 for k,(h0,h1) in enumerate(zip((.30,.50,.72),(.50,.72,.935))):
  shift=lambda f:.045*np.sin(np.pi*(f-.30)/.635)
  beam(at(t,h0)+normal*shift(h0),at(t,h1)+normal*shift(h1),.12,.08,metal,f'2004 source profile far guard post {j+1} section {k+1}')
# Thin horizontal bars inferred from repeated dark lines in the rectified photos.
for j,f in enumerate((.40,.48,.56,.64,.72,.80,.87)):
 rod(at(0,f),at(1,f),.009,metal,f'2004 source profile far guard slim member {j+1}')
mode=sys.argv[-1];rep={'sourceProfileFitViews':3,'sameMeasuredEndpoints':True,'solidPlinthFractionOfHeight':.30,'topMemberCenterFraction':.935,'mainUprights':4,'slimHorizontalMembers':7,'createdParts':len(created),'limits':'Visible source profile informs dark top cap, solid granite base, four main posts and repeated horizontal members. Cross-section, curvature and stone grain are inferred, no real safety certification or physical engineering.'}
(R/f'northern-upper-deck-far-guard-profile-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-far-guard-profile-2004-trial.blend'),compress=False)
