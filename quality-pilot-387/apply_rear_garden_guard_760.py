"""Inferred physical rear stone parapet, narrow dark horizontal profiles
and lighter coping. Alignment guided by photographed rear border and
triangulated mounting location; dimensions approximate. After 751/756."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/central-garden-747';D=np.load(p/'rear-guard-profile-760-private.npz');pr=D['profile']
def material(name,lo,hi,rough=.8,metal=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;t=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=72.;noise.inputs['Detail'].default_value=3;l.new(t.outputs['Object'],noise.inputs['Vector']);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(*lo,1);r.color_ramp.elements[1].color=(*hi,1);l.new(noise.outputs['Fac'],r.inputs[0]);l.new(r.outputs['Color'],b.inputs['Base Color']);return m
stone=material('760 fine rear stone analogue',(.11,.105,.108),(.25,.24,.24));cap=material('760 pale coping analogue',(.19,.19,.19),(.35,.34,.34));metal=material('760 dark inset horizontal trim',(.018,.018,.019),(.05,.054,.057),.49,.42)
V=[];F=[];I=[]
# profile relative to measured mounting point y; top cap above it slightly.
# Existing bed low behind seat; rear wall front side not within walkable area.
def strip(xoff0,xoff1,lo,hi,i):
 for a,b in zip(pr[:-1],pr[1:]):
  za,xa,ga,ha=a;zb,xb,gb,hb=b;k=len(V)
  V.extend([(xa+xoff0,-za,ga+ha+lo),(xb+xoff0,-zb,gb+hb+lo),(xb+xoff0,-zb,gb+hb+hi),(xa+xoff0,-za,ga+ha+hi),(xa+xoff1,-za,ga+ha+lo),(xb+xoff1,-zb,gb+hb+lo),(xb+xoff1,-zb,gb+hb+hi),(xa+xoff1,-za,ga+ha+hi)])
  F.extend([(k,k+3,k+2,k+1),(k+4,k+5,k+6,k+7),(k+3,k+7,k+6,k+2),(k,k+1,k+5,k+4)]);I.extend([i]*4)
strip(.06,-.28,-1.29,-.13,0);strip(.12,-.34,-.15,.02,1)
for h in [-.30,-.19]:strip(.105,.040,h-.025,h+.025,2)
mesh=bpy.data.meshes.new('760 continuous rear parapet');mesh.from_pydata(V,[],F);mesh.update();o=bpy.data.objects.new('760 inferred rear planted border parapet',mesh);bpy.context.collection.objects.link(o)
for m in [stone,cap,metal]:mesh.materials.append(m)
for f,i in zip(mesh.polygons,I):f.material_index=i
# Remove sparse patch appearance on seat front: use the coherent physical
# stone material as the candidate; measured photo texture still archived.
m=bpy.data.materials.get('751 photo-supported stone seat')
if m and m.use_nodes:
 q=m.node_tree.nodes.get('751 observed seat dusk')
 if q:q.name='751 disabled patchy observed seat';q.outputs[0].default_value=0.
rep={'lengthM':float(pr[-1,0]-pr[0,0]),'faces':len(F),'estimatedMountingHeightAboveGroundM':float(pr[0,3]),'limits':'Photo-aligned inferred wall profile guided by one measured anchor and bed width. Physical materials and horizontal rail sections analogous, not precise measurements. No selected seat patch texture.'};(p/'scene-760-public.json').write_text(json.dumps(rep,indent=2));print('760',rep,flush=True)
