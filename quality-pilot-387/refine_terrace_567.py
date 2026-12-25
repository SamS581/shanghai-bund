"""Correct the visibly too-warm terrace wall and add the documented transverse
end railings. Recalculate floor normals and close joins; all parts outside
the main walk envelope. Experimental until translated view checks."""
import bpy,bmesh,json,numpy as np,math
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=json.load(open(p/'terrace-565-measurements-private.json'));n,s=d['profiles'];zn=(-.84-n['yIntercept'])/n['ySlope'];zs=(-.84-s['yIntercept'])/s['ySlope'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);g=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def inner(z):return 6.55+.36*np.clip((z+58.6)/(zn+58.6),0,1)
def stone(name,lo,hi):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.83
 geo=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=30;noise.inputs['Detail'].default_value=3;noise.inputs['Roughness'].default_value=.8;l.new(geo.outputs['Generated'],noise.inputs['Vector'])
 mp=n.new('ShaderNodeValToRGB');mp.color_ramp.elements[0].position=.23;mp.color_ramp.elements[0].color=(*lo,1);mp.color_ramp.elements[1].position=.76;mp.color_ramp.elements[1].color=(*hi,1);l.new(noise.outputs['Fac'],mp.inputs[0]);l.new(mp.outputs['Color'],bs.inputs['Base Color'])
 bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.15;bump.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 return m
wallmat=stone('567 weathered neutral terrace wall',(.23,.22,.20),(.37,.35,.32));capmat=stone('567 light gray stone coping',(.34,.32,.29),(.49,.47,.43))
def weld(o,flip_floor=False):
 bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-5);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
 if flip_floor:
  bad=[f for f in bm.faces if f.normal.z<-.5]
  if bad:bmesh.ops.reverse_faces(bm,faces=bad)
 bm.to_mesh(o.data);bm.free();o.data.update()
floor=bpy.data.objects['565 physical recessed terrace steps and inferred lower landing'];wall=bpy.data.objects['565 stone inner terrace retaining barrier'];weld(floor,True);weld(wall)
wall.data.materials.clear();wall.data.materials.append(wallmat);wall.data.materials.append(capmat)
for f in wall.data.polygons:f.material_index=int(abs(f.normal.z)>.5)
for o in bpy.data.objects:
 if o.name.startswith('565 ') and 'stair pier' in o.name:
  o.data.materials.clear();o.data.materials.append(capmat if 'cap' in o.name else wallmat)
# Existing granite coping is not a gate. The training views show short black
# cross railings between the end pier and the inner stone barrier.
metal=bpy.data.materials['dark powder-coated iron'];wire=bpy.data.materials['555 galvanized tension cable'];parts=0
def cyl(name,a,b,r,ma):
 global parts;a,b=Vector(a),Vector(b);v=b-a
 bpy.ops.mesh.primitive_cylinder_add(vertices=10,radius=r,depth=v.length,location=(a+b)/2);o=bpy.context.object;o.name='567 terrace '+name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(ma);parts+=1
for label,z,xe in [('north',-56.53,10.88),('south',-92.43,10.74)]:
 x0=float(inner(z))+.23;x1=xe
 for i,x in enumerate(np.linspace(x0,x1,6)):
  y=gy(x,z);cyl(label+' cross end rail post',(x,-z,y+.07),(x,-z,y+1.02),.035,metal)
 for h in np.r_[1.02,np.linspace(.18,.89,7)]:
  a=(x0,-z,gy(x0,z)+h);b=(x1,-z,gy(x1,z)+h);cyl(label+' cross end rail',a,b,.033 if h>1. else .011,metal if h>1 else wire)
# Seal physical end transition below floor without covering open treads.
for lab,z,x1 in [('north',zn,11.85),('south',zs,11.6)]:
 x0=float(inner(z));h=gy(x0,z)
 bpy.ops.mesh.primitive_cube_add(size=1,location=((x0+x1)/2,-z,h-.32));o=bpy.context.object;o.name='567 terrace '+lab+' stone end transition';o.dimensions=(x1-x0,.10,.64);o.data.materials.append(wallmat)
rep={'endRailMembers':parts,'stoneMaterial':'Physically shaded neutral gray wall, lighter coping','floorWelded':True,'minimumEndRailEnvelopeGapM':min(float(inner(z))+.23-float(np.interp(z,E[:,0],E[:,1]+E[:,3])) for z in [-56.53,-92.43]),'limits':'Reference-informed cross gate rails and plausible stone material; compare actual rendered views before selection.'};(p/'terrace-567-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-567-terrace-refined.blend'))
