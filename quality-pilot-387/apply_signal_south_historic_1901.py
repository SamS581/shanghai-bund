"""Replace only the incorrect existing Huarong upper pyramid, using the locked source-only plan.
Retain lower original shell and rear skylight, add the observed nearer shallow dome.
Uses 3D surfaces, fixed UVs and physical materials, not camera-facing projections.
"""
import bpy,bmesh,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';T=J/'signal-south-historic-plan-1901';O=J/'signal-south-historic-render-1900';R=json.load(open(T/'historic-plan-public.json'))
s=bpy.context.scene;old=bpy.data.objects['1757 Huarong photograph constrained structure'];m=old.data
def w(p):return Vector((p[0],-p[2],p[1]))
def yxz(v):return np.array([v.x,v.z,-v.y])
poly=np.array([[249.48,720.36],[261.68,709.85],[272.75,722.66],[259.37,731.82]])
def within(p,tol=.85):
 a=poly;b=np.roll(a,-1,axis=0);delta=b-a;theta=delta[:,0]*(p[1]-a[:,1])-delta[:,1]*(p[0]-a[:,0]);return np.all(theta>=-tol*np.linalg.norm(delta,axis=1)) or np.all(theta<=tol*np.linalg.norm(delta,axis=1))
bm=bmesh.new();bm.from_mesh(m);bm.faces.ensure_lookup_table();fs=[]
for f in bm.faces:
 vv=np.array([yxz(v.co)for v in f.verts]);centre=vv.mean(0)
 if vv[:,1].max()>31.155 and centre[1]>31.13 and within(centre[[0,2]]):fs.append(f)
removed=len(fs);assert removed>100 and removed<len(m.polygons)*.7
bmesh.ops.delete(bm,geom=fs,context='FACES_ONLY');bm.to_mesh(m);bm.free();m.update()
col=bpy.data.collections.new('1901 source-constrained Huarong roof replacement');s.collection.children.link(col)
mats={'stone':m.materials[0],'roof':m.materials[4],'trim':m.materials[1],'glass':m.materials[3],'rib':m.materials[5]}
def mat(face):
 cat=face['category'];base=mats[cat]
 if 'atlas'not in face:return base
 out=base.copy();out.name='1901 fixed source '+face['name'];out.use_nodes=True;nodes=out.node_tree.nodes;links=out.node_tree.links;bnode=nodes.get('Principled BSDF')
 if not bnode:bnode=next(x for x in nodes if x.type=='BSDF_PRINCIPLED')
 # Preserve physically lit fallback, blend original photographic color only where source corroborated.
 baseColor=list(bnode.inputs['Base Color'].default_value);oldLinks=list(bnode.inputs['Base Color'].links)
 im=nodes.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(T/face['atlas']));im.image.pack();im.extension='CLIP';uv=nodes.new('ShaderNodeUVMap');uv.uv_map='fixedNative';links.new(uv.outputs['UV'],im.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='MIX';mix.inputs[1].default_value=baseColor
 if oldLinks:links.new(oldLinks[0].from_socket,mix.inputs[1])
 links.new(im.outputs['Alpha'],mix.inputs[0]);links.new(im.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],bnode.inputs['Base Color']);return out
def create_face(q):
 p=np.array(q['vertices']);centre=np.array(R['dome']['centreXYZ']) if q['name'].startswith('dome') else np.mean(R['pyramid']['cornersXYZ'],axis=0);n=np.cross(p[1]-p[0],p[2]-p[0]);desired=np.array([0,1,0]) if q['category']=='roof'else p.mean(0)-centre
 inds=list(range(len(p)));uvs=[(0,0),(1,0),(0,1)] if len(p)==3 else [(0,0),(1,0),(1,1),(0,1)]
 if n@desired<0:inds=inds[::-1]
 me=bpy.data.meshes.new('1901 '+q['name']);me.from_pydata([tuple(w(v))for v in p],[],[inds]);me.update();me.materials.append(mat(q));uv=me.uv_layers.new(name='fixedNative')
 for lp in me.loops:uv.data[lp.index].uv=uvs[lp.vertex_index]
 ob=bpy.data.objects.new(me.name,me);col.objects.link(ob)
for q in R['faces']:create_face(q)
# Thin physical edge bands and roof ribs. New masonry windows are texture-led on observed faces;
# unobserved backs keep physical material approximations.
V=[];F=[];MI=[]
def bar(A,B,width,height,mid):
 A=np.array(A);B=np.array(B);d=B-A
 if np.linalg.norm(d)<1e-5:return
 axis=d/np.linalg.norm(d);n=np.cross(axis,[0,1,0])
 if np.linalg.norm(n)<1e-5:n=np.array([1,0,0])
 n/=np.linalg.norm(n);u=np.cross(n,axis);u/=np.linalg.norm(u)
 i=len(V);V.extend([A-width/2*n-height/2*u,A+width/2*n-height/2*u,A+width/2*n+height/2*u,A-width/2*n+height/2*u,B-width/2*n-height/2*u,B+width/2*n-height/2*u,B+width/2*n+height/2*u,B-width/2*n+height/2*u]);F.extend([[i+j for j in q]for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]]);MI.extend([mid]*6)
corners=np.array(R['pyramid']['cornersXYZ']);apex=np.array(R['pyramid']['apexXYZ'])
for k in range(4):
 j=(k+1)%4
 for yy,wid,hei in [(R['pyramid']['eaveY']-.12,.44,.36),(R['pyramid']['baseY']+.35,.32,.25),(R['pyramid']['eaveY']-4.2,.25,.18)]:
  A=corners[k].copy();B=corners[j].copy();A[1]=B[1]=yy;bar(A,B,wid,hei,0)
 for l in [0,.33,.66]:
  A=(1-l)*corners[k]+l*corners[j];bar(A+np.array([0,.035,0]),apex+np.array([0,.035,0]),.14,.12,1)
# Crown eave and thin roof radial ribs at 12 angles.
D=R['dome'];C=np.array(D['centreXYZ']);t=corners[1]-corners[0];t/=np.linalg.norm(t);n=np.array([-t[2],0,t[0]])
def ring(y,rad):
 return np.array([np.array([C[0],y,C[2]])+rad*(D['radiusM'][0]*np.cos(q)*t+D['radiusM'][1]*np.sin(q)*n)for q in np.linspace(0,2*np.pi,24,endpoint=False)])
for yy,wid,hei in [(D['baseY']+.2,.42,.25),(D['drumTopY']-.08,.38,.32)]:
 r=ring(yy,1)
 for k in range(24):bar(r[k],r[(k+1)%24],wid,hei,0)
last=ring(D['drumTopY'],1.008)
for step in range(1,6):
 q=step*np.pi/10;y=D['drumTopY']+(C[1]-D['drumTopY'])*np.sin(q)+.04;now=ring(y,np.cos(q)*1.008)
 for k in range(0,24,2):bar(last[k],now[k],.085,.075,1)
 last=now
me=bpy.data.meshes.new('1901 stone eaves and glazing ribs');me.from_pydata([tuple(w(v))for v in V],[],F);me.update();me.materials.append(mats['trim']);me.materials.append(mats['rib'])
for face,idx in zip(me.polygons,MI):face.material_index=idx
ob=bpy.data.objects.new(me.name,me);col.objects.link(ob)
bpy.context.view_layer.update()
(O/'historic-apply-public.json').write_text(json.dumps({'removedOldPyramidFaces':removed,'remainingOriginalHuarongFaces':len(m.polygons),'newSurfaceFaces':len(R['faces']),'newTrimFaces':len(F),'trainingSupportedTexels':R['trainingSupportedTexels'],'limits':R['limits']},indent=2));print('removal',removed,'remaining',len(m.polygons),'new',len(R['faces']),len(F),'support',R['trainingSupportedTexels'])
