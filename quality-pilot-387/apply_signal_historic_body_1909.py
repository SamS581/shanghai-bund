"""Replace generic upper window rhythm with a fixed, source-constrained physical stone façade band.
Native atlas is source color on masonry only; the large window openings and trim are geometry.
"""
import bpy,bmesh,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';T=J/'signal-south-historic-body-atlas-1908';O=J/'signal-south-historic-body-render-1909'
R=json.load(open(T/'body-atlas-public.json'));P=np.array(R['centreXZ']);t=np.array(R['alongXZ']);n=np.array(R['facingXZ']);u0,u1,y0,y1=R['uvBounds']
old=bpy.data.objects['1757 Huarong photograph constrained structure'];m=old.data;s=bpy.context.scene
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
def xyzUV(u,y,offset):return np.array([P[0]+t[0]*u+n[0]*offset,y,P[1]+t[1]*u+n[1]*offset])
a=np.array([244.93669128,675.37982178]);b=np.array([301.64685059,741.17272949]);t0=(b-a)/np.linalg.norm(b-a);n0=np.array([t0[1],-t0[0]]);L=np.linalg.norm(b-a)
# Local measured plane relation, keep deformation limited to body exterior. Smoothly taper to preserve unseen far geometry.
maxshift=0.;changed=0
for v in m.vertices:
 X=xyz(v.co);along=(X[[0,2]]-a)@t0;side=(X[[0,2]]-a)@n0
 if X[1]>31.155 or along<-1.0 or along>L+1 or side<-5 or side>1.5:continue
 base=a+along*t0;den=n0@n;delta=-((base-P)@n)/den
 # Keep source-supported near span rigid, fade over the following 20 m of unobserved frontage.
 fac=np.clip((side+5)/3,0,1)*np.clip((73-along)/18,0,1);fac=fac*fac*(3-2*fac)
 shift=float(np.clip(delta,-5.0,5.0)*fac)
 if abs(shift)>.001:X[[0,2]]+=n0*shift;v.co=w(X);changed+=1;maxshift=max(maxshift,abs(shift))
m.update()
# Source atlas indicates six broad vertically elongated windows, not the repeated generic small openings.
# In training atlas their centres fall at x~46,112,179,245,313,380; translate exact fixed U.
texCenters=[46,112,179,245,313,380];centres=[u0+(u1-u0)*x/R['atlasWH'][0]for x in texCenters];yBottom=21.75;yTop=28.35;windowWidth=3.85;bandBottom=20.95;bandTop=31.95
# Remove old decorative detail only in the new panel's supported near band, leave original body shell.
bm=bmesh.new();bm.from_mesh(m);bm.faces.ensure_lookup_table();remove=[]
for f in bm.faces:
 X=np.array([xyz(v.co)for v in f.verts]);c=X.mean(0);U=(c[[0,2]]-P)@t;offset=(c[[0,2]]-P)@n
 if f.material_index in (1,3)and u0-.2<U<u1+.2 and bandBottom-.15<c[1]<bandTop+.13 and abs(offset)<1.05:remove.append(f)
nr=len(remove);assert nr>50 and nr<10000
bmesh.ops.delete(bm,geom=remove,context='FACES_ONLY');bm.to_mesh(m);bm.free();m.update()
col=bpy.data.collections.new('1909 fixed historic facade geometry');s.collection.children.link(col)
stone=m.materials[0].copy();stone.name='1909 fixed native masonry';stone.use_nodes=True;nodes=stone.node_tree.nodes;links=stone.node_tree.links;bs=next(x for x in nodes if x.type=='BSDF_PRINCIPLED');base=list(bs.inputs['Base Color'].default_value);baseLinks=list(bs.inputs['Base Color'].links)
im=nodes.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(T/'body-native-atlas-private.png'));im.image.pack();im.extension='CLIP';uv=nodes.new('ShaderNodeUVMap');uv.uv_map='historicNative';links.new(uv.outputs['UV'],im.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=base
if baseLinks:links.new(baseLinks[0].from_socket,mix.inputs[1])
links.new(im.outputs['Alpha'],mix.inputs[0]);links.new(im.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],bs.inputs['Base Color'])
trim=m.materials[1];rear=m.materials[0]
def material(name,c,rough=.5,metal=0):
 mat=bpy.data.materials.new('1909 '+name);mat.use_nodes=True;b=mat.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return mat
frame=material('dark aged bronze mullions',(.043,.035,.027),.42,.2);dark=material('upper dark reflective window',(.035,.047,.042),.23,.22);glass=material('cool green reflective lower glazing',(.095,.178,.16),.26,.2)
M=[stone,trim,rear,frame,dark,glass];V=[];F=[];MI=[]
def face(p,mi,normal):
 i=len(V);p=np.array(p);q=list(range(i,i+len(p)));V.extend(p.tolist());nn=np.cross(p[1]-p[0],p[2]-p[0])
 if nn@normal<0:q=q[::-1]
 F.append(q);MI.append(mi)
out=np.array([n[0],0,n[1]])
def patch(ua,ub,ya,yb,d,mi):
 if ub-ua<.001 or yb-ya<.001:return
 face([xyzUV(ua,ya,d),xyzUV(ub,ya,d),xyzUV(ub,yb,d),xyzUV(ua,yb,d)],mi,out)
def box(ua,ub,ya,yb,inner,outer,mi):
 if ub<=ua or yb<=ya:return
 q=[xyzUV(ua,ya,inner),xyzUV(ub,ya,inner),xyzUV(ub,yb,inner),xyzUV(ua,yb,inner),xyzUV(ua,ya,outer),xyzUV(ub,ya,outer),xyzUV(ub,yb,outer),xyzUV(ua,yb,outer)]
 p=np.array(q);mid=p.mean(0)
 for ids in [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
  z=p[list(ids)];face(z,mi,z.mean(0)-mid)
# Add a flush architectural stone surface offset from current wall by realistic trim depth; window gaps are explicit.
d=.25
patch(u0,u1,bandBottom,yBottom-.18,d,0);patch(u0,u1,yTop+.18,bandTop,d,0)
last=u0
for c0 in centres:
 l=max(u0,c0-windowWidth/2);r=min(u1,c0+windowWidth/2)
 patch(last,l,yBottom-.18,yTop+.18,d,0);last=r
 # Brick/stone reveal and dark recessed glass (outer shell offset preserved; not actual interior).
 for ua,ub,ya,yb in [(l-.20,l+.18,yBottom-.2,yTop+.25),(r-.18,r+.20,yBottom-.2,yTop+.25),(l,r,yTop-.08,yTop+.24),(l,r,yBottom-.24,yBottom+.1)]:
  box(ua,ub,ya,yb,.09,.40,1)
 box(l+.15,r-.15,yBottom+.12,yTop-.12,.07,.14,3)
 yMid=yBottom+(yTop-yBottom)*.58
 patch(l+.26,r-.26,yMid+.05,yTop-.27,.164,4);patch(l+.26,r-.26,yBottom+.28,yMid-.05,.164,5)
 box(c0-.045,c0+.045,yBottom+.23,yTop-.20,.15,.24,3);box(l+.22,r-.22,yMid-.06,yMid+.06,.15,.26,3)
 # Physical shallow stone lintel and upper sill
 box(l-.35,r+.35,yTop+.20,yTop+.47,.2,.48,1);box(l-.32,r+.32,yBottom-.30,yBottom-.12,.18,.50,1)
patch(last,u1,yBottom-.18,yTop+.18,d,0)
# Continuous physical stringcourses; inferred profile from the actual photographed long stone bands.
for yy,h,offset in [(21.1,.26,.58),(29.35,.18,.48),(30.72,.24,.54),(31.63,.30,.61)]:
 box(u0,u1,yy-h/2,yy+h/2,.05,offset,1)
# Medium-width pilasters between source-visible bays, preserve face continuity.
for x in [(centres[k]+centres[k+1])/2 for k in range(len(centres)-1)]:
 box(x-.30,x+.30,21.28,30.7,.24,.37,0)
me=bpy.data.meshes.new('1909 native photo-constrained stone and recessed windows');me.from_pydata([tuple(w(v))for v in V],[],F);me.update()
for mat in M:me.materials.append(mat)
for f,j in zip(me.polygons,MI):f.material_index=j
uv=me.uv_layers.new(name='historicNative')
for lp in me.loops:
 X=np.asarray(V[lp.vertex_index]);U=(X[[0,2]]-P)@t;uv.data[lp.index].uv=((U-u0)/(u1-u0),(X[1]-y0)/(y1-y0))
o=bpy.data.objects.new(me.name,me);col.objects.link(o);bpy.context.view_layer.update()
rep={'limits':'9-point near-wall plane, root-cause correction of local existing massing with tapered deformation outside observed area. Six window bays positioned from native training atlas pattern; geometry profiles and glass material inferred. Recessed visual openings with no interior access. Source atlas blends only corroborated texels on masonry.','modifiedBodyVertices':changed,'maxShiftM':maxshift,'removedGenericDetailFaces':nr,'windowCentresU':centres,'windowWidthM':windowWidth,'windowHeightM':yTop-yBottom,'newPhysicalFaces':len(F),'nativeSupportedTexels':R['supportedTexels'],'nativeAlphaTexels':R['alphaTexels']}
(O/'body-apply-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep),flush=True)
