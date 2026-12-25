"""Correct landmark upper geometry to measured multiview roof corners, retain
lower massing, and add bounded day-only observed roof/facade radiance.
Bank roof cornice and unseen west corners modeled, not a scan. Estimated
Peace west pyramid corners derive from measured east edge and apex."""
import bpy,json,numpy as np,math
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';out=p/'north-facades-578';D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM']);A=json.load(open(out/'bake-report-private.json'))
def W(v):return np.array([v[0],v[2],-v[1]])
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def horiz(v):return np.array(v)[[0,2]]
def edit(o,func):
 M=o.matrix_world.copy();inv=M.inverted();before=np.array([W(M@v.co) for v in o.data.vertices]);after=func(before.copy())
 for v,w in zip(o.data.vertices,after):v.co=inv@B(w)
 o.data.update()
 return float(np.max(np.linalg.norm(after-before,axis=1)))
# Bank of China roof east edge and actual window plane
a=P('bankChinaEastRoofSouthCorner');b=P('bankChinaEastRoofNorthCorner');c=P('bankChinaSouthRoofWestCorner');t=np.array(A['bank']['axisWorld']);n=np.array(A['bank']['normalWorld']);L=np.linalg.norm(horiz(b-a));depth=-float(np.dot(c-a,n));yroof=float(np.mean([a[1],b[1],c[1]]));off=A['bank']['physicalPlaneOffsetFromEaveM']
newA=a+n*off+t*.18;newB=b+n*off-t*.18;newC=newA-n*(depth-.65)
oldA=np.array([-78.44,62.,-189.53]);oldB=np.array([-76.10,62.,-208.75]);oldC=np.array([-94.32,62.,-191.47]);base=np.stack([horiz(oldB-oldA),horiz(oldC-oldA)],axis=1);target=np.stack([horiz(newB-newA),horiz(newC-newA)],axis=1);T=target@np.linalg.inv(base)
def bankwarp(V):
 y=V[:,1].copy();w=np.clip((y-25)/(45.4-25),0,1);w=w*w*(3-2*w);xy=V[:,[0,2]];mapped=(xy-horiz(oldA))@T.T+horiz(newA);V[:,[0,2]]=xy*(1-w[:,None])+mapped*w[:,None];V[:,1]=np.interp(y,[-20,45.4,62,62.8,100],[-20,45.4,59.25,60.1,97.3]);return V
rows=[]
for i in range(5):
 o=bpy.data.objects[f'landmark 177995050 part {i}'];rows.append({'object':o.name,'maxAdjustmentM':edit(o,bankwarp)})
old=bpy.data.objects['landmark 177995050 part 5'];old.hide_render=True;old.hide_viewport=True
# A stepped, flared flat cornice, bounded by measured east corners and west
# south corner; the fourth corner is rectangle completion. Actual top hidden.
corners=np.array([a,b,b-n*depth,a-n*depth]);center=corners.mean(0);corners[:,1]=yroof
def mesh(name,verts,faces,mat,idx=28):
 me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in verts],[],faces);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(mat);o.pass_index=idx;return o
def matte(name,color,rough=.8):
 m=bpy.data.materials.new(name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=rough;return m
roofmat=matte('580 Bank dark stone roof cornice',(.095,.080,.065),.8)
def shell_stages(name,corners,stages,mat):
 VV=[]
 for y,s in stages:
  xy=center+(corners-center)*s;xy[:,1]=y;VV.extend(xy.tolist())
 F=[]
 for i in range(len(stages)-1):
  for j in range(4):F.append((4*i+j,4*i+(j+1)%4,4*(i+1)+(j+1)%4,4*(i+1)+j))
 F.append(tuple(range(4*(len(stages)-1),4*len(stages))));F.append(tuple(reversed(range(4))))
 return mesh(name,VV,F,mat)
shell_stages('580 Bank inferred stepped flat roof cornice',corners,[(59.25,.96),(59.65,.98),(60.0,1.00),(yroof,1.00)],roofmat)
# Peace Hotel: measured east roof edge, peak and lantern top; inferred square
# west edge reflected about peak. Adjust only upper tier and roof/lantern.
pa=P('peaceEastRoofSouthCorner');pb=P('peaceEastRoofNorthCorner');peak=P('peaceLanternBaseRoofPeak');lamp=P('peaceHotelLanternTop');mid=(pa+pb)/2;pt=pb-pa;pt[1]=0;pt/=np.linalg.norm(pt);pn=np.array([-pt[2],0,pt[0]])
if pn[0]<0:pn=-pn
pd=2*abs(np.dot(peak-mid,pn));pc=pa-pn*pd;py=float(np.mean([pa[1],pb[1]]));pa[1]=pb[1]=pc[1]=py
oa=np.array([-80.53,53.6,-150.91]);ob=np.array([-80.8,53.6,-165.62]);oc=np.array([-95.24,53.6,-150.65]);op=np.array([-88.02,69.6,-158.13]);pbase=np.stack([horiz(ob-oa),horiz(oc-oa)],axis=1);ptarg=np.stack([horiz(pb-pa),horiz(pc-pa)],axis=1);PT=ptarg@np.linalg.inv(pbase)
def planar(xy):return (xy-horiz(oa))@PT.T+horiz(pa)
def tier(V):
 y=V[:,1].copy();w=np.clip((y-39)/(52.3-39),0,1);w=w*w*(3-2*w);xy=V[:,[0,2]];V[:,[0,2]]=xy*(1-w[:,None])+planar(xy)*w[:,None];V[:,1]=np.interp(y,[-20,39,52.3,100],[-20,39,py-.12,100-(52.3-py+.12)]);return V
o=bpy.data.objects['landmark 177998986 part 2'];rows.append({'object':o.name,'maxAdjustmentM':edit(o,tier)})
def roofwarp(V):
 y=V[:,1].copy();xy=V[:,[0,2]];f=np.clip((y-53.6)/(69.6-53.6),0,1);mapped=planar(xy);mpeak=planar(horiz(op));mapped+=(horiz(peak)-mpeak)*f[:,None];V[:,[0,2]]=mapped;V[:,1]=py+f*(peak[1]-py);return V
o=bpy.data.objects['landmark 177998986 part 3'];rows.append({'object':o.name,'maxAdjustmentM':edit(o,roofwarp)})
def lantern(V):
 y=V[:,1].copy();xy=V[:,[0,2]];f=np.clip((y-69.6)/3.,0,1);ctr=horiz(peak)[None,:]*(1-f[:,None])+horiz(lamp)[None,:]*f[:,None];V[:,[0,2]]=ctr+(xy-horiz(op))*.65;V[:,1]=np.interp(y,[69.6,72.6,76.],[peak[1],lamp[1],lamp[1]+3.4]);return V
for i in [4,5]:
 o=bpy.data.objects[f'landmark 177998986 part {i}'];rows.append({'object':o.name,'maxAdjustmentM':edit(o,lantern)})
# Separate mode-aware observed radiance groups; no material projection onto
# other buildings/sides. Plane distance and facing normal reject off-plane
# faces. Geometry's existing dusk/night PBR material remains, rather than
# changing every material category; older source projection is left as fallback.
def mathnode(N,L,op,a,b=None):
 q=N.new('ShaderNodeMath');q.operation=op
 for i,val in enumerate((a,b)):
  if val is None:continue
  if isinstance(val,(int,float)):q.inputs[i].default_value=val
  else:L.new(val,q.inputs[i])
 return q.outputs[0]
def vecdot(N,L,V,k):
 q=N.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';L.new(V,q.inputs[0]);q.inputs[1].default_value=B(k);return q.outputs['Value']
def project_mat(mat,kind,origin,dualU,dualV,normal,tex,alphaStrength,maxDist):
 N=mat.node_tree.nodes;L=mat.node_tree.links;output=next(q for q in N if q.type=='OUTPUT_MATERIAL');base=output.inputs['Surface'].links[0].from_socket
 geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';L.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=B(origin)
 V=sub.outputs['Vector'];u=vecdot(N,L,V,dualU);v=vecdot(N,L,V,dualV);d=mathnode(N,L,'ABSOLUTE',vecdot(N,L,V,normal));gate=mathnode(N,L,'LESS_THAN',d,maxDist);nd=vecdot(N,L,geo.outputs['Normal'],normal);ng=mathnode(N,L,'GREATER_THAN',nd,.55)
 coord=N.new('ShaderNodeCombineXYZ');L.new(u,coord.inputs[0]);L.new(v,coord.inputs[1]);im=N.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(tex),check_existing=True);im.image.pack();im.extension='CLIP';L.new(coord.outputs[0],im.inputs['Vector'])
 value=N.new('ShaderNodeValue');value.name='580 day north observed facade toggle';value.outputs[0].default_value=0.
 w=mathnode(N,L,'MULTIPLY',im.outputs['Alpha'],gate);w=mathnode(N,L,'MULTIPLY',w,ng);w=mathnode(N,L,'MULTIPLY',w,alphaStrength);w=mathnode(N,L,'MULTIPLY',w,value.outputs[0])
 em=N.new('ShaderNodeEmission');L.new(im.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.;mix=N.new('ShaderNodeMixShader');L.new(w,mix.inputs[0]);L.new(base,mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],output.inputs['Surface'])
# Bank: world texture coordinate origin at u/v lower edge. Use observed
# upper face area only, while original relief remains at smaller weight.
bank=A['bank'];uo,ue=bank['uBounds'];vo,ve=bank['vBounds'];O=np.array(bank['originWorldM'])+uo*t+[0,vo,0];bu=t/(ue-uo);bv=np.array([0,1/(ve-vo),0])
for i in range(5):
 o=bpy.data.objects[f'landmark 177995050 part {i}']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  mat=ma.copy();mat.name=f'landmark 580 bank observed upper part {i}';o.data.materials[j]=mat;project_mat(mat,'bank',O,bu,bv,n,out/'bank-east-upper-rgba.png',.78,1.0)
# Peace triangle mapping consistent with baked barycentric grid. Use the actual
# fitted plane and prior roof material, retaining geometry in non-day modes.
a0=P('peaceEastRoofSouthCorner');b0=P('peaceEastRoofNorthCorner');c0=P('peaceLanternBaseRoofPeak');b1=b0-a0;b2=c0-(a0+b0)/2;du,dv=np.linalg.pinv(np.stack([b1,b2],axis=1));nn=np.cross(b1,b2);nn/=np.linalg.norm(nn)
if nn[0]<0:nn=-nn
o=bpy.data.objects['landmark 177998986 part 3'];ma=o.data.materials[0].copy();ma.name='landmark 580 Peace measured roof observed day';o.data.materials[0]=ma;project_mat(ma,'peace',a0,du,dv,nn,out/'peace-east-roof-rgba.png',.82,.8)
rep={'geometryAdjustment':rows,'bankMeasuredWidthM':L,'bankMeasuredDepthM':depth,'bankMeanEaveY':yroof,'bankPreviousModeledRoofTopY':65.7,'peaceMeasuredRoofBaseY':py,'peaceMeasuredLanternBaseY':float(peak[1]),'peaceMeasuredLanternTopY':float(lamp[1]),'peaceEstimatedRoofDepthM':pd,'limits':'Modeled roof cornice/shape completion; day-only licensed masked radiance, approximate photo pose. Other visibility/material modes preserved where applicable, independently held-out and eye-height renders required.'}
(out/'scene-report-private.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-580-north-architecture-candidate.blend'))
