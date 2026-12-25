"""Solid physically lit reconstruction of two observed temporary vendors.
Red umbrella apex and blue cart front corners triangulated from actual
training images, independent additional training view reserved. Cart depth,
red cabinet details, wheels and light output approximate. No visitor image."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'kiosk-training-427';fit=json.load(open(d/'landmarks-report.json'))['landmarks'];colors=json.load(open(d/'textures-428/report.json'))['actualMedianRGB'];manifest=json.load(open(Path.cwd()/'release382/Full-scene/scene-manifest.json'))
def lin(x):x=x/255.;return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
def mat(name,c,rough=.55,metal=0.,em=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*[lin(v) for v in c],1);n.inputs['Roughness'].default_value=rough;n.inputs['Metallic'].default_value=metal
 if em:n.inputs['Emission Color'].default_value=(*[lin(v) for v in c],1);n.inputs['Emission Strength'].default_value=em
 return m
brown=mat('observed vendor brown body',colors['brownBase'],.6);blue=mat('observed vendor blue roof',colors['blueRoof'],.52);red=mat('observed red textile',colors['redCanopy'],.73);redDark=mat('red textile panel variation',[190,64,73],.78);cream=mat('vendor creamy display panel',[219,228,215],.5,0.,.22);black=mat('vendor rubber and dark steel',[40,42,41],.65,.15);silver=mat('vendor aluminum frame',[174,180,179],.35,.55);glass=mat('vendor counter glass',[190,211,212],.20,.25)
def textured(name,fn,em):
 m=mat(name,[255,255,255],.52);n=m.node_tree.nodes;l=m.node_tree.links;q=n.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(d/'textures-428'/fn),check_existing=True);q.extension='CLIP';b=n.get('Principled BSDF');l.new(q.outputs['Color'],b.inputs['Base Color'])
 if em:l.new(q.outputs['Color'],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=em
 return m
display=textured('actual static blue cart illuminated menu','blue-display.png',.85);body=textured('actual static blue cart brown front','blue-base.png',0.)
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def mesh(name,P,F,ma,uv=None):
 m=bpy.data.meshes.new(name);m.from_pydata([B(v) for v in P],[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);m.materials.append(ma)
 if uv is not None:
  u=m.uv_layers.new(name='UVMap')
  for i,l in enumerate(m.loops):u.data[i].uv=uv[l.vertex_index]
 return o
def quad(name,P,ma,tex=False):return mesh(name,np.asarray(P),[(0,1,2,3)],ma,[(0,1),(1,1),(1,0),(0,0)] if tex else None)
def box(name,center,T,N,width,depth,ylo,yhi,ma):
 c=np.asarray(center);t=np.asarray(T);n=np.asarray(N);ring=[c+t*x+n*z for x,z in [(-width/2,-depth/2),(width/2,-depth/2),(width/2,depth/2),(-width/2,depth/2)]];P=[(v[0],y,v[1]) for y in [ylo,yhi] for v in ring]
 return mesh(name,P,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],ma)
def rod(name,a,b,r,ma):
 A=Vector(B(a));C=Vector(B(b));v=C-A;bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=r,depth=v.length,location=(A+C)/2);o=bpy.context.object;o.name=name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(ma);return o
def pointlight(name,x,y,z,energy,col,r):
 L=bpy.data.lights.new(name,'POINT');L.energy=energy;L.color=col;L.shadow_soft_size=r;o=bpy.data.objects.new(name,L);bpy.context.collection.objects.link(o);o.location=B((x,y,z))
def gy(x,z):
 a,b,c=manifest['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in manifest['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def P(key):return np.asarray(fit[key]['worldM'])
# Exact measured front corners; lower display split from robust overall geometry,
# avoid two poorly triangulated counter corners and back roof marks.
TL,TR,BL,BR=[P(x) for x in ['blueFrontRoofLeft','blueFrontRoofRight','blueFrontBaseLeft','blueFrontBaseRight']]
L=BL+(TL-BL)*.36;R=BR+(TR-BR)*.36;T=(TR-TL)[[0,2]];T/=np.linalg.norm(T);N=np.array([T[1],-T[0]]);N*=1 if N[0]>0 else -1;nv=np.array([N[0],0,N[1]])*.66
quad('observed cart photo menu',[TL,TR,R,L],display,True);quad('observed cart photo base',[L,R,BR,BL],body,True)
for name,A,C,E,F in [('left',TL,L,BL,BL+nv),('right',TR,R,BR,BR+nv)]:
 quad('observed cart '+name+' upper',[A,A+nv,C+nv,C],cream);quad('observed cart '+name+' lower',[C,C+nv,E+nv,E],brown)
quad('observed cart rear upper',[TL+nv,TR+nv,R+nv,L+nv],cream);quad('observed cart rear lower',[L+nv,R+nv,BR+nv,BL+nv],brown)
quad('observed cart blue roof',[TL+np.array([0,.045,0]),TR+np.array([0,.045,0]),TR+nv+np.array([0,.045,0]),TL+nv+np.array([0,.045,0])],blue)
for A,C in [(TL,BL),(TR,BR),(TL+nv,BL+nv),(TR+nv,BR+nv),(TL,TR),(L,R),(BL,BR)]:
 rod('observed cart aluminum frame',A,C,.018,silver)
for V in [BL,BR,BL+nv,BR+nv]:
 y=gy(V[0],V[2]);rod('observed cart caster stem',(V[0],y+.055,V[2]),(V[0],V[1],V[2]),.035,black);a=np.array([V[0],y+.055,V[2]])-np.r_[T[0],0,T[1]]*.055;b=np.array([V[0],y+.055,V[2]])+np.r_[T[0],0,T[1]]*.055;rod('observed cart wheel',a,b,.055,black)
mid=(BL+BR)/2;pointlight('observed blue vendor display light',mid[0]-.18,-.68,mid[2],14.,(.75,1.,.91),.35)
# Red kiosk: measured canopy apex; observed radius from image scale, other
# details explicitly approximate. Solid canopy cloth with separate panels.
A=P('redUmbrellaApex');base=gy(A[0],A[2]);r=1.36;edgeY=A[1]-.32;ring=[A+np.array([r*math.cos(t),edgeY-A[1],r*math.sin(t)]) for t in np.arange(8)*math.pi/4+math.pi/8]
for i in range(8):
 o=mesh('observed umbrella cloth panel',[A,ring[i],ring[(i+1)%8]],[(0,1,2)],red if i%2==0 else redDark)
 mod=o.modifiers.new('cloth thickness','SOLIDIFY');mod.thickness=.012;quad('umbrella hanging valance',[ring[i],ring[(i+1)%8],ring[(i+1)%8]+np.array([0,-.14,0]),ring[i]+np.array([0,-.14,0])],redDark)
 rod('umbrella support rib',A-np.array([0,.07,0]),ring[i]-np.array([0,.03,0]),.012,black)
rod('observed umbrella center pole',(A[0],base+.2,A[2]),A-np.array([0,.1,0]),.037,black)
center=np.array([A[0]+.06,A[2]]);box('photo-guided red cart lower cabinet',center,T,N,1.34,.68,base+.12,base+.70,brown);box('photo-guided red cart counter',center,T,N,1.41,.74,base+.70,base+.77,silver)
box('photo-guided red cart lit merchandise panel',center+N*.26,T,N,1.16,.10,base+.80,base+1.37,cream)
for dt in [-.62,.62]:
 for dn in [-.28,.28]:
  c=center+T*dt+N*dn;rod('red cart upright',(c[0],base+.73,c[1]),(c[0],base+1.61,c[1]),.025,silver)
pointlight('observed red vendor display light',A[0]-.17,base+1.15,A[2],11.,(.83,1.,.93),.3)
report={'blueRoofAndBaseCorners':4,'reservedCornerMedianPx800':float(np.median([fit[k]['reservedPixelError'] for k in ['blueFrontRoofLeft','blueFrontRoofRight','blueFrontBaseLeft','blueFrontBaseRight']])), 'blueCartWidthM':float(np.linalg.norm(TR-TL)),'blueCartHeightM':float(((TL[1]+TR[1])-(BL[1]+BR[1]))/2),'blueCartDepthEstimatedM':.66,'redUmbrellaApexReservedPx800':fit['redUmbrellaApex']['reservedPixelError'],'canopyRadiusImageScaleM':r,'actualStaticPanelTextures':2,'rejectedRedTexture':'Contained ambiguous foreground pixels; not used. Generic physical red cart display.','limits':'Temporary vendors observed in dusk training survey, reconstructed approximate static geometry; no permanence claim, no people/face texture. Unseen backside and cart illumination inferred.'};(d/'scene-kiosks-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-428-vendor-candidate.blend'))
