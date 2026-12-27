"""Test the measured cloth front and roof mass with physically shaded surfaces.
Existing underlying context building stays; its duplicate cloth faces are removed only.
Upper side/rear thickness and minor construction details are inferred."""
import bpy, numpy as np,json,time,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-adjacent-construction-source-1853';O=J/'signal-adjacent-construction-refined-1857';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-construction-fit-1854/construction-cloth-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'construction-cameras-public.json'))['views']}
s=bpy.context.scene;c=s.camera
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(q,y):return np.array([q[0],y,q[1]])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[275,155,770,755];res=[62,69,70];rep={'limits':'Multi-view cloth front and upper roof/upper opening landmarks. Rear shape retained from mapped footprint, upper side and stepped geometry inferred. Not a measured survey.','cropXYXY':crop,'reserves':res,'actualViews':[]}
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':name,'seconds':time.time()-t});(O/'geometry-render-public.json').write_text(json.dumps(rep,indent=2))
import shutil
for i in res:shutil.copy2(J/'signal-adjacent-construction-geometry-1855'/f'{i}-baseline.png',O/f'{i}-baseline.png')
# Remove duplicate previous cloth, not the rear existing solid, masonry or neighboring context.
old=bpy.data.objects['1665 physical coherent near-context facade bodies'];assert len(old.data.polygons)==23302
bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();sel=[f for f in bm.faces if f.material_index in (7,8,9,10) and all(130<v.co.x<180 and -620<v.co.y<-570 for v in f.verts)];rep['removedOldClothFaces']=len(sel);assert len(sel)>1000;bmesh.ops.delete(bm,geom=sel,context='FACES_ONLY');bm.to_mesh(old.data);bm.free();old.data.update()
def mat(n,col,rough):
 m=bpy.data.materials.new('1855 '+n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;return m,b
cloth,b=mat('weathered woven blue gray scaffold cloth',(.24,.32,.41),.86)
N=cloth.node_tree.nodes;L=cloth.node_tree.links;g=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=9.;noise.inputs['Detail'].default_value=4.;L.new(g.outputs['Position'],noise.inputs['Vector']);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.1;r.color_ramp.elements[0].color=(.15,.21,.29,1);r.color_ramp.elements[1].position=.9;r.color_ramp.elements[1].color=(.31,.40,.50,1);L.new(noise.outputs['Fac'],r.inputs[0]);L.new(r.outputs[0],b.inputs['Base Color']);bm=N.new('ShaderNodeBump');bm.inputs['Strength'].default_value=.34;bm.inputs['Distance'].default_value=.055;L.new(noise.outputs['Fac'],bm.inputs['Height']);L.new(bm.outputs[0],b.inputs['Normal'])
seam,_=mat('gray horizontal fabric tie seam',(.12,.17,.23),.9);barrier,_=mat('royal blue construction hoarding',(.025,.065,.16),.75);stone,_=mat('weathered warm beige upper tier',(.37,.31,.25),.82);roof,_=mat('dark upper roof parapet',(.035,.04,.045),.75);glass,_=mat('dark recess glazing',(.035,.05,.055),.32);frame,_=mat('pale weathered window mullions',(.47,.38,.30),.55);white,_=mat('small light fabric repair strips',(.43,.46,.48),.83)
mats=[cloth,seam,barrier,stone,roof,glass,frame,white]
V=[];F=[];M=[]
def face(p,mi,out=None):
 a=np.asarray(p);idx=len(V);V.extend(a.tolist());f=list(range(idx,idx+len(a)))
 if out is not None and np.cross(a[1]-a[0],a[2]-a[0])@out<0:f=f[::-1]
 F.append(f);M.append(mi)
def box(o,du,dv,dz,mi):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));v=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=v.mean(0)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:face(v[list(q)],mi,v[list(q)].mean(0)-ce)
a=P['clothFrontLeft'][[0,2]];b=P['clothFrontRight'][[0,2]];t=(b-a);width=np.linalg.norm(t);t/=width;n=np.array([-t[1],t[0]]) # toward survey
assert n[0]>0
Q=np.array([b,a,[158.1143,611.0596],[143.7893,615.7798],[136.6600,594.1606]])
yTop=27.60;yBottom=-5.58
for i,aa in enumerate(Q):
 bb=Q[(i+1)%len(Q)];e=bb-aa;length=np.linalg.norm(e);e/=length;nn=np.array([e[1],-e[0]]) # verify using center
 if nn@(aa-Q.mean(0))<0:nn=-nn
 face([xyz(aa,yBottom),xyz(bb,yBottom),xyz(bb,yTop),xyz(aa,yTop)],0,xyz(nn,0))
 for y in np.arange(-3.5,yTop-1,2.49):
  box(xyz(aa+nn*.014,y),xyz(e*length,0),xyz(nn*.026,0),[0,.027,0],1)
 box(xyz(aa+nn*.02,yBottom),xyz(e*length,0),xyz(nn*.055,0),[0,1.30,0],2)
face([xyz(aa,yTop)for aa in Q],4,[0,1,0])
# Light cloth repair strips visible in source upper band; explicitly approximate repeated detail.
for frac in (.08,.19,.23,.37,.40,.45,.70,.74,.88):
 box(xyz(a+t*(width*frac)+n*.035,25.05),xyz(t*.43,0),xyz(n*.014,0),[0,.15,0],7)
# Upper tier front plane from separately triangulated rooftop and window landmarks, not extrapolated old roof.
L=P['upperRoofLeft'][[0,2]];R=P['upperRoofRight'][[0,2]];tt=R-L;uw=np.linalg.norm(tt);tt/=uw;nn=np.array([-tt[1],tt[0]])
# Upper roof recedes from front scaffold edge; source windows are at a lower front wall offset. Fit front offset.
Win=P['firstWindowUpperLeft'][[0,2]];offset=(Win-L)@nn;LF=L+nn*offset;RF=R+nn*offset
rep['frontM']=width;rep['upperRoofM']=uw;rep['upperFrontOffsetM']=float(offset);rep['frontTopY']=yTop
def prism(o,length,depth,bottom,top,mi):box(xyz(o,bottom),xyz(tt*length,0),xyz(-nn*depth,0),[0,top-bottom,0],mi)
# Two support tiers, front upper wall actual roof edge; rear depth and bay steps estimated from photos.
prism(LF-tt*4.1-nn*.65,uw+8.2,13.8,27.6,34.1,3)
prism(LF-tt*.55,uw+1.10,12.6,27.6,35.7,3)
prism(L,uw,12.45,35.65,40.12,3)
prism(L-tt*.06,uw+.12,12.55,40.10,40.22,4)
# 3 groups of triple narrow window panels; match first/last observations.
lo=float((P['firstWindowUpperLeft'][[0,2]]-LF)@tt);hi=float((P['lastWindowUpperRight'][[0,2]]-LF)@tt);span=hi-lo
for gpos in np.linspace(lo,hi-span*.24,3):
 for j in range(3):
  x=gpos+j*span*.078; ww=span*.067
  box(xyz(LF+tt*x+nn*.018,31.25),xyz(tt*ww,0),xyz(nn*.04,0),[0,1.55,0],5)
  box(xyz(LF+tt*(x-.04)+nn*.06,32.01),xyz(tt*(ww+.08),0),xyz(nn*.03,0),[0,.065,0],6)
# source roof wall sits above lower stepped windows; put same fronts on lower tier in visible positions
for x in (lo-2.1,hi+1.3):
 box(xyz(LF+tt*x-nn*.60,29.8),xyz(tt*.65,0),xyz(nn*.05,0),[0,1.35,0],5)
# Only front cloth face receives a source-relative reflectance atlas with unsupported alpha falling back.
front=cloth.copy();front.name='1857 front multiview fabric reflectance';nodes=front.node_tree.nodes;links=front.node_tree.links;bsdf=nodes.get('Principled BSDF')
baseLink=bsdf.inputs['Base Color'].links[0];baseSocket=baseLink.from_socket
im=nodes.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(J/'signal-adjacent-construction-cloth-1856/front-cloth-reflectance-private.png'));im.image.pack();im.extension='CLIP';u=nodes.new('ShaderNodeUVMap');u.uv_map='clothFixed';links.new(u.outputs[0],im.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');links.new(im.outputs['Alpha'],mix.inputs[0]);links.new(baseSocket,mix.inputs[1]);links.new(im.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],bsdf.inputs['Base Color']);mats.append(front);M[0]=len(mats)-1
me=bpy.data.meshes.new('1855 connected cloth and upper masonry');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for p,i in zip(me.polygons,M):p.material_index=i
uv=me.uv_layers.new(name='clothFixed')
for lp in me.loops:
 v=np.asarray(V[lp.vertex_index]);uv.data[lp.index].uv=(float((v[[0,2]]-a)@t/width),float((v[1]+5.58)/(27.6+5.58)))
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['faces']=len(F)
for i in res:look(i);render(f'{i}-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-cloth-refined-1857.blend'))
