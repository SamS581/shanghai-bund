"""Replace the wrongly oriented generic Guangming shaft with silhouette-validated geometry."""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
from PIL import Image
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-guangming-1768';A=J/'signal-guangming-shaft-1778';T=J/'signal-guangming-shaft-atlas-1786';O=J/'signal-guangming-corrected-shaft-1788';O.mkdir(exist_ok=True)
fit=json.load(open(A/'shaft-outline-public.json'));P=np.array(fit['footprintXZ']);oldP=np.array(fit['oldFootprintXZ']);atlas=json.load(open(T/'shaft-atlas-public.json'));grid=json.load(open(T/'shaft-window-grid-public.json'))
cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(A/'shaft-training-extra-public.json'))['views']});res=[62,69,70];crop=[390,180,710,695]
s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1651 Bright source-consistent physical crown'];assert len(ob.data.polygons)==41822
rep={'limits':'Corrected silhouette and measured facade planes; six-sided solid shaft, actual dark-window row/column peaks, physically shaded stone/glass. Rear footprint approximate. Existing podium preserved; crown body smoothly adjusted to align lower shaft while leaving upper spire unchanged. Sparse texture alternative tested independently. Actual local reserves 62/69/70.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t});(O/'shaft-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(str(i)+'-baseline')
# Only shaft faces inside actual 25..100.4 m vertical band; upper crown survives, with a bounded affine taper.
bm=bmesh.new();bm.from_mesh(ob.data);inv=ob.matrix_world.inverted()
def world(v):
 q=ob.matrix_world@v.co;return np.array([q.x,q.z,-q.y])
kill=[]
for f in bm.faces:
 Y=[world(v)[1]for v in f.verts]
 if min(Y)>=24.99 and max(Y)<=100.4002 and max(Y)>25.0001:kill.append(f)
assert len(kill)>5000 and len(kill)<40000,len(kill)
rep['removedShaftFaces']=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY')
new4=np.array([P[1],(P[2]+P[3])/2,P[4],P[0]])
M=np.linalg.lstsq(np.column_stack([oldP,np.ones(4)]),new4,rcond=None)[0];nchanged=0
for v in bm.verts:
 q=world(v);h=q[1]
 if h>100.399 and h<145:
  t=np.clip((145-h)/(145-100.4),0,1);xz=np.r_[q[[0,2]],1.]@M;q[[0,2]]=(1-t)*q[[0,2]]+t*xz;v.co=inv@w(q);nchanged+=1
bm.to_mesh(ob.data);bm.free();ob.data.update();rep['crownVerticesAdjusted']=nchanged
# Materials of calibrated physical appearance. Geometry dark inset faces separate from trim.
def mat(name,rgb,rough=.65,metal=0,em=0):
 m=bpy.data.materials.new('1788 '+name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em:b.inputs['Emission Color'].default_value=(*rgb,1);b.inputs['Emission Strength'].default_value=em
 return m
stone=mat('pale limestone shaft',[.47,.43,.37],.78);trim=mat('cut stone window jamb',[.39,.36,.31],.74);frame=mat('muted dark bronze frame',[.095,.082,.069],.47,.30)
mats=[stone,trim,frame,mat('cool dark glass',[.055,.070,.073],.30,.14),mat('slate reflection glass',[.13,.16,.17],.31,.12),mat('pale sky reflection glass',[.30,.36,.39],.28,.14),mat('warm interior cream',[.49,.39,.22],.40,.04,.25)]
nd=stone.node_tree.nodes;lk=stone.node_tree.links;pp=next(n for n in nd if n.type=='BSDF_PRINCIPLED');g=nd.new('ShaderNodeNewGeometry');noise=nd.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=18;noise.inputs['Detail'].default_value=3;lk.new(g.outputs['Position'],noise.inputs['Vector']);r=nd.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.18;r.color_ramp.elements[0].color=(.35,.33,.29,1);r.color_ramp.elements[1].position=.86;r.color_ramp.elements[1].color=(.53,.49,.42,1);lk.new(noise.outputs['Fac'],r.inputs[0]);lk.new(r.outputs[0],pp.inputs['Base Color']);bump=nd.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.16;bump.inputs['Distance'].default_value=.004;lk.new(noise.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs['Normal'],pp.inputs['Normal'])
V=[];F=[];MI=[]
def v3(xz,y):return np.array([xz[0],y,xz[1]])
def quad(q,mi):
 a=len(V);V.extend([list(v)for v in q]);F.append([a,a+1,a+2,a+3]);MI.append(mi)
def box(o,du,dv,dz,mi):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));v=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);center=v.mean(0)
 for ids in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:
  q=v[list(ids)]
  if np.cross(q[1]-q[0],q[2]-q[0])@(q.mean(0)-center)<0:q=q[::-1]
  quad(q,mi)
sg=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)));G={tuple(q['edge']):q for q in grid['walls']};AT={tuple(q['edge']):q for q in atlas['walls']};windows=0
for i in range(len(P)):
 j=(i+1)%len(P);a,b=P[i],P[j];edge=b-a;L=np.linalg.norm(edge);e=edge/L;n=sg*np.array([e[1],-e[0]])
 poly=[v3(a,24.9),v3(b,24.9),v3(b,100.45),v3(a,100.45)]
 if np.cross(poly[1]-poly[0],poly[2]-poly[0])@v3(n,0)<0:poly=poly[::-1]
 quad(poly,0)
 # continuous trim interfaces at ground/crown, avoiding hovering main volume.
 def strip(x,y,width,height,dep,mi,off=.006):
  box(v3(a+e*x+n*off,y),v3(e*width,0),v3(n*dep,0),[0,height,0],mi)
 for y,h,dep in [(24.9,.48,.24),(25.4,.15,.15),(100.05,.34,.14)]:strip(0,y,L,h,dep,1)
 q=G.get((i,j));tex=None
 if q:
  xs=sorted(q['observedColumnCentersU']+q.get('estimatedSupplementalColumnU',[]));ys=q['observedRowCentersY'];ww=q['estimatedWindowWidthM'];hh=q['estimatedWindowHeightM'];tex=np.asarray(Image.open(T/AT[(i,j)]['texturePrivateFile']),float)/255
 else:
  xs=np.linspace(.10,.90,max(2,int(L/2.7))).tolist();ys=np.arange(29,98,3.3).tolist();ww=.88;hh=1.42
 for yy in ys:
  for u in xs:
   xx=u*L;ww0=min(ww,2*min(xx,L-xx)-.12)
   if ww0<.25:continue
   x=xx-ww0/2;bottom=yy-hh/2;mi=3
   if tex is not None:
    H,W=tex.shape[:2];cy=int((100.2-yy)/74.7*H);cx=int(u*W);v=tex[max(0,cy-3):cy+4,max(0,cx-3):cx+4];pix=v[v[:,:,3]>.5,:3]
    if len(pix)>4:
     rgb=np.median(pix,axis=0);l=rgb.mean();mi=6 if rgb[0]-rgb[2]>.10 and l>.37 else (5 if l>.59 else(4 if l>.34 else 3))
   strip(x,bottom,ww0,hh,.035,mi,.065);fw=.075;strip(x-fw,bottom-fw,ww0+2*fw,fw,.14,1,.03);strip(x-fw,bottom+hh,ww0+2*fw,fw,.11,1,.03);strip(x-fw,bottom,fw,hh,.14,1,.03);strip(x+ww0,bottom,fw,hh,.14,1,.03)
   strip(x+ww0*.48,bottom,.045,hh,.035,2,.108);windows+=1
 # vertical narrow cut-stone seam around each real corner
 strip(0,25.5,.10,74.55,.05,1,.008)
me=bpy.data.meshes.new('1788 measured bevelled physical shaft');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for p,i in zip(me.polygons,MI):p.material_index=i
obj=bpy.data.objects.new(me.name,me);s.collection.objects.link(obj);rep['physicalWindows']=windows;rep['newFaces']=len(F)
for i in res:look(i);render(str(i)+'-physical')
# Test observed photographic texture as a separate fixed layer, without promoting it.
for item in atlas['walls']:
 i,j=item['edge'];a,b=P[i],P[j];e=b-a;n=sg*np.array([e[1],-e[0]])/np.linalg.norm(e);q=np.array(item['quadXYZ']);q[:,0]+=n[0]*.082;q[:,2]+=n[1]*.082
 me=bpy.data.meshes.new('1788 fixed corroborated shaft appearance '+str(i));me.from_pydata([tuple(w(x))for x in q],[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='fixed native surface');uv.data.foreach_set('uv',np.array([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
 m=bpy.data.materials.new(me.name);m.use_nodes=True;nd=m.node_tree.nodes;nd.clear();lk=m.node_tree.links;tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(T/item['texturePrivateFile']));tex.image.pack();tex.interpolation='Linear';tex.extension='CLIP';tr=nd.new('ShaderNodeBsdfTransparent');pr=nd.new('ShaderNodeBsdfPrincipled');pr.inputs['Roughness'].default_value=.8;lk.new(tex.outputs['Color'],pr.inputs['Base Color']);lk.new(tex.outputs['Color'],pr.inputs['Emission Color']);pr.inputs['Emission Strength'].default_value=.18;mix=nd.new('ShaderNodeMixShader');lk.new(tex.outputs['Alpha'],mix.inputs[0]);lk.new(tr.outputs[0],mix.inputs[1]);lk.new(pr.outputs[0],mix.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mix.outputs[0],out.inputs['Surface']);m.cycles.emission_sampling='NONE';me.materials.append(m);ob2=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob2);ob2.visible_shadow=False;ob2.visible_diffuse=False;ob2.visible_glossy=False
rep['atlasSupport']=sum(q['supportedTexels']for q in atlas['walls'])
for i in [62,69]:look(i);render(str(i)+'-atlas')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=818;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-corrected-shaft-1788.blend'))
