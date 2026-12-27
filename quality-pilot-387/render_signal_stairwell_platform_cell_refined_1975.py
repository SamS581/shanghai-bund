"""Rebuild the actual bounded side platform, wall cap and both railings as
one geometric cell. Direct ground atlas avoids rail occluders; fallback is
inferred stripe/stone continuation. Old overlapping landing and guards are
locally suppressed, but main upper path and downstairs geometry preserved.
Actual whole-photo reserve comparisons only; no production save."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=np.load(O/'stairwell-local-platform-private.npz')
c=D['origin'];axis=D['along'];norm=D['normal'];fit=D['fit'];near=D['nearLine'];far=D['farLine'];UF=D['nearFoot'];UT=D['nearTop'];FF=D['farFoot'];FT=D['farTop'];u0,u1=D['uBounds'];v0,v1=D['vBounds'];uf=(UF-c)@axis;farU=(FF-c)@axis;last=float(uf.max());ul=u0-.35;ur=last+.35;s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def g(u,v):return fit[0]+fit[1]*u+fit[2]*v
def xyz(u,v,y):
 p=c+u*axis+v*norm;p[1]=y;return p
def nearv(u):return float(np.polyval(near,u))
def farv(u):return float(np.polyval(far,u))
def endFar(u):
 t=np.clip((u-u1)/(ur-u1),0,1);return (1-t)*(farv(u)-.10)+t*2.40
raw=json.load(open(O/'stairwell-platform-scene-audit-private.json'));old=[]
for q in raw:
 hit=next((h for h in q['hits'] if h['normalZ']>.7 and q['expectedGround']-1<h['z']<q['expectedGround']+.75),None)
 if hit:old.append([q['u'],q['v'],hit['z']])
old=np.array(old)
def oldHeight(u,v):
 delta=np.linalg.norm(old[:,:2]-[u,v],axis=1);ii=np.argsort(delta)[:4]
 if delta[ii[0]]>.7:return g(u,v)
 w=1/np.maximum(delta[ii],.06)**2;return float(np.dot(w,old[ii,2])/sum(w))
def deckheight(u,v):
 t=np.clip((u0-u)/.35,0,1) if u<u0 else np.clip((u-u1)/(ur-u1),0,1)
 t=t*t*(3-2*t)
 # At right extension, actual measured near crest/rail stays fixed until
 # last post. Beyond it, smoothly return to known old neighboring floor.
 if u>u1 and v<.65:t*=np.clip((u-last)/.35,0,1)
 return g(u,v)*(1-t)+oldHeight(u,v)*t
new=[]
support=json.load(open(O/'stairwall-supported-placement-public.json'));wallN=np.array(support['modelNormalXZ']);wallPlane=support['modelPlaneOffset']
def wallv(u):return float((wallPlane-(c+u*axis)[[0,2]]@wallN)/(norm[[0,2]]@wallN))
def mat(name,rgb,metal=0.,rough=.6,emission=.0):
 m=bpy.data.materials.new(name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');v=np.array(rgb)/255.;v=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);bs.inputs['Base Color'].default_value=(*v,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough;bs.inputs['Emission Color'].default_value=(*v,1);bs.inputs['Emission Strength'].default_value=emission;return m
stone=mat('1974 inferred pale granite curb and crest',(153,150,145),0,.72,.25);iron=mat('1974 dark powder coated steel rail',(38,41,43),.28,.45,.10);steel=mat('1974 observed-style brushed stainless supports',(137,144,146),.65,.36,.11);rodmat=mat('1974 thin dark stainless horizontal rods',(91,100,103),.65,.39,.10)
# Native photographic ground plus physically inferred continuation from
# source column colors; static fixed local UV, no rail texture duplicated.
floorMat=bpy.data.materials.new('1974 local platform actual dusk stone and inferred continuation');floorMat.use_nodes=True;n=floorMat.node_tree.nodes;n.clear();L=floorMat.node_tree.links
tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/'stairwell-local-platform-atlas-private.png'));tex.extension='EXTEND'
fallback=n.new('ShaderNodeTexImage');fallback.image=bpy.data.images.load(str(O/'stairwell-local-platform-inferred-fallback-private.png'));fallback.extension='EXTEND';mx=n.new('ShaderNodeMixRGB');L.new(tex.outputs['Alpha'],mx.inputs[0]);L.new(fallback.outputs['Color'],mx.inputs[1]);L.new(tex.outputs['Color'],mx.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mx.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface'])
us=np.linspace(ul,ur,68);vs=np.linspace(0,1,29);P=[];UV=[];pa=[]
for u in us:
 a=nearv(u)+.10;b=endFar(u)
 row=[]
 for frac in vs:
  v=a+(b-a)*frac;p=xyz(u,v,deckheight(u,v));P.append(w(p));row.append(p);UV.append(((u-u0)/(u1-u0),(v-v0)/(v1-v0)))
 pa.append(row)
faces=[]
for i in range(len(us)-1):
 for j in range(len(vs)-1):
  a=i*len(vs)+j;faces.append((a,a+len(vs),a+1+len(vs),a+1))
mesh=bpy.data.meshes.new('1974 measured local side platform deck');mesh.from_pydata(P,[],faces);mesh.update();uv=mesh.uv_layers.new(name='Fixed source ground atlas');vi=np.array([l.vertex_index for l in mesh.loops],np.int32);uv.data.foreach_set('uv',np.array(UV,np.float32)[vi].ravel());floor=bpy.data.objects.new('1974 rebuilt bounded side platform',mesh);s.collection.objects.link(floor);floor.data.materials.append(floorMat);new.append(floor)
# Construct the full vertical stone wall rather than trying to lower just
# its top lip while overlapping old faces remain. Front exactly matches the
# measured CP955 support plane, leaving actual fixed signs/vents and stone
# patch in their existing coordinates. Existing lower staircase remains.
wallU=np.linspace(u0-.35,last+.45,64);WP=[];WF=[];WM=[]
for u in wallU:
 v=wallv(u);z=g(u,nearv(u))+.04;WP.extend([w(xyz(u,v,-6.361657)),w(xyz(u,v,z)),w(xyz(u,v+.27,z)),w(xyz(u,v+.27,-6.361657))])
for j in range(len(wallU)-1):
 a=j*4
 for k in range(4):WF.append((a+k,a+(k+1)%4,a+4+(k+1)%4,a+4+k));WM.append(0 if k==0 else 1)
WF.extend([(0,3,2,1),tuple((len(wallU)-1)*4+i for i in range(4))]);WM.extend([1,1])
me=bpy.data.meshes.new('1974 actual support plane fully rebuilt wall');me.from_pydata(WP,[],WF);me.update()
wc=bpy.data.objects.new('1974 rebuilt complete recessed near wall',me);s.collection.objects.link(wc)
wc.data.materials.append(bpy.data.materials['1969 dusk measured height-colour stone continuation']);wc.data.materials.append(stone)
for p,i in zip(me.polygons,WM):p.material_index=i
new.append(wc)
# Mesh-batched rail and stone primitives, physical proportions from source.
buffers={}
def add(name,material,V,F):
 if name not in buffers:buffers[name]=[material,[],[]]
 m,v,f=buffers[name];base=len(v);v.extend([w(x)for x in V]);f.extend([tuple(base+i for i in q)for q in F])
def box(name,material,center,U,V,W,half):
 hx,hy,hz=half;points=[center+sx*hx*U+sy*hy*V+sz*hz*W for sz in [-1,1]for sy in [-1,1]for sx in [-1,1]]
 add(name,material,points,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)])
up=np.array([0,1,0])
def tube(name,material,A,B,r,sides=10):
 T=B-A;d=np.linalg.norm(T)
 if d<1e-5:return
 T=T/d;U=np.cross(T,up)
 if np.linalg.norm(U)<.01:U=np.cross(T,axis)
 U/=np.linalg.norm(U);V=np.cross(T,U);p=[C+r*(np.cos(t)*U+np.sin(t)*V)for C in [A,B]for t in np.linspace(0,2*np.pi,sides,endpoint=False)]
 f=[(i,(i+1)%sides,(i+1)%sides+sides,i+sides)for i in range(sides)]
 f.extend([tuple(reversed(range(sides))),tuple(range(sides,2*sides))]);add(name,material,p,f)
def beam(name,material,A,B,width,depth):
 T=B-A;L=np.linalg.norm(T)
 if L<1e-5:return
 T/=L;U=axis-T*np.dot(axis,T);U/=np.linalg.norm(U);V=np.cross(T,U);box(name,material,(A+B)/2,U,V,T,[width/2,depth/2,L/2])
# Stone edge masonry cap and curb. Near wall remains under observed stone
# plaques, just reconstruct its actual top. Far curb forms solid support.
for name,line,lo,hi,h,width in [('near crest',near,u0-.35,last+.45,.04,.42),('far curb',far,u0,u1,.24858,.28)]:
 seg=np.linspace(lo,hi,int(np.ceil((hi-lo)/.30))+1)
 for a,b in zip(seg[:-1],seg[1:]):
  va=float(np.polyval(line,a));vb=float(np.polyval(line,b));va=(va+wallv(a))/2 if name=='near crest'else va;vb=(vb+wallv(b))/2 if name=='near crest'else vb;p0=xyz(a,va,g(a,nearv(a)if name=='near crest'else va)+h-.10);p1=xyz(b,vb,g(b,nearv(b)if name=='near crest'else vb)+h-.10)
  T=p1-p0;L=np.linalg.norm(T);T/=L;V=np.cross(T,up);V/=np.linalg.norm(V)
  box('1974 '+name,stone,(p0+p1)/2,T,V,up,[L/2+.002,width/2,.10])
# Solid fascia under the newly bounded far deck edge, visible where the
# original overlapping landing ended early. Inferred 0.5m stone depth.
for i in range(len(us)-1):
 if us[i]>u1:continue
 A=np.array(pa[i][-1]);B=np.array(pa[i+1][-1]);AA=A-up*.52;BB=B-up*.52;add('1974 far platform fascia',stone,[A,B,BB,AA],[(0,1,2,3)])
def rail(name,feet,tops,nearStyle):
 for j,(B,T)in enumerate(zip(feet,tops)):
  box(name+' foot plates',iron,B-up*.006,axis,norm,up,[.055,.060,.009])
  M=B+(T-B)*.43
  beam(name+' lower curved powder coated posts',iron,B,M,.047,.030)
  if nearStyle:
   for sign in [-1,1]:beam(name+' paired stainless upper post straps',steel,M+axis*.018*sign,T+axis*.018*sign,.016,.018)
  else:beam(name+' dark slim upper posts',iron,M,T,.034,.023)
  for sign in [-1,1]:tube(name+' mounting bolts',steel,B+axis*.035*sign,B+axis*.035*sign+up*.012,.007,6)
 for j in range(len(feet)-1):
  tube(name+' rounded top handrail',iron,tops[j],tops[j+1],.025,12)
  for f in [.13,.26,.39,.52,.65,.78]:
   a=feet[j]+(tops[j]-feet[j])*f;b=feet[j+1]+(tops[j+1]-feet[j+1])*f
   tube(name+' thin infill rods',rodmat,a,b,.0085,8)
# Fit smooth actual near rail top heights and lateral lean while retaining
# six distinct post along-stations measured in two cameras.
topFit=np.polyfit(uf,UT[:,1],1);topSide=np.polyfit(uf,(UT-c)@norm,1);topAlong=(UT-c)@axis
NF=[];NT=[]
for j,u in enumerate(uf):
 v=nearv(u);NF.append(xyz(u,v,g(u,v)+.04));NT.append(xyz(float(topAlong[j]),float(np.polyval(topSide,u)),float(np.polyval(topFit,u))))

leftU=u0-.55;leftV=nearv(u0)-.18;leftB=xyz(leftU,leftV,g(u0,nearv(u0))+.04);leftT=xyz(leftU,leftV-.03,leftB[1]+.83)
rightU=last+.38;rightV=nearv(last);rightB=xyz(rightU,rightV,g(last,nearv(last))+.04);rightT=xyz(rightU,rightV,rightB[1]+.82)
rail('1974 near measured guard',np.array([leftB]+NF+[rightB]),np.array([leftT]+NT+[rightT]),True)
# Small inferred return pier only at the actual right endpoint where source
# photos show a masonry termination; prevents unsupported free-floating tube.
box('1974 right terminating stone block',stone,xyz(rightU+.13,rightV,g(last,nearv(last))+.27),axis,norm,up,[.20,.24,.27])

# Far guard three reliable distinct posts and actual right turn. Left
# continuation to observed near span start is limited inference.
fU=np.r_[u0,farU];feet=[];tops=[]
for j,u in enumerate(fU):
 v=farv(u);base=g(u,v)+.24858;feet.append(xyz(u,v,base))
 if j==0:tops.append(xyz(u+.02,v-.12,base+.75))
 else:
  Tu=float((FT[j-1]-c)@axis);Tv=float((FT[j-1]-c)@norm);tops.append(xyz(Tu,Tv,base+.75))
rail('1974 far measured guard',np.array(feet),np.array(tops),False)
for name,(m,V,F)in buffers.items():
 me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);me.materials.append(m);new.append(ob)
# Object-local compatible region shader gates preserve original external
# geometry and actual existing main walkway. The old floor cannot peek
# through the rebuilt lower cell, and old rods cannot duplicate new ones.
records=[]
def gate_material(ob,index,kind):
 old=ob.material_slots[index].material
 if old is None or not old.use_nodes:return
 m=old.copy();m.name='1974 local platform structural gate '+old.name;n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output')
 if not out or not out.inputs['Surface'].links:return
 orig=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry').outputs['Position']
 def calc(op,a,b):
  q=n.new('ShaderNodeMath');q.operation=op
  for j,v in enumerate([a,b]):
   if hasattr(v,'node'):l.new(v,q.inputs[j])
   else:q.inputs[j].default_value=float(v)
  return q.outputs[0]
 def dot(v,vec):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(v,q.inputs[0]);q.inputs[1].default_value=w(vec);return q.outputs['Value']
 d=n.new('ShaderNodeVectorMath');d.operation='SUBTRACT';l.new(pos,d.inputs[0]);d.inputs[1].default_value=w(c);u=dot(d.outputs['Vector'],axis);v=dot(d.outputs['Vector'],norm);sep=n.new('ShaderNodeSeparateXYZ');l.new(pos,sep.inputs[0]);z=sep.outputs['Z']
 def mul(a,b):return calc('MULTIPLY',a,b)
 def add(a,b):return calc('ADD',a,b)
 def sub(a,b):return calc('SUBTRACT',a,b)
 def gt(a,b):return calc('GREATER_THAN',a,b)
 def lt(a,b):return calc('LESS_THAN',a,b)
 nearV=add(mul(u,float(near[0])),float(near[1]));farV=add(mul(u,float(far[0])),float(far[1]));gY=add(add(mul(u,float(fit[1])),mul(v,float(fit[2]))),float(fit[0]))
 t=calc('MINIMUM',calc('MAXIMUM',mul(sub(u,u1),1/(ur-u1)),0),1)
 farBound=add(mul(sub(1,t),sub(farV,.10)),mul(t,2.4))
 wide=mul(gt(u,ul),lt(u,ur));inside=mul(wide,mul(gt(v,add(nearV,.10)),lt(v,farBound)))
 nearBand=mul(mul(gt(u,u0-.55),lt(u,last+.45)),mul(gt(v,sub(nearV,.73)),lt(v,add(nearV,.63))))
 if kind=='floor':mask=mul(inside,gt(z,sub(gY,.18)))
 elif kind=='guard':mask=mul(calc('MAXIMUM',inside,nearBand),gt(z,add(gY,.035)))
 elif kind=='wall':mask=mul(nearBand,gt(z,-6.38))
 else:mask=calc('MAXIMUM',mul(nearBand,gt(z,add(gY,.02))),mul(inside,mul(gt(v,add(nearV,.2)),gt(z,sub(gY,.12)))))
 tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(mask,mx.inputs[0]);l.new(orig,mx.inputs[1]);l.new(tr.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface']);records.append((ob,index,old,m,kind))
for name in ['1656 upper path scoped to fitted landward edge','1703 source-bounded stair and connected landing','1742 source-constrained long recessed stair and guard']:
 ob=bpy.data.objects.get(name);assert ob
 for i,slot in enumerate(ob.material_slots):
  m=slot.material.name if slot.material else ''
  if name.startswith('1656'):gate_material(ob,i,'floor')
  elif 'guard' in m.lower()or 'infill' in m.lower():gate_material(ob,i,'guard')
  elif name.startswith('1703') and ('landing pavement'in m or 'stone slabs'in m or 'warning segments'in m):gate_material(ob,i,'floor')
  elif name.startswith('1703') and 'retaining wall' in m:gate_material(ob,i,'curb')
  elif name.startswith('1742') and ('top wall'in m or 'lower wall band'in m or 'height-colour stone continuation'in m):gate_material(ob,i,'wall')
# Actual source reserve camera crop larger than existing sign test, from fixed
# new structural cell plus actual wall region; no target image in fit.
f=json.load(open(O/'wall-reserve-camera-frames-private.json'));Q=np.array([p for row in pa for p in row]+NF+NT+feet+tops);Q=np.r_[Q,[xyz(u0,nearv(u0),-5.6),xyz(last,nearv(last),-5.6)]]
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Actual structural visual trial on bounded cell, exact measured source rail and actual photo ground material with inferred extension. Old overlapping visual geometry locally masked, collision not yet updated; main upper path preserved. Three whole-photo reserves no training.','newWallFrontMatchesActualSupportPlane':True,'newObjects':len(new),'matchedOldMaterials':[(o.name,m.name,k)for o,i,orig,m,k in records],'views':[]}
for row in [64,66,70]:
 q=f[str(row)];C=np.array(q['C']);A=np.array(q['frame']);cam.location=w(C);cam.rotation_euler=(w(q['target'])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*q['F']/q['W'];s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];s.render.resolution_percentage=50;s.render.use_border=s.render.use_crop_to_border=True
 co=(Q-C)@A.T;px=(co[:,:2]/co[:,2,None]*q['F']+[q['W']/2,q['H']/2])*.5;x,y=np.maximum(np.floor(px.min(0)-30).astype(int),0);X,Y=np.minimum(np.ceil(px.max(0)+30).astype(int),[900,600]);crop=[int(i)for i in [x,y,X,Y]];s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for variant in ['prior','cell']:
  for ob in new:ob.hide_render=variant=='prior'
  for ob,i,orig,m,k in records:ob.material_slots[i].material=orig if variant=='prior'else m
  bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-platform-refined{row}-{variant}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':row,'variant':variant,'crop':crop,'seconds':time.time()-t});(O/'stairwell-platform-cell-refined-render-public.json').write_text(json.dumps(rep,indent=2))
