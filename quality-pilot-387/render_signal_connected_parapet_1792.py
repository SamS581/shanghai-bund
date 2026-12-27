"""Rebuild the long visible western wall and graded stone pavement as continuous physical surfaces.
The last 8–10 m are an explicitly inferred visual continuation, not an extended navigation route.
"""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-south-stone-parapet-1767';B=J/'signal-south-parapet-next-1773';D=J/'signal-middle-parapet-1780';C=J/'signal-south-parapet-views-1769';R=J/'signal-connected-parapet-1783';O=J/'signal-connected-parapet-render-1792';O.mkdir(exist_ok=True)
old=json.load(open(A/'parapet-join-private.json'));fit=json.load(open(D/'joint-middle-wall-public.json'));P=np.asarray(fit['wallTopXYZ']);Q=np.asarray(fit['wallBaseXYZ']);T=np.vstack([np.array([q['wallTopXYZ']for q in old]),P]);Z=T[:,2];H=np.r_[np.array([q['wallBaseY']for q in old]),Q[:,1]];Jold=json.load(open(R/'connected-join-private.json'));good=[q for q in Jold if q['status']=='found'and q['oldEdgeOffsetM']<8];stripe=json.load(open(R/'connected-paving-bands-public.json'))['candidateBands'];s=bpy.context.scene;c=s.camera
cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(B/'parapet-camera-public.json'))['views']if q['row']>=81});res=[78,79,80,85];crop=[0,490,1100,830]
rep={'limits':'Continuous measured/conditional parapet top/base chain across two photographed plinths. Broad grade from measured wall base to existing far deck edge replaces steep old strip. Last ~9m of surface is inferred visual continuation; no route extension, no surveyed exact deck elevation. Physical striped stone from training-only observations. Existing local guards clipped only if near prior wall boundary.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-tt});(O/'connected-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 if not (O/(str(i)+'-baseline.png')).exists():look(i);render(str(i)+'-baseline')
 else:rep['actualViews'].append({'label':str(i)+'-baseline','reusedExactCP895':True})
# 0.35 m longitudinal grid, slightly extended through measured second plinth cap; no inferred new walk control.
zend=607.5;zs=np.linspace(Z.min(),zend,int(np.ceil((zend-Z.min())/.35))+1)
def interp(z,vals):
 if z<=Z[-1]:return float(np.interp(z,Z,vals))
 return float(vals[-1]+(z-Z[-1])*(vals[-1]-vals[-2])/(Z[-1]-Z[-2]))
def top(z):return np.array([interp(z,T[:,0]),interp(z,T[:,1]),z])
rows=[];deck=bpy.data.objects['1656 upper path scoped to fitted landward edge'];inv=deck.matrix_world.inverted();vdir=inv.to_3x3()@Vector((0,0,-1))
def hit(xz):
 ok,p,n,ix=deck.ray_cast(inv@Vector((xz[0],-xz[1],10.)),vdir,distance=30.);return float((deck.matrix_world@p).z)if ok else None
previous=(17.,-2.43);inferred=0
for z in zs:
 p=top(z);a=top(max(zs[0],z-.15));b=top(min(zs[-1],z+.15));u=b[[0,2]]-a[[0,2]];u/=np.linalg.norm(u);n=np.array([u[1],-u[0]]);X=p[[0,2]];base=interp(z,H)
 samples=[(t,hit(X+n*t))for t in np.arange(0,20.01,.25)];found=[(t,y)for t,y in samples if y is not None]
 if len(found)>12:
  width,far=found[-1];width=min(width,18.75);far=hit(X+n*width) or far;previous=(width,far);inf=False
 else:
  width,far=previous;far=min(base-.12,far);inf=True;inferred+=1
 rows.append((p,base,n,float(width),float(far),inf))
rep['sampledWallStations']=len(rows);rep['inferredDeckStations']=inferred;rep['widthRangeM']=[min(q[3]for q in rows),max(q[3]for q in rows)]
# Only original material-gated guard geometry within 0.95m of existing west deck edge.
ob=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];bm=bmesh.new();bm.from_mesh(ob.data);matnames={i:m.name for i,m in enumerate(ob.data.materials)};invob=ob.matrix_world.inverted();oldline=np.array([q['oldJoinXZ']for q in good]);zmin,zmax=oldline[:,1].min(),oldline[:,1].max();kill=[];partial=[]
def clip(poly,lev,lower):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  ia=a[2]<=lev if lower else a[2]>=lev;ib=b[2]<=lev if lower else b[2]>=lev
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(lev-a[2])/(b[2]-a[2]))
 return np.array(out)
for f in list(bm.faces):
 if matnames.get(f.material_index) not in ('1651 inferred six cable rails','1651 inferred matte iron rail'):continue
 p=np.array([tuple(ob.matrix_world@v.co)for v in f.verts])[:,[0,2,1]];p[:,2]*=-1
 if p[:,1].min()<-3.6 or p[:,1].max()>1.1 or p[:,2].max()<zmin or p[:,2].min()>zmax:continue
 dist=np.linalg.norm(p[:,None,[0,2]]-oldline[None,:,:],axis=2).min(1)
 if np.min(dist)>1.0 or np.median(dist)>1.15:continue
 kill.append(f)
 for lev,lower in [(zmin,True),(zmax,False)]:
  q=clip(p,lev,lower)
  if len(q)>=3:partial.append((q,f.material_index))
assert 20<len(kill)<5000,len(kill);rep['clippedGuardFaces']=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY')
for p,mi in partial:
 try:f=bm.faces.new([bm.verts.new(invob@w(v))for v in p]);f.material_index=mi
 except ValueError:pass
bm.to_mesh(ob.data);bm.free();ob.data.update();rep['retainedEndFragments']=len(partial)
def mat(name,rgb,rough=.75,metal=0,em=0):
 m=bpy.data.materials.new('1792 '+name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em:b.inputs['Emission Color'].default_value=(*rgb,1);b.inputs['Emission Strength'].default_value=em
 return m
stone=mat('physical weathered granite wall',[.36,.355,.34]);cap=mat('pale stone coping',[.46,.45,.42]);seam=mat('dark stone seam',[.19,.195,.19]);support=mat('retaining backing',[.32,.31,.29])
for m in [stone,cap,support]:
 nd=m.node_tree.nodes;lk=m.node_tree.links;b=next(q for q in nd if q.type=='BSDF_PRINCIPLED');g=nd.new('ShaderNodeNewGeometry');tex=nd.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=65;tex.inputs['Detail'].default_value=3;lk.new(g.outputs['Position'],tex.inputs['Vector']);r=nd.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.12;r.color_ramp.elements[0].color=(.75, .75, .72,1);r.color_ramp.elements[1].position=.88;r.color_ramp.elements[1].color=(1,1,.97,1);lk.new(tex.outputs['Fac'],r.inputs[0]);mix=nd.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.35;mix.inputs[1].default_value=b.inputs['Base Color'].default_value;lk.new(r.outputs[0],mix.inputs[2]);lk.new(mix.outputs[0],b.inputs['Base Color']);bump=nd.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.004;lk.new(tex.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs['Normal'],b.inputs['Normal'])
V=[];F=[];M=[]
def v3(xz,y):return [float(xz[0]),float(y),float(xz[1])]
def boxrect(a,b,n,lo,hi,depth,mi):
 i=len(V);z0,z1=lo;y0,y1=hi;V.extend([v3(a,z0),v3(b,z1),v3(b-n*depth,z1),v3(a-n*depth,z0),v3(a,y0),v3(b,y1),v3(b-n*depth,y1),v3(a-n*depth,y0)])
 for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:F.append([i+j for j in f]);M.append(mi)
for k in range(len(rows)-1):
 p,b,n,_,_,_=rows[k];q,b1,n1,_,_,_=rows[k+1];a=p[[0,2]];z=q[[0,2]];nn=(n+n1)/2;nn/=np.linalg.norm(nn)
 boxrect(a,z,nn,(b-.04,b1-.04),(p[1]-.1,q[1]-.1),.44,0);boxrect(a+nn*.04,z+nn*.04,nn,(p[1]-.11,q[1]-.11),(p[1],q[1]),.52,1)
 boxrect(a-nn*.44,z-nn*.44,nn,(-5.85,-5.85),(b,b1),.20,3)
 boxrect(a+nn*.005,z+nn*.005,nn,(b+.06,b1+.06),(b+.105,b1+.105),.02,2)
 if k%3==0:
  z1=a+(z-a)*.025;boxrect(a+nn*.008,z1+nn*.008,nn,(b+.1,b+.1),(p[1]-.12,p[1]-.12),.02,2)
# Both photographed plinths. Second width and mast foot have larger residuals; explicitly approximate model.
first=json.load(open(A/'plinth-step-public.json'))['features'];second=json.load(open(B/'next-plinth-fit-public.json'))['features'];sd=json.load(open(B/'second-plinth-detail-public.json'))['features']
for rc,lc,bc in [(first['right_front_cap']['worldXYZ'],first['left_front_cap']['worldXYZ'],first['right_front_base']['worldXYZ']),(second['frontRightCap']['worldXYZ'],sd['leftFrontCap']['worldXYZ'],second['frontRightBase']['worldXYZ'])]:
 a=np.asarray(rc);b=np.asarray(lc);l=np.asarray(bc);e=b[[0,2]]-a[[0,2]];nn=np.array([e[1],-e[0]])/np.linalg.norm(e)
 if nn[0]<0:nn=-nn
 boxrect(a[[0,2]],b[[0,2]],nn,(l[1],l[1]),(a[1]-.1,b[1]-.1),.60,0);boxrect(a[[0,2]]+nn*.03,b[[0,2]]+nn*.03,nn,(a[1]-.1,b[1]-.1),(a[1],b[1]),.68,1)
me=bpy.data.meshes.new('1792 continuous stone parapet and solid retaining wall');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in [stone,cap,seam,support]:me.materials.append(m)
for p,i in zip(me.polygons,M):p.material_index=i
o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o)
# Low-frequency training image color as physically lit stone variation; no source emission.
color=json.load(open(R/'connected-stone-color-public.json'));zlo,zhi=color['longitudinalZRange'];uv=me.uv_layers.new(name='measured wall color UV');vals=[]
for loop in me.loops:
 p=np.asarray(V[loop.vertex_index]);z=p[2];bot=interp(z,H);tt=top(z)[1];vals.extend([(z-zlo)/(zhi-zlo),(p[1]-bot)/max(tt-bot,.01)])
uv.data.foreach_set('uv',np.asarray(vals,np.float32));nd=stone.node_tree.nodes;lk=stone.node_tree.links;b=next(q for q in nd if q.type=='BSDF_PRINCIPLED')
previous=b.inputs['Base Color'].links[0].from_socket;tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(R/color['texturePrivateFile']));tex.image.pack();tex.extension='CLIP';tex.interpolation='Linear';uvn=nd.new('ShaderNodeTexCoord');lk.new(uvn.outputs['UV'],tex.inputs['Vector'])
lum=nd.new('ShaderNodeRGBToBW');lk.new(tex.outputs['Color'],lum.inputs[0]);remap=nd.new('ShaderNodeMapRange');remap.inputs['From Min'].default_value=.05;remap.inputs['From Max'].default_value=.30;remap.inputs['To Min'].default_value=.74;remap.inputs['To Max'].default_value=1.24;lk.new(lum.outputs[0],remap.inputs['Value'])
alpha=nd.new('ShaderNodeMath');alpha.operation='MULTIPLY';alpha.inputs[1].default_value=.67;lk.new(tex.outputs['Alpha'],alpha.inputs[0]);mix=nd.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';lk.new(alpha.outputs[0],mix.inputs[0]);lk.new(previous,mix.inputs[1]);lk.new(remap.outputs['Result'],mix.inputs[2]);lk.new(mix.outputs[0],b.inputs['Base Color']);rep['corroboratedWallColorTexels']=color['supportTexels']
# Broad continuous grade. Existing deck stays below; new vertices ramp to far edge, maintaining visual river edge.
V=[];F=[];UV=[];N=25
for p,base,n,width,far,inf in rows:
 for j in range(N):
  t=j/(N-1);off=width*t;xz=p[[0,2]]+n*off;smooth=t*t*(3-2*t);y=base*(1-smooth)+far*smooth
  yold=hit(xz)
  if yold is not None:y=max(y,yold+.006)
  V.append(v3(xz,y+.004))
for k in range(len(rows)-1):
 for j in range(N-1):
  ids=[k*N+j,(k+1)*N+j,(k+1)*N+j+1,k*N+j+1];F.append(ids)
  for ix in ids:
   k0,j0=divmod(ix,N);UV.extend([(rows[k0][0][2]-zs[0])/(zs[-1]-zs[0]),rows[k0][3]*j0/(N-1)/20])
floor=mat('continuous measured pattern stone',[.34,.34,.335]);nd=floor.node_tree.nodes;lk=floor.node_tree.links;b=next(q for q in nd if q.type=='BSDF_PRINCIPLED');uv=nd.new('ShaderNodeTexCoord');sep=nd.new('ShaderNodeSeparateXYZ');lk.new(uv.outputs['UV'],sep.inputs[0])
def math(op,a=None,b=None):
 n=nd.new('ShaderNodeMath');n.operation=op
 for k,q in enumerate([a,b]):
  if q is None:continue
  if isinstance(q,(int,float)):n.inputs[k].default_value=q
  else:lk.new(q,n.inputs[k])
 return n.outputs[0]
zz=math('ADD',float(zs[0]),math('MULTIPLY',sep.outputs['X'],float(zs[-1]-zs[0])));ac=math('MULTIPLY',sep.outputs['Y'],20.);bands=[]
for q in stripe:
 center=math('ADD',float(q['zAtWall']),math('MULTIPLY',ac,float(q['dzPerAcrossM'])));diff=math('ABSOLUTE',math('SUBTRACT',zz,center));bands.append(math('LESS_THAN',diff,.39))
band=bands[0]
for q in bands[1:]:band=math('MAXIMUM',band,q)
mix=nd.new('ShaderNodeMixRGB');lk.new(band,mix.inputs[0]);mix.inputs[1].default_value=(.34,.34,.335,1);mix.inputs[2].default_value=(.16,.18,.18,1)
g=nd.new('ShaderNodeNewGeometry');tex=nd.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=72;tex.inputs['Detail'].default_value=2;lk.new(g.outputs['Position'],tex.inputs['Vector']);bump=nd.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.15;bump.inputs['Distance'].default_value=.005;lk.new(tex.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs['Normal'],b.inputs['Normal'])
seams=[]
for q,sp in [(zz,.9),(ac,.6)]:seams.append(math('LESS_THAN',math('FLOORED_MODULO',q,sp),.008))
grout=nd.new('ShaderNodeMixRGB');lk.new(math('MAXIMUM',*seams),grout.inputs[0]);lk.new(mix.outputs[0],grout.inputs[1]);grout.inputs[2].default_value=(.17,.17,.16,1);lk.new(grout.outputs[0],b.inputs['Base Color'])
me=bpy.data.meshes.new('1792 connected graded photographic-pattern stone deck');me.from_pydata([tuple(w(x))for x in V],[],F);me.update();me.materials.append(floor);uv=me.uv_layers.new(name='continuous physical wall coordinates');uv.data.foreach_set('uv',np.asarray(UV,np.float32).ravel());o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o)
rep['deckQuads']=len(F);rep['physicalStripeCount']=len(stripe);rep['wallLengthM']=float(np.linalg.norm(np.diff(np.array([q[0]for q in rows]),axis=0),axis=1).sum())
# Two visual lamp masts anchored to observed plinth feet, first measured height, second same estimated type.
firstL=json.load(open(A/'parapet-lamp-fit-public.json'));head0=np.array(firstL['features']['light_center']['worldXYZ']);base0=np.array(firstL['features']['base']['worldXYZ']);top0=np.array(firstL['features']['top']['worldXYZ']);base1=np.array(sd['mastBase']['worldXYZ'])
gray=mat('rectangular matte lamp mast',[.23,.245,.245],.58,.35);lamp=mat('warm pale lamp diffuser',[.86,.88,.70],.39,0,2.4)
for base,head,top in [(base0,head0,top0),(base1,base1+(head0-base0),base1+(top0-base0))]:
 for y,height,scale,m in [(base[1],head[1]-base[1]-.16,.15,gray),(head[1]-.16,.35,.18,lamp),(head[1]+.19,top[1]-head[1]-.19,.15,gray)]:
  bpy.ops.mesh.primitive_cube_add(size=1,location=w([base[0],y+height/2,base[2]]));o=bpy.context.object;o.name='1792 photographed plinth lamp visual approximation';o.dimensions=(scale,scale,height);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(m)
for i in res:look(i);render(str(i)+'-candidate')
look(77,False);s.render.resolution_x=900;s.render.resolution_y=695;render('actual-translated77');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-connected-parapet-1792.blend'))
