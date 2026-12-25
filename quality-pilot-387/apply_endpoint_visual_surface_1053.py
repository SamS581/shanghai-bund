"""Reversible visual-only exterior continuation of mapped shoreline pavement.
Attach to actual terminal deck mesh/rail cap vertices. Fixed physical surface,
continuous curb, wall, post/cap profile; training source color alpha only
where corroborated. No navigation, no exact unseen survey assertions."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'endpoint-surface-1052';plan=json.load(open(d/'plan-1052-private.json'))['plans']
patterns={q['tile']:q for q in json.load(open(p/'paving-patterns.json'))['tiles']}
anchors=json.load(open(p/'endpoint-native-1044/manual-shade-tracks-1048-public.json'))['southAnchors']
E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
Pav=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 zz=np.clip(z,E[0,0],E[-1,0]);a,b,c=Pav['planeYXZ'];y=a*x+b*zz+c
 for q in Pav['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((zz-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*zz+c)*t
 return y
def world(o):
 v=np.array([o.matrix_world@v.co for v in o.data.vertices]);return v[:,[0,2,1]]*[1,1,-1]
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def mesh(name,V,F,mat,uv=None):
 # Blender coordinates (x,-z,y), positive up from world y.
 V=np.array(V,dtype=float);m=bpy.data.meshes.new(name);m.from_pydata((V[:,[0,2,1]]*[1,-1,1]).tolist(),[],[tuple(int(v) for v in f) for f in F]);m.update();o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);m.materials.append(mat)
 if uv is not None:
  L=m.uv_layers.new(name='1053 atlas')
  for f in m.polygons:
   for li in f.loop_indices:L.data[li].uv=uv[m.loops[li].vertex_index]
 o['1053 visual only']=True
 return o
def matbasic(name,c,rough=.65,metal=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
def mathnode(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def sr(c):return c/12.92 if c<.04045 else ((c+.055)/1.055)**2.4
matRail=bpy.data.materials.get('dark powder-coated iron') or matbasic('1053 charcoal metal',(.055,.06,.063),.45,.68)
matStone=bpy.data.materials.get('stone structure') or matbasic('1053 stone',(.22,.21,.19),.8)
matEarth=matbasic('1053 planting dark soil',(.045,.047,.036),.92)
values=[];objects=[];report=[]
def physical_paving(direction,tile):
 base=bpy.data.materials['physically tiled paving '+tile];pat=patterns[tile];ma=matbasic('1053 '+direction+' approximate stone paving',(.22,.21,.20),.75);n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(pos.outputs['Position'],sep.inputs[0]);X=sep.outputs['X'];Z=mathnode(n,l,'MULTIPLY',sep.outputs['Y'],-1.)
 # Match measured nearby stripe orientation, repeated only as visual estimate.
 phase=mathnode(n,l,'SUBTRACT',mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',Z,mathnode(n,l,'MULTIPLY',X,pat['slopeDzDx'])),pat['pitchM']),pat['phaseCenter'])
 f=mathnode(n,l,'ABSOLUTE',mathnode(n,l,'SUBTRACT',mathnode(n,l,'FRACT',mathnode(n,l,'ADD',phase,.5)),.5))
 mix=n.new('ShaderNodeMixRGB');l.new(mathnode(n,l,'GREATER_THAN',f,pat['bandWidthFraction']/2),mix.inputs[0])
 for j,k in [(1,'darkRGBGray'),(2,'lightRGBGray')]:
  # Use actual nearby repeat tone in linear reflectance, physically shaded.
  a=sr(pat[k]);mix.inputs[j].default_value=(a,a*.985,a*.965,1)
 uv=n.new('ShaderNodeCombineXYZ');l.new(X,uv.inputs['X']);l.new(Z,uv.inputs['Y'])
 im=n.new('ShaderNodeTexImage');im.image=base.node_tree.nodes.get('Image Texture').image;im.extension='REPEAT';l.new(uv.outputs[0],im.inputs[0])
 bw=n.new('ShaderNodeRGBToBW');l.new(im.outputs['Color'],bw.inputs[0]);v=n.new('ShaderNodeMapRange');v.clamp=True;v.inputs['From Min'].default_value=.12;v.inputs['From Max'].default_value=.85;v.inputs['To Min'].default_value=.70;v.inputs['To Max'].default_value=1.18;l.new(bw.outputs[0],v.inputs['Value'])
 mod=n.new('ShaderNodeMixRGB');mod.blend_type='MULTIPLY';mod.inputs[0].default_value=.85;l.new(mix.outputs[0],mod.inputs[1]);l.new(v.outputs['Result'],mod.inputs[2])
 rough=n.new('ShaderNodeTexImage');rough.image=base.node_tree.nodes.get('Image Texture.001').image;rough.extension='REPEAT';l.new(uv.outputs[0],rough.inputs[0]);l.new(rough.outputs['Color'],bs.inputs['Roughness'])
 normal=n.new('ShaderNodeTexImage');normal.image=base.node_tree.nodes.get('Image Texture.002').image;normal.extension='REPEAT';l.new(uv.outputs[0],normal.inputs[0]);nm=n.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.28;l.new(normal.outputs['Color'],nm.inputs['Color']);l.new(nm.outputs[0],bs.inputs['Normal'])
 # Sparse actual training atlas is a soft dusk-only color contribution.
 # No color transferred on unsupported texels, and no source shadow claim.
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/(direction+'-training-ortho-rgba-private.png')),check_existing=True);tex.extension='CLIP';tc=n.new('ShaderNodeUVMap');tc.uv_map='1053 atlas';l.new(tc.outputs[0],tex.inputs[0])
 gate=n.new('ShaderNodeValue');gate.name='1053 dusk native alpha';values.append(gate)
 col=n.new('ShaderNodeMixRGB');l.new(mathnode(n,l,'MULTIPLY',tex.outputs['Alpha'],gate.outputs[0]),col.inputs[0]);l.new(mod.outputs[0],col.inputs[1]);l.new(tex.outputs['Color'],col.inputs[2]);l.new(col.outputs[0],bs.inputs['Base Color'])
 return ma
def ribbon(name,z,left,right,yl,yr,mat):
 V=np.stack([np.c_[left,yl,z],np.c_[right,yr,z]],axis=1).reshape(-1,3);F=[(i*2,i*2+1,(i+1)*2+1,(i+1)*2) for i in range(len(z)-1)]
 if z[1]<z[0]:F=[tuple(f[::-1]) for f in F]
 return mesh(name,V,F,mat)
def section(name,z,left,right,bottom,top,mat):
 V=np.stack([np.c_[left,bottom,z],np.c_[right,bottom,z],np.c_[right,top,z],np.c_[left,top,z]],axis=1).reshape(-1,3);F=[]
 for i in range(len(z)-1):
  for j in range(4):F.append((4*i+j,4*i+(j+1)%4,4*(i+1)+(j+1)%4,4*(i+1)+j))
 F.extend([(0,1,2,3),tuple(range(len(V)-1,len(V)-5,-1))])
 return mesh(name,V,F,mat)
def posts(name,points,mat):
 vs=[];fs=[]
 for z,x,y in points:
  i=len(vs);w=.045;dep=.045
  for Y,X in [(y,x-.32),(y+1.10,x)]:
   vs.extend([(X-w,Y,z-dep),(X+w,Y,z-dep),(X+w,Y,z+dep),(X-w,Y,z+dep)])
  fs.extend([tuple(i+k for k in f) for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
 return mesh(name,vs,fs,mat)
def cone(name,x,z,y0,y1,r0,r1,mat,N=12):
 V=[(x+r*math.cos(2*math.pi*i/N),y,z+r*math.sin(2*math.pi*i/N)) for y,r in [(y0,r0),(y1,r1)] for i in range(N)]
 F=[(i,(i+1)%N,(i+1)%N+N,i+N) for i in range(N)]+[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]
 return mesh(name,V,F,mat)
# Shade style measured from source centers, all unobserved shape inferred.
matShade=matbasic('1053 pale warm lamp glass',(.78,.71,.43),.3);shadeBS=matShade.node_tree.nodes.get('Principled BSDF');shadeBS.inputs['Emission Color'].default_value=(1,.78,.35,1)
foregroundMark=[]
for direction,sign,tile in [('north',-1,'tile-00'),('south',1,'tile-12')]:
 t=np.asarray(plan[direction]['stationsM']);zz,west,east,y=t.T;z0=zz[0];D=abs(zz[-1]-z0);dist=abs(zz-z0)
 # Extract exact physical deck endpoint, not nominal route envelope.
 old=bpy.data.objects['photographic paving band '+tile];PV=world(old);zEdge=float(PV[:,2].min() if sign<0 else PV[:,2].max());ed=PV[np.abs(PV[:,2]-zEdge)<.35]
 assert len(ed)>1,(direction,len(ed));deckW,deckE=float(ed[:,0].min()),float(ed[:,0].max())
 # Do not distort survey geometry. Join at physical mesh edge; blend
 # approximate exterior width from it over the first 12 m.
 actualDist=abs(zEdge-z0);seamY=float(np.median(ed[:,1]))
 R=world(bpy.data.objects['solid continuous rail cap']);zRail=float(R[:,2].min() if sign<0 else R[:,2].max());re=R[np.abs(R[:,2]-zRail)<.25];railX=float(np.mean(re[re[:,1]>re[:,1].max()-.06,0]));railTop=float(re[:,1].max())
 # Keep plan aligned, but update its first row to exact existing mesh.
 if abs(zEdge-z0)>3:raise RuntimeError(('deck end unexpected',direction,zEdge,z0))
 de=np.clip((dist-actualDist)/12,0,1);blend=1-smooth(de);west=west+(deckW-west[0])*blend
 # Deck may protrude slightly beyond rail: preserve existing edge offset.
 edgeOffset=np.clip(deckE-railX,-.75,1.5)
 east=east+(railX-east[0])*blend
 zStart=zEdge-sign*.025
 ds=np.r_[0.,np.arange(max(.75,actualDist+.75),D,1.),D];z=np.r_[zStart,z0+sign*ds[1:]]
 W=np.interp(ds,dist,west);W[0]=deckW
 Rl=np.interp(ds,dist,east);Rl[0]=railX
 Ed=Rl+edgeOffset;Ed[0]=deckE
 Y=gy((W+Ed)/2,z);Y[0]=seamY
 assert np.min(Ed-W)>4,(direction,float(np.min(Ed-W)))
 # Subdivide width for texture and surface detail. UV v increases away
 # from capture; flip image row as standard Blender UV.
 u=np.linspace(0,1,17);X=W[:,None]*(1-u)+Ed[:,None]*u;Z=np.broadcast_to(z[:,None],X.shape);G=gy(X,Z);G[0,:]=np.interp(X[0,:],np.sort(ed[:,0]),ed[np.argsort(ed[:,0]),1])-.003
 gaze=np.stack([X,G,Z],-1).reshape(-1,3);ids=np.arange(X.size).reshape(X.shape);F=[]
 for i in range(len(z)-1):
  for j in range(len(u)-1):
   q=(ids[i,j],ids[i,j+1],ids[i+1,j+1],ids[i+1,j]);F.append(q if sign>0 else q[::-1])
 uv=np.stack(np.broadcast_arrays(u[None,:],1-ds[:,None]/D),-1).reshape(-1,2)
 ma=physical_paving(direction,tile);objects.append(mesh('1053 '+direction+' continuous visual deck',gaze,F,ma,uv))
 # Side wall down to existing low underlying land and a modest west planter.
 objects.append(ribbon('1053 '+direction+' river-facing retaining wall',z,Ed,Ed,Y-.015,np.full_like(Y,-4.35),matStone))
 objects.append(section('1053 '+direction+' curb',z,Rl-.28,Rl+.10,Y,Y+.18,matStone))
 objects.append(section('1053 '+direction+' west plinth',z,W-.45,W+.03,Y-.015,Y+.48,matStone))
 objects.append(ribbon('1053 '+direction+' planting surface',z,W-4.,W-.45,Y+.24,Y+.44,matEarth))
 # Rail center begins at current actual cap endpoint, not deck endpoint;
 # suppress overlapping geometry inside old physical rail.
 rs=max(0,abs(zRail-z0));rz=z0+sign*np.r_[rs,np.arange(rs+.8,D,.8),D]
 rz[0]=zRail;rd=abs(rz-z0);rx=np.interp(rd,dist,east);rx[0]=railX;ry=gy(rx,rz);h=ry+1.1;h[0]=railTop
 objects.append(section('1053 '+direction+' rail top cap',rz,rx-.05,rx+.05,h-.055,h,matRail))
 for j,f in enumerate([.27,.46,.65,.84]):
  x=rx-.32*(1-f);yy=ry+f*1.10
  objects.append(section(f'1053 {direction} tension line {j}',rz,x-.012,x+.012,yy-.012,yy+.012,matRail))
 pd=np.arange(rs+1.1,D,1.4);pz=z0+sign*pd;px=np.interp(pd,dist,east);py=gy(px,pz)
 objects.append(posts('1053 '+direction+' repetitive railing posts',list(zip(pz,px,py)),matRail))
 # Actual source two southern lamp centers; third and further lamps are
 # provisional inferred repetition, not identified survey objects.
 lampRows=[]
 if direction=='south':
  for a in anchors[:2]:
   x,top,zL=a['worldM'];lampRows.append((zL,x,top,'two-view-plus reserve supported shade anchor'))
  zL=anchors[2]['worldM'][2];x=anchors[2]['worldM'][0];top=anchors[2]['worldM'][1];lampRows.append((zL,x,top,'provisional shade anchor'))
  start=anchors[2]['worldM'][2]+10.25
  for zL in np.arange(start,z[-1]-5,10.25):x=float(np.interp(abs(zL-z0),dist,east));lampRows.append((zL,x,float(gy(x,zL)+4.17),'estimated repeated style'))
 else:
  for zL in np.arange(z0-10,z[-1]+5,-10.25):x=float(np.interp(abs(zL-z0),dist,east));lampRows.append((zL,x,float(gy(x,zL)+4.17),'estimated repeated style'))
 for j,(zL,x,top,status) in enumerate(lampRows):
  g=float(gy(x,zL));stem=cone(f'1053 {direction} lamp {j} tapered stem',x,zL,g,top-.30,.045,.034,matRail);objects.append(stem)
  shade=cone(f'1053 {direction} lamp {j} lantern',x,zL,top-.28,top+.24,.105,.22,matShade,8);objects.append(shade)
  objects.append(cone(f'1053 {direction} lamp {j} dark lantern cap',x,zL,top+.24,top+.30,.23,.19,matRail,8))
  foregroundMark.append({'direction':direction,'stationM':float(zL),'xM':float(x),'shadeCenterM':float(top),'status':status})
 report.append({'direction':direction,'actualDeckSeamZ':zEdge,'seamWidthM':deckE-deckW,'seamElevationM':seamY,'railSeamZ':zRail,'railSeamX':railX,'railTopM':railTop,'finalWidthRangeM':[float((Ed-W).min()),float((Ed-W).max())],'newVisualStations':len(z),'deckFaces':len(F),'posts':len(pd),'lamps':len(lampRows)})
 # Save precise actual applied geometry for validation and optional crowd.
 (d/(direction+'-applied-1053-private.json')).write_text(json.dumps({'stationsM':np.c_[z,W,Ed,Y,Rl].tolist(),'zStart':zStart,'estimated':True}))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for v in values:v.outputs[0].default_value=.28 if mode=='dusk' and os.getenv('BUND_EXTENSION_ATLAS','1')=='1' else 0.
 shadeBS.inputs['Emission Strength'].default_value=0. if mode=='day' else 2.4 if mode=='dusk' else 5.0
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1053-public.json').write_text(json.dumps({'directions':report,'lampAnchors':foregroundMark,'newObjects':len(objects),'limits':'Actual old deck endpoint seam, approximate exterior mapped strip, estimated rail/lamps/stone profile and sparse training photo alpha. Source geometry outside survey not exact, no walkable extension. Scene WIP candidate pending actual reserved camera and walking-eye render.'},indent=2))
print('1053 extension',report,flush=True)
