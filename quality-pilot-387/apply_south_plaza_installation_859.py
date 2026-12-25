"""Capture-era curved illuminated installation seen in ten southern photos.
Central bowl geometry fit from actual multi-view visible rims; surround
uses sparse observed angular radial profile and explicitly inferred smooth
topology. Solid closed meshes, no billboard, no copied moving persons or
exact logos. Static approximate illumination states, actual validation
required; not claimed present-day permanent structure."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'south-plaza-structure-856';r=json.load(open(d/'bowl-857-public.json'));s=json.load(open(d/'surround-858-public.json'))
C=np.array(r['topRingCenterWorldM']);cx,yt,cz=C;rb=r['lowerRadiusM'];rt=r['topRadiusM'];yb=r['lowerRingHeightM'];st=np.array(r['topRimPlaneSlopeXZ']);sb=np.array(r['lowerRimPlaneSlopeXZ']);assert r['minimumRimSeparationM']>.30
base=-3.38;N=160;theta=np.linspace(0,2*np.pi,N,endpoint=False);angles=np.deg2rad([0,30,60,90,120,150,180,210,240,270,300,330,360])
# Sparse depth support only on visible sectors, smooth inferred continuation
# behind the installation. Outer radius and top height remain within the
# corroborated profile envelope (no exact reconstructed topology claim).
ro=np.array([7.25,7.10,6.15,5.80,5.35,5.3,5.4,6.0,7.35,8.15,8.3,7.9,7.25])
yo=np.array([-2.64,-2.55,-1.2,-.17,.05,.14,.18,.05,-.25,-.70,-1.45,-2.34,-2.64])
from mathutils import Euler
def B(x,y,z):return (float(x),float(-z),float(y))
def mat(name,col,rough=.55,metal=0.,emit=None,pattern=False):
 m=bpy.data.materials.new('859 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
 n=m.node_tree.nodes;l=m.node_tree.links;tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=65 if pattern else 16;noise.inputs['Detail'].default_value=3;l.new(tc.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.19 if pattern else .10;bump.inputs['Distance'].default_value=.009;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 if emit is not None:bs.inputs['Emission Color'].default_value=(*emit,1);bs.inputs['Emission Strength'].default_value=0.
 return m
gold=mat('satin pale champagne bowl',(.53,.39,.19),.4,.58,(1.,.56,.22),True);top=mat('textured gold circular upper disk',(.6,.45,.25),.54,.35,(1.,.66,.34),True);rim=mat('polished warm metal rim',(.84,.65,.31),.29,.72,(1.,.68,.28));white=mat('off-white sculptural sweep',(.68,.70,.67),.46);glass=mat('gray-green translucent-looking cladding',(.19,.34,.35),.31,.23);dark=mat('joint metal and support trim',(.06,.085,.09),.55,.2);light=mat('inner luminous cool panel',(.56,.76,.78),.34,.05,(.28,.78,1.));warm=mat('warm accent ribbon',(.82,.60,.38),.43,.20,(1.,.40,.07));stone=mat('light stone circular base',(.53,.52,.49),.77)
materials=[gold,top,rim,white,glass,dark,light,warm,stone]
objects=[]
def mesh(name,V,F,mis=None,mats=materials,smooth=False):
 me=bpy.data.meshes.new('859 '+name);me.from_pydata([B(*k) for k in V],[],F);me.update();o=bpy.data.objects.new('859 '+name,me);bpy.context.collection.objects.link(o)
 for m in mats:me.materials.append(m)
 for i,poly in enumerate(me.polygons):poly.material_index=(mis[i] if mis else 0);poly.use_smooth=smooth
 objects.append(o.name);return o
def donut(name,rlo,rhi,zlo,zhi,mat0,mat1=None,slo=(0.,0.),shi=(0.,0.)):
 # Solid annular band with tilted rim on each ring.
 V=[];F=[];mi=[]
 for rr,z,sl in [(rlo,zlo,slo),(rhi,zlo,slo),(rhi,zhi,shi),(rlo,zhi,shi)]:
  for a in theta:
   dx=rr*np.cos(a);dz=rr*np.sin(a);V.append((cx+dx,z+sl[0]*dx+sl[1]*dz,cz+dz))
 for k in range(4):
  for i in range(N):
   j=(i+1)%N;F.append((k*N+i,k*N+j,((k+1)%4)*N+j,((k+1)%4)*N+i));mi.append(mat1 if mat1 is not None and k==2 else mat0)
 return mesh(name,V,F,mi,smooth=True)
# Solid near cylindrical bowl surface with exact fitted top/bottom rim
# radii and tilted heights. Minimum ring separation guarded above.
V=[];F=[];mi=[]
for rr,y,sl in [(rb,yb,sb),(rt,yt,st)]:
 for a in theta:
  dx=rr*np.cos(a);dz=rr*np.sin(a);V.append((cx+dx,y+sl[0]*dx+sl[1]*dz,cz+dz))
for i in range(N):
 j=(i+1)%N;F.append((i,j,N+j,N+i));mi.append(0)
V.extend([(cx,yt,cz),(cx,yb,cz)])
for i in range(N):
 j=(i+1)%N;F.append((2*N,N+i,N+j));mi.append(1);F.append((2*N+1,j,i));mi.append(0)
mesh('measured tilted gold central bowl',V,F,mi,smooth=True)
donut('thin top polished rim',rt-.055,rt+.055,yt-.025,yt+.045,2,2,st,st)
donut('thin bottom warm border',rb-.04,rb+.045,yb-.035,yb+.035,0,2,sb,sb)
# Supporting stepped plinth and narrow luminous band beneath bowl.
for j in range(4):
 rr=5.0-.31*j;yy=base+.12+.18*j
 donut(f'circular approach step {j}',.06,rr,base,yy,8,8)
donut('cool luminous cylindrical pedestal',.3,rb*.86,base+.65,yb-.10,6,6,(0.,0.),sb)
# A smooth physical polar sculptural spiral-like white ribbon. Use periodic
# interpolation of observed/estimated radii and heights. Inner edge is lower
# and shifted outward near the open low east-facing arc, consistent with
# actual sculptural profile; no copy of exact copyrighted installation art.
from mathutils import Vector
def smooth_periodic(v,a):
 # linear sample then periodic neighbor averaging
 y=np.interp(a,angles,v);return .54*y+.23*np.roll(y,1)+.23*np.roll(y,-1)
outer=smooth_periodic(ro,theta);high=smooth_periodic(yo,theta);inner=np.maximum(rt+.70,outer-1.15-.6*np.maximum(0.,np.cos(theta)));inner=np.minimum(inner,outer-.35)
V=[];F=[];mi=[]
for k in range(4):
 for i,a in enumerate(theta):
  R=outer[i] if k in (0,1) else inner[i];y=base+.10 if k in (0,3) else (high[i] if k==1 else high[i]-.07)
  V.append((cx+R*np.cos(a),y,cz+R*np.sin(a)))
for k in range(4):
 for i,a in enumerate(theta):
  j=(i+1)%N;F.append((k*N+i,k*N+j,((k+1)%4)*N+j,((k+1)%4)*N+i))
  mi.append((4 if np.cos(a)>.42 else 3) if k==0 else (3 if k==1 else (6 if k==2 else 8)))
mesh('inferred continuous sculptural white surround',V,F,mi,smooth=True)
# Thin raised edge strips follow the actual outer shell not separate flat billboard.
for side,rr,dy,material in [('outer',outer,.025,3),('inner',inner,-.035,6)]:
 V=[];F=[];mi=[]
 for offset,zz in [(-.025,-.08),(.025,.02)]:
  for i,a in enumerate(theta):V.append((cx+(rr[i]+offset)*np.cos(a),high[i]+dy+zz,cz+(rr[i]+offset)*np.sin(a)))
 for i in range(N):
  j=(i+1)%N;F.append((i,j,N+j,N+i));mi.append(material)
 mesh(f'{side} continuous rim lip',V,F,mi,smooth=True)
# Regular dark mullions only on the low translucent-look outer front band.
for i in range(0,N,4):
 a=theta[i]
 if np.cos(a)<.42:continue
 R=outer[i]+.013;dy=max(.10,high[i]-base-.12);xx=cx+R*np.cos(a);zz=cz+R*np.sin(a)
 bpy.ops.mesh.primitive_cube_add(size=1,location=B(xx,base+.10+dy*.5,zz));o=bpy.context.object;o.name=f'859 front cladding joint {i}';o.dimensions=(.045,.045,dy);o.data.materials.append(dark);objects.append(o.name)
# Broad local area light contributes physical bounce at night, not an image.
for k,a in enumerate([0,2*np.pi/3,4*np.pi/3]):
 lightdata=bpy.data.lights.new(f'859 inner indirect light {k}','AREA');lightdata.color=(.24,.72,1.) if k!=1 else (1.,.55,.2);lightdata.energy=0;lightdata.shape='DISK';lightdata.size=2.5
 ob=bpy.data.objects.new(f'859 inner indirect light {k}',lightdata);ob.location=B(cx+3.8*np.cos(a),base+1.1,cz+3.8*np.sin(a));bpy.context.collection.objects.link(ob);ob.rotation_euler=Vector((cx-ob.location.x,-cz-ob.location.y,yt-ob.location.z)).to_track_quat('-Z','Y').to_euler();objects.append(ob.name)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);zmin=cz-float(outer.max());zmax=cz+float(outer.max());xmax=cx+float(outer.max());margin=float(np.min(np.interp(np.linspace(zmin,zmax,200),E[:,0],E[:,1])+np.interp(np.linspace(zmin,zmax,200),E[:,0],E[:,2])))-xmax
assert margin>8.,margin
report={'centerWorldM':C.tolist(),'goldBowlTopRadiusM':rt,'goldBowlLowerRadiusM':rb,'minimumRimSeparationM':r['minimumRimSeparationM'],'surroundRadiusRangeM':[float(outer.min()),float(outer.max())],'surroundTopRangeM':[float(high.min()),float(high.max())],'corroboratedDepthCenters':s['corroboratedVoxelCenters'],'physicalObjectCount':len(objects),'minimumWestOfWalkEnvelopeM':margin,'limits':'Capture-era temporary installation, actual tilted bowl measured from source rim observations, source depth only sparse around outer surround. Inferred sculptural topology/material illumination. No exact design, current presence, original art detail or new walkable surface claim.'}
(d/'scene-859-public.json').write_text(json.dumps(report,indent=2));print('859',report,flush=True)
