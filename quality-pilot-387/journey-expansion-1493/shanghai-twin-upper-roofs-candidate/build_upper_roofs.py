#!/usr/bin/env python3
"""Separate structural visual candidates for 118F elevated-only comparison.
No building is navigable; no source texture pixels; old scene unchanged.
Inputs old exported world meshes, Overture/OSM anchors as documented below.
Coordinates [east,up,south]. Nominal AGL converted using local -3.43m datum.
"""
import numpy as np, math, json, re
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent/'shanghai-118f-single-skin-candidate'/'host-context-1612'
G=-3.43
JOLD=np.array([1520.48675,269.69257]);SOLD=np.array([1647.06335,341.48486])
JMAP=np.array([1452.67348836,272.56531088]);SMAP=np.array([1609.15476,347.67330])
# Map SWFC lower square axes ESE/NNW (~-5.06deg/84.94deg in x,z).
# 2009 photo from Jin Mao has broad aperture facing the viewer, while 118F SW view
# is markedly foreshortened; this disambiguates the diagonal to NE-SW (-50.06deg).
# Old lower square -32.39deg; old upper long axis -59.2deg (old photo-fit).
THETA_OLD_LO=-32.4;THETA_MAP_LO=-5.06;THETA_OLD_SW=-59.2;THETA_MAP_SW=-50.06
JSEAM=296.;SSEAM=260.;JTOP_OLD=428.97165;STOP_OLD=498.8414
JTOP_NOM=420.5;STOP_NOM=492.
MATERIALS={'0':'blue-grey dark curtainwall physically reflective but not alpha-hole',
'1':'silver satin aluminum horizontal floor and vertical mullion bands',
'2':'dark roof service channels and recesses',
'3':'light beige-grey roof terrace/eave cladding',
'4':'dark blue-green bridge glazing sealed appearance; physically clear with neutral absorption if desired',
'5':'light metallic structural frame and parapets',
'6':'grey rooftop machinery, non-surveyed bounded fixtures',
'7':'pale cream/silver Jin Mao crown fin cladding',
'8':'dark bronze-grey Jin Mao glass between pale ribs'}
# A large portion of the mixed old upper object is unrelated Shanghai Tower. Scope
# by every vertex inside disjoint radii; ensure no triangle straddles identities.
O=np.load(H/'measured-upperLandmarks.npz');OV=O['V'];OF=O['F'];OM=O['M']
Jmask=(np.linalg.norm(OV[OF][:,:,[0,2]]-JOLD[None,None,:],axis=2).max(1)<60)&(OV[OF][:,:,1].min(1)>=JSEAM-1e-3)
Smask=(np.linalg.norm(OV[OF][:,:,[0,2]]-SOLD[None,None,:],axis=2).max(1)<65)&(OV[OF][:,:,1].min(1)>=SSEAM-1e-3)
assert not np.any(Jmask&Smask)
np.savez_compressed(D/'old-upper-scoped-face-selection.npz',jin_face_indices=np.flatnonzero(Jmask),swfc_face_indices=np.flatnonzero(Smask),keep_face_indices=np.flatnonzero(~(Jmask|Smask)))
def rot(a):
 t=math.radians(a);return np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])
def unit(v):return v/np.linalg.norm(v)
def polygon_ccw(p):
 if np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))<0:return p[::-1]
 return p
def radial(poly,center,N=64,angles=None):
 # polygons may be concave but star-shaped around center. Ray hit nearest boundary.
 a=np.asarray(poly)-center;b=np.roll(a,-1,axis=0);w=b-a;out=[]
 for th in (np.arange(N)*2*np.pi/N if angles is None else angles):
  r=np.array([np.cos(th),np.sin(th)]);A=np.column_stack([np.full(len(a),r[0]),-w[:,0]]);B=np.column_stack([np.full(len(a),r[1]),-w[:,1]])
  det=A[:,0]*B[:,1]-A[:,1]*B[:,0]
  with np.errstate(divide='ignore',invalid='ignore'):
   t=(a[:,0]*B[:,1]-a[:,1]*A[:,1])/det;u=(A[:,0]*a[:,1]-B[:,0]*a[:,0])/det
  ok=(t>0)&(u>=-1e-7)&(u<=1+1e-7)&np.isfinite(t)
  assert ok.any(),(th,poly)
  out.append(center+r*np.min(t[ok]))
 return np.asarray(out)
def seam_angles(poly,center,N=64):
 angles=np.arange(N)*2*np.pi/N
 for p in np.asarray(poly)-center:
  th=np.arctan2(p[1],p[0])%(2*np.pi);i=np.argmin(abs(np.angle(np.exp(1j*(angles-th)))));angles[i]=th
 return np.sort(angles)
def clip_x(poly,x,keep_positive):
 out=[];a=poly[-1]
 for b in poly:
  i=(a[0]>=x) if keep_positive else (a[0]<=x);j=(b[0]>=x) if keep_positive else (b[0]<=x)
  if i!=j:out.append(a+(b-a)*(x-a[0])/(b[0]-a[0]))
  if j:out.append(b)
  a=b
 return np.array(out)
def prism_hex(r,d):
 # two arcs cut square-prism diamond into six-sided plan; near apex long ridge.
 return np.array([[-r,0],[-r+d,-d],[r-d,-d],[r,0],[r-d,d],[-r+d,d]],float)
CROSS=np.array([[-.48,-1],[.48,-1],[.48,-.72],[.72,-.72],[.72,-.48],[1,-.48],[1,.48],[.72,.48],[.72,.72],[.48,.72],[.48,1],[-.48,1],[-.48,.72],[-.72,.72],[-.72,.48],[-1,.48],[-1,-.48],[-.72,-.48],[-.72,-.72],[-.48,-.72]],float)
# Include old physical data exactly as exported for geographic retrofit, except
# rigid transform. Original lower materials remain in scene; only replacement comparison uses new material.
old_j=[]
for p in sorted(H.glob('Jin-Mao-physical-stepped-lower-tier*.npz')):
 d=np.load(p);old_j.append((p.name,d['V'],d['F'],d['M']))
s=np.load(H/'SWFC-physical-lower-shell.npz');old_s=(s['V'],s['F'],s['M'])
def sorted_ring(v,y):
 a=np.unique(v[np.isclose(v[:,1],y)][:,[0,2]],axis=0);c=a.mean(0);return a[np.argsort(np.arctan2(a[:,1]-c[1],a[:,0]-c[0]))]
Jring=sorted_ring(old_j[-1][1] if np.max(old_j[-1][1][:,1])==JSEAM else [x[1] for x in old_j if np.max(x[1][:,1])==JSEAM][0],JSEAM)
Sring=sorted_ring(old_s[0],SSEAM)
def geo_transform(v,c0,c1,a=0):
 v=np.array(v,dtype=float);v[:,[0,2]]=(v[:,[0,2]]-c0)@rot(a).T+c1;return v
class Model:
 def __init__(self):self.v=[];self.f=[];self.m=[];self.group=[];self.tower=[];self.group_names={}
 def add(self,v,f,m,g,t):
  v=np.asarray(v,float);f=np.asarray(f,np.int32);off=len(self.v)
  ar=v[f]-v.mean(0);vol=np.einsum('ij,ij->i',ar[:,0],np.cross(ar[:,1],ar[:,2])).sum()/6
  if vol<0:f=f[:,::-1]
  self.v.extend(v);self.f.extend(f+off);self.m.extend([m]*len(f) if np.isscalar(m) else m);self.group.extend([g]*len(f));self.tower.extend([t]*len(f))
 def pos(self,xz,y):return np.column_stack([xz[:,0],np.full(len(xz),y),xz[:,1]])
 def shell(self,rings,Y,sideM,capM,g,t):
  n=len(rings[0]); assert all(len(r)==n for r in rings)
  v=np.vstack([self.pos(r,y) for r,y in zip(rings,Y)])
  f=[];m=[]
  for k in range(len(Y)-1):
   for i in range(n):
    j=(i+1)%n;a=k*n+i;b=k*n+j;c=(k+1)*n+j;d=(k+1)*n+i
    f.extend([(a,b,c),(a,c,d)]);m.extend([sideM[k]]*2)
  # Star-shaped perimeter centers. Each cap fan remains inside the polygon.
  c0=v[:n].mean(0);c1=v[-n:].mean(0);v=np.vstack([v,c0,c1]);K=(len(Y)-1)*n
  for i in range(n):
   j=(i+1)%n;f.extend([(len(v)-2,j,i),(len(v)-1,K+i,K+j)]);m.extend([capM,capM])
  self.add(v,f,m,g,t)
 def box(self,center,ea,eb,ec,m,g,t):
  p=np.asarray(center)-.5*(ea+eb+ec);q=np.array([p,p+ea,p+ea+eb,p+eb,p+ec,p+ea+ec,p+ea+eb+ec,p+eb+ec]);faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
  self.add(q,[(a,b,c)for a,b,c,d in faces]+[(a,c,d)for a,b,c,d in faces],m,g,t)
 def pole(self,a,b,r0,r1,m,g,t,n=12):
  a=np.asarray(a);b=np.asarray(b);axis=unit(b-a);u=unit(np.cross(axis,[1,0,0] if abs(axis[0])<.9 else [0,1,0]));v=np.cross(axis,u)
  w=np.array([math.cos(x)*u+math.sin(x)*v for x in np.arange(n)*2*np.pi/n]);p=np.vstack([a+r0*w,b+r1*w,a,b]);f=[]
  for i in range(n):
   j=(i+1)%n;f.extend([(i,j,n+j),(i,n+j,n+i),(2*n,j,i),(2*n+1,n+i,n+j)])
  self.add(p,f,m,g,t)
 def arrays(self):
  return {'vertices':np.asarray(self.v,np.float32),'triangles':np.asarray(self.f,np.int32),'material_ids':np.asarray(self.m,np.int16),'group_ids':np.asarray(self.group,np.int16),'tower_ids':np.asarray(self.tower,np.int16)}
def facade_rings(model,polyfn,heights,yfn,t,group,glass,cap,spacing=3.75):
 # Split every estimated floor with shallow metallic band; upright details as
 # narrow dark/pale ribs on star-shaped boundary. Continuous closed body.
 h0,h1=heights;levels=np.r_[h0,np.arange(h0+spacing,h1-.15,spacing),h1]
 Y=[h0];mat=[]
 for j,end in enumerate(levels[1:]):
  if end-Y[-1]>.17:Y.append(end-.12);mat.append(glass)
  Y.append(end);mat.append(1)
 rings=[polyfn(h) for h in Y]
 model.shell(rings,[yfn(h) for h in Y],mat,cap,group,t)
 # Source facade has horizontal bands and fine continuous vertical mullions.
 # For each sampled perimeter position (every second), small outward ribs.
 level_rings=[polyfn(h) for h in levels]
 for i in range(0,len(rings[0]),2):
  for k,(h0_,h1_) in enumerate(zip(levels[:-1],levels[1:])):
   p=level_rings[k];q=level_rings[k+1];c=p.mean(0);e=unit(p[i]-c);d=q[i]-q.mean(0);d=unit(d)
   a=np.array([p[i,0]+e[0]*.04,yfn(h0_)+.025,p[i,1]+e[1]*.04]);b=np.array([q[i,0]+d[0]*.04,yfn(h1_)-.025,q[i,1]+d[1]*.04])
   model.pole(a,b,.045,.045,1,group+1,t,n=4)
 return levels
def build(geo):
 model=Model()
 jc=JMAP if geo else JOLD; sc=SMAP if geo else SOLD
 jy=lambda h:(G+h if geo else JSEAM+(h-(JSEAM-G))*(JTOP_OLD-JSEAM)/(JTOP_NOM-(JSEAM-G)))
 sy=lambda h:(G+h if geo else SSEAM+(h-(SSEAM-G))*(STOP_OLD-SSEAM)/(STOP_NOM-(SSEAM-G)))
 jr=Jring-JOLD+jc
 sr=(Sring-SOLD)@rot(THETA_MAP_LO-THETA_OLD_LO).T+SMAP if geo else Sring
 jh=JSEAM-G;sh=SSEAM-G
 # JIN MAO: exact retained seam at world Y296, cross-like facade above 300 AGL.
 def jp(R):return jc+radial(CROSS,np.zeros(2),N=64,angles=ja)*R
 ja=seam_angles(jr,jc);jstart=radial(jr,jc,64,ja)
 # stage list (nominal base, top, overall cardinal radius at bottom, top).
 stages=[(jh,313.0,20.28,18.75),(313.,326.,17.95,17.5),(326.,338.,16.9,16.45),(338.,348.4,15.85,15.15),
         (348.4,356.0,14.15,13.55),(356.,362.8,11.95,11.4),(362.8,369.6,9.5,9.0)]
 for i,(a,b,r0,r1) in enumerate(stages):
  def fn(h,a=a,b=b,r0=r0,r1=r1,i=i):
   r=r0+(r1-r0)*(h-a)/(b-a);q=jp(r)
   if i==0:
    k=np.clip((h-a)/3.,0,1);q=jstart*(1-k)+q*k
   return q
  facade_rings(model,fn,(a,b),jy,0,10+i*3,8,3,spacing=3.1 if i<4 else 2.0)
  # low perimeter parapet rails at each plateau, including ledge itself.
  q=fn(b);q0=jc+(q-jc)*.992
  model.shell([q0,q0], [jy(b)-.06,jy(b)+.42], [5],3,12+i*3,0)
  # That shell is a full cap only .48m thick at top; it should expose terrace
  # around next smaller body. It creates a distinct pale eave, not hollow room.
  if i>=3:
   # discreet rooftop boxes away from visible perimeter; not exact fixtures.
   for th in [0,math.pi/2,math.pi,3*math.pi/2]:
    cc=jc+np.array([math.cos(th),math.sin(th)])*r1*.84
    model.box(np.array([cc[0],jy(b)+.38,cc[1]]),np.array([.65,0,0]),np.array([0,.60,0]),np.array([0,0,.85]),6,60+i,0)
 # Lower flared crown cone and 2 upper flared fin levels visible in photos.
 def octring(r):return jc+r*np.stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)],1)
 model.shell([octring(6.6),octring(5.8),octring(4.3),octring(3.5)],[jy(369.6),jy(372.),jy(378.),jy(382.0)],[7,7,7],5,80,0)
 # stepped front fin ribs on narrowed crown; 4 radial petal-like flare fins.
 model.shell([octring(3.5),octring(2.5),octring(2.05),octring(1.45)],[jy(382),jy(388),jy(395.8),jy(397.5)],[8,7,8],5,81,0)
 for tier,(a,b,r0,r1) in enumerate([(381.8,389.6,2.7,4.5),(389.1,396.2,1.9,3.65)]):
  for th in np.arange(4)*np.pi/2:
   U=np.array([np.cos(th),np.sin(th)]);V=np.array([-U[1],U[0]])
   def fin(r,w):return jc+np.array([U*(r-.3)+V*w,U*r+V*w,U*r-V*w,U*(r-.3)-V*w])
   model.shell([fin(r0,.7),fin(r1,1.12)],[jy(a),jy(b)],[7],5,82+tier,0)
   # supporting dark diagonal brace under each thin fin
   p=jc+U*(r0-.2);q=jc+U*(r1-.16)
   model.pole([p[0],jy(a),p[1]],[q[0],jy(b),q[1]],.16,.10,5,84+tier,0,n=6)
 # Slender taper and repeated collars as observed, ending exactly architectural tip.
 model.pole([jc[0],jy(394.0),jc[1]],[jc[0],jy(JTOP_NOM),jc[1]],.56,.055,5,90,0,n=16)
 for i,h in enumerate(np.arange(397,420,1.35)):
  r=.56*(JTOP_NOM-h)/(JTOP_NOM-394)+.08
  model.pole([jc[0],jy(h),jc[1]],[jc[0],jy(h+.10),jc[1]],r,r,1,91,0,n=16)
 # SWFC: prior lower square seam, gradual cross-section changes into clipped six-sided form.
 theta=THETA_MAP_SW if geo else THETA_OLD_SW;R=rot(theta)
 local=lambda p:p@R.T+sc
 sa=seam_angles(sr,sc);sstart=radial(sr,sc,64,sa)
 def sw_outline(h):
  # explicit approximate arc cut: span and transverse thickness vary with elevation.
  q=(h-sh)/(436.-sh);rr=36.8-4.3*np.clip(q,0,1)**.72;d=19.1-8.6*np.clip(q,0,1)**.78
  p=radial(local(prism_hex(rr,d)),sc,64,sa)
  mix=np.clip((h-sh)/28.,0,1)
  return sstart*(1-mix)+p*mix
 facade_rings(model,sw_outline,(sh,436.),sy,1,100,0,3,spacing=4.1)
 # Aperture side pillars. Aperture widens upward (40m base -> 50m top).
 h0=436.;h1=472.
 def pylon(sign,h):
  q=np.clip((h-h0)/(h1-h0),0,1);rr=32.5-1.15*q;d=10.5-3.75*q;inside=20.+5.*q
  p=clip_x(prism_hex(rr,d),sign*inside,sign>0);p=local(p);return radial(p,p.mean(0),40)
 for sign in [-1,1]:
  facade_rings(model,lambda h,sign=sign:pylon(sign,h),(h0,h1),sy,1,110+(sign+1)*2,0,3,spacing=3.6)
 # Upper crossbar below roof service trough. This encloses nominal 474m public skywalk.
 def crossbar(h):
  q=np.clip((h-h1)/(488.8-h1),0,1)
  return radial(local(prism_hex(31.35-.8*q,6.75-2.25*q)),sc,64)
 facade_rings(model,crossbar,(h1,488.8),sy,1,120,0,2,spacing=3.2)
 # 97F bridge central floor at 439m, raised glazed segmented roof, terrace below.
 def P(u,v,h):
  zz=local(np.array([u,v]));return np.array([zz[0],sy(h),zz[1]])
 U=R[:,0];T=R[:,1]
 def Sbox(u,v,h,du,dv,dh,mat,group):
  model.box(P(u,v,h),np.array([U[0]*du,0,U[1]*du]),np.array([T[0]*dv,0,T[1]*dv]),np.array([0,sy(h+dh/2)-sy(h-dh/2),0]),mat,group,1)
 Sbox(0,0,438.72,42,8.9,.56,2,130)
 # bridge side glazing, oriented along aperture. Closed roof cross section with arched profile.
 for sign in [-1,1]:
   Sbox(0,sign*4.25,441.1,41.9,.18,4.2,4,131)
 for ss in np.linspace(-20.5,20.5,24):
  for sign in [-1,1]:Sbox(ss,sign*4.38,441.1,.11,.14,4.36,5,132)
 # Segmented arch top extends into real void; 97F openable roof shown as closed.
 for k in range(8):
  a=-4.35+k*(8.7/8);b=a+8.7/8
  zfn=lambda v:443.4+1.05*np.sqrt(max(0,1-(v/4.35)**2))
  # one sealed thin rectangular facet along u; exterior shape slightly curved
  pa=P(-20.9,a,zfn(a));pb=P(20.9,a,zfn(a));pc=P(-20.9,b,zfn(b)); 
  dh=np.array([0,.08,0]);v=np.array([pa-dh,pb-dh,pb+pc-pa-dh,pc-dh,pa,pb,pb+pc-pa,pc]);f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];model.add(v,[(a,b,c)for a,b,c,d in f]+[(a,c,d)for a,b,c,d in f],4,133,1)
 for u in np.linspace(-20.6,20.6,26):
  for v in np.linspace(-4.35,4.35,9)[:-1]:
   zfn=lambda v:443.4+1.05*np.sqrt(max(0,1-(v/4.35)**2))
   model.pole(P(u,v,zfn(v)),P(u,v+8.7/8,zfn(v+8.7/8)),.055,.055,5,134,1,n=6)
 # Real terraces flanking lower 97F roof and low roof barriers shown in elevated photos.
 for sign in [-1,1]:
  Sbox(0,sign*7.5,436.34,41.0,.20,.68,5,135)
  for u in [-16.4,-9.4,13.3]:Sbox(u,sign*6.2,436.55,1.15,1.10,1.1,6,136)
 # Roof maintenance channel viewed from 118F: long dark low sidewalls + service gear.
 for sign in [-1,1]:
  Sbox(0,sign*2.9,490.4,59.8,.36,3.2,0,140)
  Sbox(0,sign*2.9,491.92,59.8,.46,.16,1,141)
 for sign in [-1,1]:Sbox(sign*29.75,0,490.4,.36,5.8,3.2,0,142)
 for u in [-23,-17,-9,0,9,18,24]:
  Sbox(u,0,489.4,2.3,1.35,1.2,6,143)
 for u in [-20,-3,20]:
  # bounded maintenance equipment, crane-like rails within nominal crest
  Sbox(u,0.85,490.75,.28,1.9,.22,5,144)
  Sbox(u,-.15,490.0,.32,.32,1.75,6,144)
 return model.arrays(),{'jin':{'centerXZ':jc.tolist(),'seamWorldY':JSEAM,'topWorldY':jy(JTOP_NOM),'seamRing':jr.tolist(),'occupied348_4WorldY':jy(348.4),'crown369_6WorldY':jy(369.6),'needleBase394WorldY':jy(394),'tierNominalAGL':stages},'swfc':{'centerXZ':sc.tolist(),'seamWorldY':SSEAM,'topWorldY':sy(STOP_NOM),'seamRing':sr.tolist(),'axisAngleXZDeg':theta,'apertureBaseAGL':436,'apertureTopAGL':472,'apertureBaseWidthM':40.,'apertureTopWidthM':50.,'apertureBaseWorldY':sy(436.),'apertureTopWorldY':sy(472.),'lowerBridgeFloorWorldY':sy(439.),'lowerBridgeRoofMaxWorldY':sy(444.45),'upperWalk100WorldY':sy(474.)}}
# Build complete candidate meshes.
from numpy import unique
out={}
for geo,name in [(False,'old-aligned'),(True,'geographic')]:
 ar,report=build(geo);np.savez_compressed(D/('upper-roofs-'+name+'.npz'),**ar)
 v=ar['vertices'];f=ar['triangles'];tri=v[f];a=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
 ed=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);_,ec=unique(np.sort(ed,axis=1),axis=0,return_counts=True)
 assert np.all(a>1e-8),(name,int(np.sum(a<1e-8)),a.min());assert np.all(ec==2)
 report['counts']={'vertices':len(v),'triangles':len(f),'nondegenerate':int((a>1e-8).sum()),'edgeCount':len(ec),'indexedEdgeIncidenceTwo':bool((ec==2).all()),'byTower':{str(k):int((ar['tower_ids']==k).sum())for k in [0,1]}}
 for k,t in [(0,'jin'),(1,'swfc')]:
  vv=v[np.unique(f[ar['tower_ids']==k])];report[t]['actualMinMaxWorldXYZ']=[vv.min(0).tolist(),vv.max(0).tolist()]
 out[name]=report
# Rigid transform old lower meshes; original objects not touched. Old upper proxies removed by exact scoped face index.
lv=[];lf=[];lm=[];li=[]
for name,v,f,mat in old_j:
 off=sum(len(a)for a in lv);lv.append(geo_transform(v,JOLD,JMAP));lf.append(f+off);lm.extend([8]*len(f));li.extend([0]*len(f))
off=sum(len(a)for a in lv);lv.append(geo_transform(old_s[0],SOLD,SMAP,THETA_MAP_LO-THETA_OLD_LO));lf.append(old_s[1]+off);lm.extend([0]*len(old_s[1]));li.extend([1]*len(old_s[1]))
np.savez_compressed(D/'lower-geographic-comparison.npz',vertices=np.concatenate(lv).astype(np.float32),triangles=np.concatenate(lf).astype(np.int32),material_ids=np.asarray(lm,np.int16),tower_ids=np.asarray(li,np.int16))
report={'variants':out,'materialSlots':MATERIALS,'existingUpperSelection':{'totalFaces':len(OF),'jinFaces':int(Jmask.sum()),'swfcFaces':int(Smask.sum()),'unrelatedKeep':int((~(Jmask|Smask)).sum()),'exactInputMesh':'host-context-1612/measured-upperLandmarks.npz','indexWarning':'Face order tied to exported triangulation. If Blender polygon order differs, use world-coordinate scope instead of raw indices; see integration.'},'oldGeographicDiscrepancy':{'jinXZDeltaM':float(np.linalg.norm(JMAP-JOLD)),'swfcXZDeltaM':float(np.linalg.norm(SMAP-SOLD)),'jinOldTipMinusPublishedWorldM':JTOP_OLD-(JTOP_NOM+G),'swfcOldTipMinusPublishedWorldM':STOP_OLD-(STOP_NOM+G),'swfcLowerRigidRotationDeg':THETA_MAP_LO-THETA_OLD_LO,'oldAndNewSeamHeightsPreserved':True},'nominalGroundWorldY':G,'geometrySources':{'Jin Mao SOM':'https://www.som.com/projects/jin-mao-tower/','Jin Mao CTBUH':'https://www.skyscrapercenter.com/building/id/189','Jin Mao engineering paper':'https://www.sciencedirect.com/science/article/abs/pii/S0141029606001143','SWFC KPF':'https://www.kpf.com/project/shanghai-world-financial-center','SWFC operator post-completion':'https://www.swfc-shanghai.com/pdf/swfc_project_brochure_ja.pdf','SWFC completion press release':'https://swfc-shanghai.com/up_pdf/1321340644_23490.pdf','SWFC earlier preconstruction 472m superseded':'https://swfc-shanghai.com/up_pdf/1318565420_99363.pdf','SWFC conceptual six-sided taper':'https://old.skyscraper.org/EXHIBITIONS/TEN_TOPS/swfc.php','mapSources':'OSM Jin Mao way 376016312 spire part axis, Overture 2026-12-16.0 named SWFC footprint record 119c8e0e-bd88-4f46-bf99-8559cc7b23ac; map axis estimated, not survey. ODbL attribution required.'},'limits':'Both variants are independent geometry candidates. Published nominal heights and observation floors; estimated all local cross-sections, aperture widths/depth, roof parapets, maintenance fixtures, ledges, fin shapes, rhythms and façade colors. No source pixels, not certified dimensions. Old-aligned variant explicitly retains incorrect historical old fit dimensions; geographic variant compares rigidly moved lower old meshes and nominal top heights only in elevated scene. Not ground-view replacement. No full-scene render.'}
(D/'twin-upper-roofs-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({'variants':{n:q['counts']for n,q in out.items()},'selection':report['existingUpperSelection'],'discrepancy':report['oldGeographicDiscrepancy']},indent=2))
