"""Detailed procedural grass and evergreen foliage in previously qualified envelopes.
Training image colors are appearance-derived; no texture pixels embedded. No heldout use.
"""
from pathlib import Path
import json, numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;J=D.parent
rep=json.load(open(D/'north-planting-border-public.json'));O=np.array(rep['originXZ']);d=np.array(rep['directionXZ']);n=np.array(rep['normalXZ']);s0,s1=rep['stationRangeM'];ol=rep['promenadeGrassEdgeOffset'];oh=rep['hedgeGrassEdgeOffset'];Y=rep['grassY'];center=rep['crownCenterOffset'];height=rep['crownHeightM'];rad=center-oh
Ca=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def xyz(s,o,y):
 X=O+np.asarray(s)[...,None]*d+np.asarray(o)[...,None]*n
 return np.stack([X[...,0],np.broadcast_to(y,X.shape[:-1]),X[...,1]],-1)
def project(c,p):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);q=np.asarray(p)-c
 return np.stack([374.5+430*q@r/(q@f),274.5-430*q@u/(q@f)],-1)
def srgb_to_linear(x):
 x=np.array(x)/255
 return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
sites=np.array(rep['approximateHedgeSitesXYZ']);stations=(sites[:,[0,2]]-O)@d
S,Q=np.meshgrid(np.linspace(s0+.15,s1-.15,180),np.linspace(ol+.35,oh-.35,28))
gr=xyz(S.ravel(),Q.ravel(),Y+.015)
# only visible facing hemisphere around crown, many independent world points. Use green condition and projected margin.
theta=np.linspace(-1.05,1.05,30);ph=np.linspace(.22,1.27,15);a,b=np.meshgrid(theta,ph)
hg=np.concatenate([xyz(s+1.23*np.sin(a.ravel())*np.cos(b.ravel()),center-rad*np.cos(a.ravel())*np.cos(b.ravel()),Y+height*(.5+.5*np.sin(b.ravel())))for s in stations])
def sample_candidates(P,kind):
 allrgb=[];counts={};by=[];leg=[]
 for i in rep['training']:
  im=np.asarray(Image.open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private'/f'capture-{i}-private.jpg').convert('RGB'))
  uv=project(Ca[i],P);px=np.rint(uv).astype(int);x,y=px.T;valid=(x>=2)&(x<748)&(y>=2)&(y<548)
  # grid lines present in crops: avoid +/- 2 pixels from known green annotation grid.
  valid&=(np.minimum(x%50,50-x%50)>2)&(np.minimum(y%50,50-y%50)>2)
  idx=np.flatnonzero(valid);c=im[y[idx],x[idx]].astype(float);R,G,B=c.T
  # strong foliage green, reject warm pavement/people and overly saturated annotation lines.
  if kind=='grass':accept=(G>R*1.27+3)&(G>B*1.42+4)&(G>=45)&(G<=165)&(R>=12)&(B>=4)
  else:accept=(G>R*1.12+1)&(G>B*1.20+1)&(G>=15)&(G<=85)&(R>=3)&(B>=3)
  out=np.full((len(P),3),np.nan);out[idx[accept]]=c[accept];by.append(out);co=c[accept]
  counts[str(i)]={'accepted':int(len(co)),'medianRGB':np.median(co,axis=0).tolist() if len(co) else None}
  if len(co):allrgb.extend(co)
 A=np.array(by);support=np.sum(np.isfinite(A[:,:,0]),axis=0);keep=support>=2
 # cross-view maximum channel variation bounded from robust median; not a reflectance estimate.
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);dev=np.nanmedian(np.linalg.norm(A-med[None],axis=2),axis=0)
 keep&=dev<24;C=med[keep]
 return {'perCamera':counts,'twoCameraConsistentWorldSamples':int(len(C)),'threeCameraConsistentWorldSamples':int(np.sum(keep&(support>=3))),'medianRGB':np.median(C,axis=0).tolist(),'p15RGB':np.percentile(C,15,axis=0).tolist(),'p85RGB':np.percentile(C,85,axis=0).tolist(),'limits':'Projected training-only green samples gated by hue, brightness, grid lines and two-view agreement; vegetation shape and light are approximate, person/clothing contamination reduced not ruled out. Colors are dusk exposure-derived not diffuse reflectance.'}
grass=sample_candidates(gr,'grass');hedge=sample_candidates(hg,'hedge')
print('color',grass,hedge)
rng=np.random.default_rng(1711)
V=[];F=[];M=[];UV=[]
# material swatches linear base color estimated from dusk appearance and moderate exposure adjustment,
# not calibrated reflectance. Separate median observed sRGB in report. Grass variations + green shrub.
def palette(e,scale,minimum,base,name):
 obs=np.array(e['medianRGB'])
 v=np.maximum(srgb_to_linear(obs)*scale,minimum)
 return [dict(name=name+' '+str(k),rgb=np.clip(v*m,0,1).tolist(),roughness=.86 if base==0 else .78,metallic=0)for k,m in enumerate([.66,.83,1,1.16,1.38])]
materials=palette(grass,1.18,[.02,.06,.008],0,'grass')+palette(hedge,2.65,[.009,.018,.004],5,'evergreen foliage')+[dict(name='twig and bark',rgb=[.040,.026,.012],roughness=.90,metallic=0)]
def add(v,f,m):
 start=len(V);V.extend(np.asarray(v));F.extend(np.array(f)+start);M.extend([m]*len(f))
def save(name):
 v=np.array(V,np.float32);f=np.array(F,np.int32);m=np.array(M,np.int16)
 area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)/2
 # triangle UV per face, world planar only; no photo material
 uv=v[f][:,:,[0,2]]/2
 np.savez_compressed(D/name,V=v,F=f,M=m,UV=uv)
 return {'vertices':len(v),'triangles':len(f),'degenerateTriangles':int(np.sum(area<1e-8)),'boundsXYZ':[v.min(0).tolist(),v.max(0).tolist()], 'areaM2':float(area.sum())}
# Solid ground base, triangulated small tiles with color choice from projected multi-view sample variation.
# Existing qualified box remains independently saved; use top at same y+0.004 only after overlap check.
for a,b in zip(np.linspace(s0,s1,61)[:-1],np.linspace(s0,s1,61)[1:]):
 for l,h in zip(np.linspace(ol,oh,15)[:-1],np.linspace(ol,oh,15)[1:]):
  add([xyz(a,l,Y+.005),xyz(b,l,Y+.005),xyz(b,h,Y+.005),xyz(a,h,Y+.005)],[(0,2,1),(0,3,2)],int(rng.choice(5,p=[.06,.20,.48,.20,.06])))
# 7,800 independent folded blades, sparsity intentionally low (not a density claim; base material covers subpixel).
# Blades form 2-triangle tapered ribbons, varied leaf orientations and radial tilt.
for k in range(7800):
 s=rng.uniform(s0+.015,s1-.015);o=rng.uniform(ol+.015,oh-.015)
 p=xyz(s,o,Y+.006);h=rng.uniform(.025,.059);w=rng.uniform(.004,.008)
 a=rng.uniform(0,2*np.pi);lat=np.array([np.cos(a),0,np.sin(a)])
 bent=np.array([-np.sin(a),0,np.cos(a)])*rng.uniform(-.018,.018)
 add([p-lat*w*.5,p+lat*w*.5,p+np.array([0,h*.52,0])+bent*.25,p+np.array([0,h,0])+bent],[(0,1,2),(0,2,3)],int(rng.choice(5,p=[.10,.20,.35,.25,.10])))
# Keep grass geometry independent of crown.
grassmesh=save('north-lawn-detailed-unselected.npz');V.clear();F.clear();M.clear()
def tube(a,b,R,m,nseg=6):
 a,b=np.array(a),np.array(b);axis=unit(b-a)
 u=unit(np.cross(axis,[0,1.,0] if abs(axis[1])<.92 else [1.,0,0]));v=np.cross(axis,u)
 tt=np.arange(nseg)*2*np.pi/nseg;ring=R*(np.cos(tt)[:,None]*u+np.sin(tt)[:,None]*v)
 add(np.r_[a+ring,b+ring*.55],[(i,(i+1)%nseg,(i+1)%nseg+nseg)for i in range(nseg)]+[(i,(i+1)%nseg+nseg,i+nseg)for i in range(nseg)],m)
# Each crown has a rippled irregular dark leaf-volume core, 1,450 separate 3–7cm folded leaves, branches.
# Dense underside core is not exposed smooth sphere; relief changes at 10–18cm scale.
for si,s in enumerate(stations):
 # front-facing hedge radius constrained by silhouette, back extent estimated.
 rlong=1.23;rcross=rad
 # leaf/scaffold points defined relative to exact ellipse. Keep all geometry within station/edge envelope.
 def loc(a,b,r=1.):
  return xyz(s+rlong*r*np.sin(a)*np.cos(b),center-rcross*r*np.cos(a)*np.cos(b),Y+height*(.5+.5*r*np.sin(b)))
 # Irregular outer core: many small radial variations and mottled materials.
 rings=15;seg=48;vv=[loc(0,-np.pi/2,.90),loc(0,np.pi/2,.90)]
 for j in range(1,rings):
  b=-np.pi/2+np.pi*j/rings
  for k in range(seg):
   a=k*2*np.pi/seg
   q=.85+.055*np.sin(a*7+si)*np.cos(b*9)+.035*np.sin(a*13+b*17)+rng.uniform(-.018,.018)
   vv.append(loc(a,b,q))
 ff=[]
 for k in range(seg):
  i=(k+1)%seg;ff.append([0,2+k,2+i])
  for j in range(rings-2):
   a=2+j*seg+k;b=2+j*seg+i;c=b+seg;dd=a+seg;ff.extend([[a,dd,b],[b,dd,c]])
  ff.append([2+(rings-2)*seg+k,1,2+(rings-2)*seg+i])
 start=len(V);V.extend(vv);F.extend(np.array(ff)+start);M.extend(rng.integers(5,10,len(ff)))
 # Branches to shell interior; woody support mostly concealed.
 for k in range(23):
  a=rng.uniform(0,2*np.pi);b=rng.uniform(-.25,1.35)
  p=xyz(s+rng.uniform(-.10,.10),center+rng.uniform(-.10,.10),Y+.04)
  q=loc(a,b,.67);tube(p,q,rng.uniform(.008,.018),10)
  for j in range(2):
   r=loc(a+rng.uniform(-.20,.20),b+rng.uniform(-.22,.22),.84)
   tube((p+q)/2,r,rng.uniform(.003,.006),10)
 for k in range(1450):
  a=rng.uniform(0,2*np.pi);b=np.arcsin(rng.uniform(-.70,.99))
  # outer silhouette inside fitted ellipse (small foliage relief)
  p=loc(a,b,rng.uniform(.89,.975))
  normal=unit(p-xyz(s,center,Y+height*.5)+np.array([0,.03,0]))
  # Leaves varied orientation, not uniformly camera-facing or identical disks.
  axis=unit(normal+rng.normal(0,.75,3));u=unit(np.cross(axis,[0,1.,0] if abs(axis[1])<.95 else [1.,0,0]))
  w=unit(np.cross(axis,u));phi=rng.uniform(0,2*np.pi);lu=np.cos(phi)*u+np.sin(phi)*w;lw=np.cross(axis,lu)
  L=rng.uniform(.040,.070);W=rng.uniform(.020,.038);fold=rng.uniform(.002,.006)
  vv=[p-lu*L*.52,p-lu*L*.12+lw*W*.46,p+lu*L*.17+lw*W*.35,p+lu*L*.50,p+lu*L*.17-lw*W*.35,p-lu*L*.12-lw*W*.46,p+axis*fold]
  add(vv,[(i,(i+1)%6,6)for i in range(6)],int(rng.choice(np.arange(5,10),p=[.08,.18,.38,.24,.12])))
hedgemesh=save('north-hedge-detailed-unselected.npz')
# Projection-derived geometry already validated in base report, details have no individual leaf validation.
out={'basisReport':'north-planting-border-public.json','sourceColorEvidence':{'grass':grass,'hedge':hedge},'materials':materials,
 'meshAudits':{'grass':grassmesh,'hedge':hedgemesh},'detailCounts':{'grassBlades':7800,'individualHedgeLeaves':1450*len(stations),'branchTubes':69*len(stations),'crownSites':len(stations)},
 'detailScalesM':{'grassBladeHeight':[.025,.059],'grassBladeWidth':[.004,.008],'hedgeLeafLength':[.040,.070],'hedgeLeafWidth':[.020,.038],'twigsRadius':[.003,.018]},
 'materialNote':'RGB table is estimated linear PBR base color, not the source sRGB observation: grass median linear *1.18 with blue floor, hedge median linear *2.65 and minimum due to very low illumination; exact exposure/reflectance unavailable. Renderer must check under its own lighting.',
 'curbEvidence':'A pale stone stair/planter end wall and dark planter face are visible at southern end in 65/68/69, but near lawn promenade edge is occluded by seated visitors; no continuous curb height or toe triangulation. No raised lawn edge, seating wall or stone curb added. Preserve previous fitted horizontal visual surface; verify ground support independently.',
 'limits':'All added botanical surface detail and individual blade/leaf/twig geometry are estimates, not a botanical identification or photogrammetry of foliage. No source images or texture crops embedded; retain earlier proxy meshes unchanged, use these detailed alternatives only where independently validated envelope accepted.'}
(D/'north-planting-detail-public.json').write_text(json.dumps(out,indent=2));print('mesh',out['meshAudits'],'details',out['detailCounts'])
