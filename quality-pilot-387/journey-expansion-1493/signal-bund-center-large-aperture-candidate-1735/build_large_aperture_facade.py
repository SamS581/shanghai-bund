from pathlib import Path
import numpy as np,json
from scipy.spatial import ConvexHull
O=Path(__file__).resolve().parent;B=O.parent/'signal-bund-center-structure-candidate-1719';T=np.load(B/'bund-body-candidate-private.npz')['triangles'];M=json.load(open(B/'bund-body-index-private.json'))
V=[];F=[];MAT=[];faces=[]
def add(q,mat):
 idx=list(range(len(V),len(V)+len(q)));V.extend(q);F.append(idx);MAT.append(mat)
def plane_vertices(a,b,n,off,z):return np.array([*(a+off*n),z])
def gen_wall(name,side,xy,z0,z1,depth,kind):
 a,b=xy[side],xy[(side+1)%len(xy)];e=b-a;L=np.linalg.norm(e);n=np.array([e[1],-e[0]])/L
 # mitered outer corners; continuous exterior stone skin at corners.
 ep=a-xy[(side-1)%len(xy)];en=xy[(side+2)%len(xy)]-b
 np0=np.array([ep[1],-ep[0]])/np.linalg.norm(ep);np1=np.array([en[1],-en[0]])/np.linalg.norm(en)
 A=a+depth*(n+np0)/(1+n@np0);B=b+depth*(n+np1)/(1+n@np1)
 # actual broad front source face approximate normalized bay positions; other faces mirrored physical fallback.
 if kind=='main':
  bays=[(.07,.085,'regular'),(.23,.09,'tall'),(.32,.027,'slot'),(.44,.155,'central'),(.60,.085,'slot'),(.75,.105,'tall'),(.90,.065,'regular')]
  if side==2 or side==0:bays=[(1-x,w,k)for x,w,k in bays[::-1]]
  pitch=(z1-z0)/43;levels=43
 elif kind=='wing':
  bays=[(.27,.185,'regular'),(.73,.185,'regular')];pitch=(z1-z0)/36;levels=36
 else:
  bays=[(.11,.115,'regular'),(.28,.075,'long'),(.46,.18,'central'),(.64,.075,'long'),(.82,.12,'regular')];pitch=(z1-z0)/5;levels=5
  if side==2 or side==0:bays=[(1-x,w,k)for x,w,k in bays[::-1]]
 rect=[]
 for bi,(u,w,mode)in enumerate(bays):
  l=(u-w/2)*L;r=(u+w/2)*L
  if kind=='shaft' and mode=='long':
   rect.append((l,r,z0+.75,z1-1.65));continue
  k=0
  while k<levels:
   # Tall dark stacked modules alternate with single stories. Retain slab rhythm as physical geometry,
   # no claim every actual floor/hidden elevation has this pattern.
   if mode=='slot':group=2 if (k+bi)%5 in (1,2,3)and k+1<levels else 1
   elif mode=='tall':group=2 if (k+bi)%4 in (1,2)and k+1<levels else 1
   else:group=1
   zlo=z0+k*pitch;zhi=z0+(k+group)*pitch
   pad=.45 if kind=='main' else(.62 if kind=='wing' else .38)
   if group>1:pad=.48
   # small wing windows / broad centered clustered dark areas, pale real wall surround
   if kind=='wing':pad=.72
   rect.append((l,r,zlo+pad,zhi-pad));k+=group
 # Convert core-face U coordinates to outer mitered wall coordinates, inset plane glazing on core.
 def outer(u,z):return np.array([*(A+(B-A)*u/L),z])
 def inner(u,z):return np.array([*(a+e*u/L+n*.035),z])
 # Stone shell cells by exact bay boundaries and aperture height boundaries with no overlapping same-plane faces.
 xs=sorted(set([0.,L]+[v for r in rect for v in r[:2]]));zs=sorted(set([z0,z1]+[v for r in rect for v in r[2:]]))
 for x,x1 in zip(xs,xs[1:]):
  for z,z2 in zip(zs,zs[1:]):
   u=(x+x1)/2;v=(z+z2)/2
   if any(l<u<r and b<v<t for l,r,b,t in rect):continue
   add([outer(x,z),outer(x1,z),outer(x1,z2),outer(x,z2)],0)
 # Recesses and reveal walls; glazing on core plane +0.035 m, no actual cut through underlying structural core.
 for l,r,b,t in rect:
  oo=[outer(l,b),outer(r,b),outer(r,t),outer(l,t)];ii=[inner(l,b),inner(r,b),inner(r,t),inner(l,t)]
  add(ii,1)
  for k in range(4):add([oo[k],oo[(k+1)%4],ii[(k+1)%4],ii[k]],0)
  # Two-story dark slot: no bright fake floor division across aperture, glazing remains continuous.
 # near roof/base concealed geometry; cap strip connects outer and core plane, no floating sheets
 for z,fl in [(z0,True),(z1,False)]:
  q=[outer(0,z),outer(L,z),inner(L,z),inner(0,z)]
  add(q[::-1]if fl else q,0)
 area=sum((r-l)*(t-b)for l,r,b,t in rect);faces.append({'core':name,'side':side,'faceWidthM':float(L),'stories':levels,'storyPitchM':float(pitch),'openingCount':len(rect),'openingFaceAreaFraction':float(area/(L*(z1-z0))),'bayCenterFractions':[(x,w,k)for x,w,k in bays],'revealDepthM':depth-.035,'evidence':'source-constrained front pattern'if side==3 and kind=='main'else'approximate grouped physical context'})
for m in M:
 if not m['modified']or 'solid core'not in m['object']:continue
 name=m['object'];t=T[m['start']:m['start']+m['count']];xy=np.unique(t.reshape(-1,3)[:,:2],axis=0);xy=xy[ConvexHull(xy).vertices];z0=float(t[:,:,2].min());z1=float(t[:,:,2].max());kind='main'if 'main tower' in name else('wing'if 'corner wing'in name else'shaft');depth={'main':.42,'wing':.26,'shaft':.38}[kind]
 for i in range(len(xy)):gen_wall(name,i,xy,z0,z1,depth,kind)
v=np.array(V);q=np.array(F);mat=np.array(MAT);tri=np.concatenate([v[q[:,[0,1,2]]],v[q[:,[0,2,3]]]],axis=0);tid=np.tile(mat,2)
np.savez_compressed(O/'large-aperture-facade-private.npz',triangles=tri.astype(np.float32),material=tid.astype(np.int32))
with open(O/'large-aperture-facade.obj','w')as f:
 f.write('mtllib large-aperture-facade.mtl\no 1735 Bund Center source-informed recessed aperture facade\n')
 for p in v:f.write('v %.5f %.5f %.5f\n'%tuple(p))
 for j,name in [(0,'pale_structural_stone'),(1,'dark_recessed_glazing')]:
  f.write('usemtl '+name+'\n')
  for idx in q[mat==j]:f.write('f '+' '.join(str(x+1)for x in idx)+'\n')
(O/'large-aperture-facade.mtl').write_text('newmtl pale_structural_stone\nKd 0.43 0.43 0.45\nKs 0.05 0.05 0.05\nNs 12\nnewmtl dark_recessed_glazing\nKd 0.085 0.10 0.13\nKs 0.18 0.18 0.18\nNs 28\n')
report={'mesh':'large-aperture-facade.obj','coordinateSystem':'Blender world meters, Z-up, assumes CP1719 affine already applied to 16 scoped 873 objects','preserveExistingCore':True,'disableExistingReliefObjects':[r['object']for r in M if r['modified']and 'relief'in r['object']],'preserveCrownAndOriginalTerminalPiers':True,'candidateVertices':len(v),'candidateFaces':len(q),'candidateGlassQuads':int((mat==1).sum()),'maxDepthM':.42,'faces':faces,'limits':'Main visible front source-informed dark aperture spacing and width, grouped alternating tall slots; all opaque structural geometry remains attached to exact affine core, no cut into original core. Width/depth/group placement approximate rather than surveyed. Unseen faces inferred. No crown or collar altitude correction. Do not use along with prior pane/collar candidates. Check reserve projection/actual render before selection.'}
json.dump(report,open(O/'large-aperture-facade-aggregate-public.json','w'),indent=2);print(len(q),len(v),'glazing',int((mat==1).sum()));print([(r['core'],r['side'],r['openingCount'],round(r['openingFaceAreaFraction'],3))for r in faces])
