from pathlib import Path
import sys,json,numpy as np
from scipy.spatial import cKDTree
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
A=json.load(open(O/'tree-anchor-fits-public.json'));CF=json.load(open(O/'crown-fit-public.json'))
rng=np.random.default_rng(919121)
V=[];F=[];M=[];UV=[];mats=[]
def mat(name,rgb,rough=.8,**extra):mats.append(dict(name=name,rgb=list(rgb),roughness=rough,**extra));return len(mats)-1
def tri(a,b,c,m):
 aa,bb,cc=map(np.asarray,[a,b,c]);if0=np.linalg.norm(np.cross(bb-aa,cc-aa))
 if if0<1e-10:return
 i=len(V);V.extend([aa,bb,cc]);F.append([i,i+1,i+2]);M.append(m);UV.append([[0,0],[1,0],[.5,1]])
def cyl(a,b,ra,rb,m,n=7,cap=False):
 a,b=np.array(a),np.array(b);t=unit(b-a);h=unit(np.cross(t,[0,1,0]if abs(t[1])<.95 else [1,0,0]));vv=np.cross(t,h)
 for j in range(n):
  k=(j+1)%n;d0=np.cos(j*2*np.pi/n)*h+np.sin(j*2*np.pi/n)*vv;d1=np.cos(k*2*np.pi/n)*h+np.sin(k*2*np.pi/n)*vv
  p=a+ra*d0;q=a+ra*d1;r=b+rb*d1;s=b+rb*d0
  tri(p,q,r,m);tri(p,r,s,m)
  if cap:tri(a,q,p,m);tri(b,s,r,m)
def ground(p):
 st=np.array([(p[0]-a[0])*u[0]+(p[2]-a[1])*u[1],(p[0]-a[0])*v[0]+(p[2]-a[1])*v[1]])
 return float(grade(st))
bark=mat('young-tree weathered warm-gray bark, physical estimate',[.20,.175,.13],.91)
stake=mat('slender weathered tripod support wood',[.25,.22,.19],.89)
strap=mat('dark ties around trunk and stake tops',[.047,.043,.036],.86)
soil=mat('dark soil pit; authored appearance',[.063,.051,.034],.95)
# Original physical palette; per-tree observed median provided separately. 
goldpal=[[.29,.28,.070],[.37,.32,.069],[.46,.36,.07],[.35,.34,.093],[.23,.255,.07],[.52,.44,.12],[.40,.385,.115]]
greenpal=[[.16,.245,.059],[.22,.30,.068],[.28,.34,.08],[.20,.295,.083],[.13,.22,.053],[.35,.37,.10],[.26,.31,.09]]
gmat=[mat(f'gold-olive autumn broadleaf {i}',p,.76,twoSided=True)for i,p in enumerate(goldpal)]
emat=[mat(f'green-olive autumn broadleaf {i}',p,.74,twoSided=True)for i,p in enumerate(greenpal)]
results={};leafAll={}
for k in 'BCDEF':
 q=A[k];root=np.array(q['freeRootXYZ']);tie=np.array(q['tieXYZ']);rad=q['radiusM'];base=root.copy();base[1]=ground(root);freeY=root[1];delta=freeY-base[1]
 # physically modeled trunk reaches selected ground at independently triangulated horizontal root location.
 # no alteration to paving, tree root vertical source discrepancy reported rather than floating above.
 b0=base.copy();b0[1]-=.09
 trunkrad=.085 if k!='F'else .071
 cyl(b0,base+[0,.18,0],trunkrad+.018,trunkrad,bark,14,True);cyl(base+[0,.18,0],tie,trunkrad,.052,bark,14)
 # Individual support stakes orient from actual support box observed; feet inferred evenly around pit with source-like spread, distinct rotations.
 rot={'B':.30,'C':.52,'D':.10,'E':.38,'F':.73}[k]
 for ang in [rot,rot+2.094,rot+4.189]:
  n0=np.array([np.cos(ang),0,np.sin(ang)]);foot=base+n0*(rad+.18);foot[1]=ground(foot)-.035;tip=tie+n0*.069
  cyl(foot,tip,.024,.019,stake,8)
 cyl(tie-[0,.042,0],tie+[0,.042,0],.087,.087,strap,12)
 # circular source-fit pit disk follows exact currently selected grade, no raised or invented floor
 theta=np.linspace(0,2*np.pi,36,endpoint=False);center=base.copy();center[1]+=.005
 rim=np.array([base+rad*np.array([np.cos(t),0,np.sin(t)])for t in theta])
 rim[:,1]=[ground(p)+.005 for p in rim]
 for i in range(len(rim)):
  j=(i+1)%len(rim);tri(center,rim[j],rim[i],soil)
 # Individually supported voxel set generates branch and leaf volume; use highest observed group support, distinct geometry per tree.
 z=np.load(O/f'{k}-crown-support-private.npz');P=z['P'];C0=z['colors'].astype(float)/255;SS=z['scores']
 good=(C0[:,:,1]-C0[:,:,2]>.032)&(C0[:,:,0]-C0[:,:,2]>(.0 if k=='E'else .035))&(C0[:,:,0]<C0[:,:,1]*1.68)&(C0[:,:,1]<C0[:,:,0]*1.88)
 C0[~good]=np.nan;col=np.nanmedian(C0,axis=0);fallback=np.array([.33,.35,.13])if k=='E'else np.array([.36,.33,.13]);col=np.where(np.isfinite(col),col,fallback)
 # select compact 0.31m cells with genuine high-support volume, cap density according to observed crown character.
 cells=np.floor(P/.31).astype(int);uq,iv,ct=np.unique(cells,axis=0,return_inverse=True,return_counts=True);idx=[];ci=[]
 for j in np.flatnonzero(ct>=6):
  a0=np.flatnonzero(iv==j);cen=P[a0].mean(0);kk=a0[np.argmin(np.linalg.norm(P[a0]-cen,axis=1))];idx.append(kk);ci.append(j)
 idx=np.array(idx);ci=np.array(ci);maxclusters={'B':135,'C':205,'D':190,'E':235,'F':165}[k];choose=rng.choice(len(idx),min(maxclusters,len(idx)),replace=False,p=np.sqrt(ct[ci])/np.sqrt(ct[ci]).sum());centers=P[idx[choose]]
 leafTop=np.quantile(P[:,1],.995);stemTop=max(leafTop,2.15 if k=='B'else leafTop+.13)
 # source B shows bare upper branches above lower autumn leaves. Sparse, tapered non-leaf branch tips, not invented dense canopy.
 def stem(y):
  h=(y-tie[1])/max(.1,stemTop-tie[1]);lean=(tie-root).copy();lean[1]=0;return tie+[0,y-tie[1],0]+lean*.38*h
 yy=np.linspace(tie[1],stemTop,9)
 for i in range(len(yy)-1):
  rr=.052*(1-i/8)+.0015;rr1=.052*(1-(i+1)/8)+.0013;cyl(stem(yy[i]),stem(yy[i+1]),rr,rr1,bark,8)
 if k=='B':
  # sparse upper branching observable in source; distal exact twig locations inferred; no leaves beyond the supported volume.
  for j,(h,rl,theta)in enumerate([(0.58,.8,.5),(.62,1.0,2.65),(.73,.72,4.4),(.80,.55,1.6),(.89,.42,5.4)]):
   sy=tie[1]+h*(stemTop-tie[1]);start=stem(sy);dir0=np.array([np.cos(theta),0,np.sin(theta)])
   elbow=start+dir0*rl*.53+[0,.28,0];end=start+dir0*rl+[0,.65 if h<.8 else .38,0]
   cyl(start,elbow,.015,.007,bark);cyl(elbow,end,.007,.0015,bark)
 # Distinct tapered branch groups driven by cluster sector/height.
 rel=centers[:,[0,2]]-root[[0,2]];az=((np.arctan2(rel[:,1],rel[:,0])+2*np.pi)%(2*np.pi)*7/(2*np.pi)).astype(int);tier=np.floor((centers[:,1]-tie[1]+.4)/.75).astype(int)
 gg={}
 for i in range(len(centers)):gg.setdefault((tier[i],az[i]),[]).append(i)
 kdt=cKDTree(P);leaves=[];leafm=[]
 for key,ii in gg.items():
  qq=centers[ii];end=qq.mean(0);start=stem(max(tie[1],min(end[1]-.30,stemTop-.3)));elbow=start+(end-start)*.57;elbow[1]-=.09
  if np.linalg.norm(start-elbow)>.01:cyl(start,elbow,.018,.011,bark)
  if np.linalg.norm(end-elbow)>.01:cyl(elbow,end,.011,.006,bark)
  for cen in qq:
   if np.linalg.norm(cen-end)>.025:cyl(end,cen,.0045,.0015,bark,5)
   neigh=kdt.query_ball_point(cen,.24)
   if not neigh:continue
   nl=int(rng.integers(10,17 if k!='E'else 19));ix=rng.choice(neigh,nl,replace=True)
   for j in ix:
    p=P[j]+rng.uniform(-.035,.035,3);uu=unit(rng.normal(size=3));uu[1]*=.70;uu=unit(uu);nn=unit(np.cross(uu,rng.normal(size=3)));vv=np.cross(nn,uu)
    length=rng.uniform(.065,.112);width=length*rng.uniform(.46,.70)
    p0=p-uu*length*.5;p1=p+uu*length*.5
    mid=p+nn*length*.07;left=p-uu*.10*length+vv*width*.5;right=p-uu*.10*length-vv*width*.5;left2=p+uu*.21*length+vv*width*.38;right2=p+uu*.21*length-vv*width*.38
    c0=col[j];diff=c0[0]-c0[1];bright=c0.mean()
    if diff>.028:mi=2 if bright>.29 else 1
    elif diff<-.025:mi=3 if bright>.27 else 4
    else:mi=0 if bright<.30 else 6
    if rng.random()<.08:mi=5
    m=(emat if k=='E'else gmat)[mi]
    for p2,p3 in [(p0,left),(left,left2),(left2,p1),(p1,right2),(right2,right),(right,p0)]:tri(p2,p3,mid,m)
    leaves.append(p);leafm.append(m)
 leaves=np.array(leaves);leafAll[k]=leaves
 results[k]={'freeSourceRootXYZ':root.tolist(),'renderGroundRootXYZ':base.tolist(),'sourceRootToRenderedGradeDeltaM':float(delta),'tieXYZ':tie.tolist(),'pitRadiusM':rad,'twigClusters':len(centers),'mainBranchGroups':len(gg),'physicalLeafCount':len(leaves),'leafMinXYZ':leaves.min(0).tolist(),'leafMaxXYZ':leaves.max(0).tolist(),'stemTopY':float(stemTop),'heightAboveRenderFloorM':float(stemTop-base[1]),'observedColorMedianSRGB':np.median(col,axis=0).tolist(),'limits':'Independently triangulated horizontal root; authored lower trunk extends to current selected grade. Original source root elevation preserved in metadata; no terrain changes. Color hull constrains physical shape only, actual stems/twigs and leaf positions inferred.'}
 print(k,results[k],flush=True)
vv=np.array(V,'f4');ff=np.array(F,'i4');mm=np.array(M,'i2');uu=np.array(UV,'f4');area=np.linalg.norm(np.cross(vv[ff[:,1]]-vv[ff[:,0]],vv[ff[:,2]]-vv[ff[:,0]]),axis=1)/2
# precision threshold on float32 after export: filter degenerate tiny faces if encountered.
keep=(area>1e-9);ff=ff[keep];mm=mm[keep];uu=uu[keep];assert np.isfinite(vv).all()
np.savez_compressed(O/'five-young-tree-groups-geometry-v1-private.npz',V=vv,F=ff,M=mm,UV=uu)
np.savez_compressed(O/'five-leaf-centers-private.npz',**leafAll)
report={'name':'Five individually observed young tree groups B–F on Signal Plaza measured paving band, no cloned or rear row','format':'V local XYZ (Y up), Blender X,-Z,Y; F, M per-face, UV triangle corners; physical mats, leaf double-sided','materials':mats,'groups':results,'triangleCount':len(ff),'vertexCount':len(vv),'limits':'Retains all independently measured XZ roots. Physical pit disks follow current inferred grade, trunk extensions reconcile demonstrable vertical discrepancy with selected floor. Do not treat source-visible vertical roots as actually grounded on selected grade. No changes to ground or navigation. Crown source position and silhouette constrained by multi-view color; actual individual leaves/twigs inferred.'}
(O/'five-young-tree-groups-geometry-v1-public.json').write_text(json.dumps(report,indent=2));print('triangles',len(ff),flush=True)
