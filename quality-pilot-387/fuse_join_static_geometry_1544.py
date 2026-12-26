"""Fuse static semantic cross-supported join depth into evidence for
physical railing, raised planter and foliage, camera-disjoint geometry
check. No source texture plates or fabricated surfaces selected."""
from pathlib import Path
import json,cv2,numpy as np,math
from scipy.ndimage import median_filter
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-static-fusion-1544';D.mkdir(exist_ok=True)
q=np.load(P/'west-join-depth-1522/sweep-cross-supported-private.npz');DEP=q['depth'];C=q['C'];R=q['R'];n,H,W=DEP.shape;cam=json.load(open(P/'west-join-feature-refine-1513/camera-list-1513-private.json'));files={f.stem:f for fo in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in fo.glob('*.jpg')}
theta=(np.arange(W)+.5)/W*2*np.pi;e=(.5-(np.arange(H)+.5)/H)*np.pi;T,E=np.meshgrid(theta,e);rays=np.stack([np.sin(T)*np.cos(E),np.sin(E),-np.cos(T)*np.cos(E)],-1)
a=json.load(open(P/'west-join-ground-1527/join-ground-1527-public.json'));base=np.array(a['baseXZ']);plane=np.array(a['planeABC']);path=C[:,[0,2]];seg=path[1:]-path[:-1];den=(seg*seg).sum(1);dist=np.sqrt(den);cum=np.r_[0,np.cumsum(dist)]
pts=[];classes=[];cols=[];ids=[];ranges=[]
cv2.setNumThreads(1)
for i in range(n):
 l=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-labels.png'),0);l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);mask=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-static.png'),0);mask=cv2.resize(mask,(W,H),interpolation=cv2.INTER_NEAREST)>0
 d=DEP[i];xyz=C[i]+(rays@R[i].T)*d[...,None];Y=plane[0]*(xyz[...,0]-base[0])+plane[1]*(xyz[...,2]-base[1])+plane[2];h=xyz[...,1]-Y
 ok=(d>0)&(d<33)&mask&(l>=2)&(l<=9)&(h>-.25)&(h<21)
 rec=cam[i];path0=Path('native-route-train')/(rec['id']+'.jpg')if rec['old']else files[rec['id']];im=cv2.imread(str(path0),cv2.IMREAD_REDUCED_COLOR_4);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
 pts.extend(xyz[ok]);classes.extend(l[ok]);cols.extend(im[ok,::-1]);ids.extend([i]*int(ok.sum()));ranges.extend(d[ok])
xyz=np.array(pts);lab=np.array(classes);colors=np.array(cols,'u1');ids=np.array(ids);dep=np.array(ranges);Y=plane[0]*(xyz[:,0]-base[0])+plane[1]*(xyz[:,2]-base[1])+plane[2];h=xyz[:,1]-Y
rel=xyz[:,None,[0,2]]-path[:-1];u=np.clip((rel*seg).sum(2)/np.maximum(den,1.e-8),0,1);v=rel-u[...,None]*seg;idx=np.argmin(np.linalg.norm(v,axis=2),axis=1);direction=seg[idx]/dist[idx,None];d0=v[np.arange(len(xyz)),idx];lateral=d0[:,0]*direction[:,1]-d0[:,1]*direction[:,0];station=cum[idx]+u[np.arange(len(xyz)),idx]*dist[idx]
# CAMERA-DISJOINT geometry reserve (not whole appearance reserve).
reserve=(ids%4)==2;train=~reserve
def boundary(kind):
 if kind=='river-stone-edge':ok=(np.isin(lab,[3,4,5]))&(h>.08)&(h<1.40)&(lateral>1.5)&(lateral<10.0)
 else:ok=(np.isin(lab,[3,4,9]))&(h>.15)&(h<1.70)&(lateral<-6)&(lateral>-17)
 out=[]
 for s in np.arange(3,cum[-1],5):
  a=ok&(abs(station-s)<3.5)&train;b=ok&(abs(station-s)<3.5)&reserve
  if a.sum()<12 or len(np.unique(ids[a]))<2:continue
  vl=lateral[a];hist,edges=np.histogram(vl,bins=np.arange(-18,10.1,.25));mode=(edges[hist.argmax()]+edges[hist.argmax()+1])*.5;near=a&(abs(lateral-mode)<.55);offset=float(np.median(lateral[near]));near2=b&(abs(lateral-offset)<.65)
  if near.sum()<8:continue
  residual=float(np.median(abs(lateral[near2]-offset)))if near2.any()else None;qual=bool(near2.sum()>=5 and residual<.40)
  out.append({'stationM':float(s),'offsetM':offset,'fitPoints':int(near.sum()),'fitCameras':int(len(np.unique(ids[near]))),'reserveSupportPoints':int(near2.sum()),'reserveMedianResidualM':residual,'qualifiedLocal':qual,'limits':'low semantic wall/fence/pole geometric edge candidates; exact railing cross-section not established'})
 return out
east=boundary('river-stone-edge');west=boundary('west-planter')
# Multi-view voxel surface support, keep distinct cameras and class vote.
# 0.5m cells avoid pretending that noisy depth samples are exact surfaces.
vox=np.floor(xyz/.5).astype('i4');uniq,inv=np.unique(vox,axis=0,return_inverse=True);order=np.argsort(inv);counts=np.bincount(inv);beg=np.r_[0,np.cumsum(counts)];F=[];FC=[];FL=[];FS=[];FH=[]
for i in range(len(uniq)):
 ix=order[beg[i]:beg[i+1]]
 if len(ix)<2:continue
 nc=int(len(np.unique(ids[ix])))
 if nc<2:continue
 labels=np.bincount(lab[ix],minlength=10);cls=int(labels.argmax());valid=ix[lab[ix]==cls]
 if len(np.unique(ids[valid]))<2:continue
 F.append(np.median(xyz[valid],axis=0));FC.append(np.median(colors[valid],axis=0));FL.append(cls);FS.append(nc);FH.append(float(np.median(h[valid])))
F=np.array(F,'f4');FC=np.array(FC,'u1');FL=np.array(FL,'u1');FS=np.array(FS,'u1');FH=np.array(FH,'f4')
rep={'inputStaticClassDepthPoints':len(xyz),'multiCameraVoxels':len(F),'voxelMeters':.5,'vegetationVoxels':int((FL==8).sum()),'newZoneVoxels':int(np.sum(F[:,2]>=C[8,2])),'pathLengthM':float(cum[-1]),'newCameraPathLengthM':float(cum[-1]-cum[8]),'riverEdgeCandidates':east,'westPlanterCandidates':west,'qualifiedRiverSections':sum(x['qualifiedLocal']for x in east),'qualifiedPlanterSections':sum(x['qualifiedLocal']for x in west),'limits':'Coarse multi-camera semantic evidence, not explicit surface or actual railing. Labels imperfect. Local reserved camera support measured only on compatible observed edges; continuous geometry gaps must be modeled as candidate, not guaranteed position.'}
(D/'join-static-fusion-1544-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(D/'join-fused-voxels-1544-private.npz',xyz=F,rgb=FC,label=FL,support=FS,heightAbovePlane=FH,path=path,station=cum);print(rep,flush=True)
# Plan-view diagnostic with actual geometry voxels and camera centers.
from PIL import Image,ImageDraw
lo=path.min(0)-[23,5];hi=path.max(0)+[12,5];sc=9.;W0,H0=np.ceil((hi-lo)*sc).astype(int);I=Image.new('RGB',(W0,H0),'#202a35');d=ImageDraw.Draw(I);palette={2:'#d9b98c',3:'#c1b19f',4:'#00d9ff',5:'#f4ced1',6:'#ffd800',7:'#72b8ff',8:'#54b969',9:'#a9a37c'}
def pp(q):return tuple((q-lo)*sc)
for i in np.argsort(F[:,1]):
 x,y=pp(F[i,[0,2]]);d.ellipse((x-1,y-1,x+1,y+1),fill=palette.get(int(FL[i]),'#eee'))
d.line([pp(q)for q in path],fill='#ffe878',width=3);d.text((6,8),'Static cross-view voxels / real camera path',fill='white');I.save(D/'join-static-fusion-plan-1544-private.jpg',quality=94)
