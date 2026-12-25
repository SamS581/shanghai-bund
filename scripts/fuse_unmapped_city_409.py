"""Actual cross-supported public training stereo point audit against full
mapped physical context. Reserve every fifth depth map for geometry validation.
Estimate missing elevated facades or height corrections only where independent
depth-map support agrees; inferred volume backs clearly marked."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
cv2.setNumThreads(2)
p=Path('quality-pilot-387');out=p/'stereo-context-409';out.mkdir(exist_ok=True)
buildings=[q for q in json.load(open(p/'context-406.json'))['buildings'] if q['bank']=='east'];poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
# Raster actual mapped footprints. 5m grid enough for conservative distance
# rejection. No unmapped building added over existing map within 20m.
step=5.;xmin=200.;xmax=3000.;zmin=-1800.;zmax=1800.;W=int((xmax-xmin)/step)+1;H=int((zmax-zmin)/step)+1
ids=np.zeros((H,W),'i4');height=np.zeros((H,W),'f4')
for i,b in enumerate(buildings,1):
 ring=np.asarray(b['ring']);poly=np.round((ring-[xmin,zmin])/step).astype('i4');cv2.fillPoly(ids,[poly],i)
 cv2.fillPoly(height,[poly],float(b['height']))
dist,idx=distance_transform_edt(ids==0,return_indices=True);nearestId=ids[tuple(idx)]
X=[];Cam=[];RGB=[]
for k,q in enumerate(poses):
 f=Path('capture/depth',q['id']+'.npz')
 if not f.is_file():continue
 a=np.load(f);h,w=a['shape'];ix=a['index'];dep=a['depth'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi
 r=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)@np.asarray(q['rotationCameraToWorld']).T;P=np.asarray(q['cameraLocalM'])+r*dep[:,None]
 labels=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')).resize((w,h),Image.Resampling.NEAREST)).ravel()[ix]
 ok=(a['agree']>=2)&(dep>200)&(dep<3000)&(P[:,0]>xmin)&(P[:,0]<xmax)&(P[:,2]>zmin)&(P[:,2]<zmax)&(P[:,1]>6)&(P[:,1]<650)&(r[:,0]>.2)&np.isin(labels,[2,3])
 if not ok.any():continue
 X.append(P[ok].astype('f4'));Cam.append(np.full(ok.sum(),k,'i2'))
 # use compact rgb from prepared actual capture only for diagnostic visualization
 im=np.asarray(Image.open(Path('capture/train',q['id']+'-rgb.webp')).resize((w,h),Image.Resampling.BILINEAR));RGB.append(im.reshape(-1,3)[ix[ok]])
P=np.concatenate(X);cam=np.concatenate(Cam);rgb=np.concatenate(RGB);x=np.clip(np.rint((P[:,0]-xmin)/step).astype(int),0,W-1);z=np.clip(np.rint((P[:,2]-zmin)/step).astype(int),0,H-1);d=dist[z,x]*step;bid=nearestId[z,x];hold=cam%5==2
print('actual points',len(P),'independent reference maps',len(np.unique(cam)),flush=True)
# Stable upper-height evidence for mapped uncertain height structures only.
heights=[]
for i,b in enumerate(buildings,1):
 if not ('estimate' in str(b['source']).lower() or str(b['source'])=='default estimate'):continue
 if b['height']>100:continue
 candidate=(bid==i)&(d<12)&(P[:,1]>b['height']+15)&(P[:,1]<450)
 train=candidate&~hold;test=candidate&hold
 if train.sum()<80 or test.sum()<20 or len(np.unique(cam[train]))<5 or len(np.unique(cam[test]))<2:continue
 ht=float(np.percentile(P[train,1],88));hv=float(np.percentile(P[test,1],88))
 if abs(ht-hv)>15 or min(ht,hv)<b['height']+20:continue
 # Require stable highly elevated support in the direct footprint or 5m edge.
 near=candidate&(d<6)
 if (near&~hold).sum()<45 or (near&hold).sum()<10:continue
 if np.ptp(P[train,0])>80 or np.ptp(P[train,2])>90:continue
 new=round(min(ht,hv)+3,1)
 heights.append({'id':b['id'],'oldHeightM':b['height'],'estimatedNewHeightM':new,'trainTop88M':ht,'reservedMapTop88M':hv,'trainSamples':int(train.sum()),'testSamples':int(test.sum()),'trainCameras':len(np.unique(cam[train])),'testCameras':len(np.unique(cam[test])),'mapDistanceLimitM':12})
# Unmapped stable point clusters outside 25m margin of existing footprints.
unknown=(d>25)&(P[:,1]>18)&(P[:,0]<2650)
Q=P[unknown];cams=cam[unknown];isHold=cams%5==2
# 10m XZ cells, 10m vertical bins. Only cells with multi-reference support
# and vertical extent qualify for clustering.
s=10.;wx=int((xmax-xmin)/s)+1;hz=int((zmax-zmin)/s)+1
qxy=np.floor((Q[:,[0,2]]-[xmin,zmin])/s).astype('i4');q3=np.column_stack([qxy,np.floor(Q[:,1]/10).astype('i4')]);train=~isHold
A=q3[train];T=cams[train];uniq,inv=np.unique(A,axis=0,return_inverse=True);pairs=np.unique(np.column_stack([inv,T]),axis=0);support=np.bincount(pairs[:,0],minlength=len(uniq));vox=uniq[support>=3]
mask=np.zeros((hz,wx),'u1')
if len(vox):
 unique2,iv=np.unique(vox[:,:2],axis=0,return_inverse=True);counts=np.bincount(iv)
 for cell,num in zip(unique2,counts):
  xx0,zz0=cell
  if num>=3 and 0<=xx0<wx and 0<=zz0<hz:mask[zz0,xx0]=1
mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),'u1'));n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
cc=lab[np.clip(qxy[:,1],0,hz-1),np.clip(qxy[:,0],0,wx-1)]
planes=[]
for i in range(1,n):
 sel=cc==i;tr=sel&~isHold;te=sel&isHold
 if tr.sum()<150 or te.sum()<35 or len(np.unique(cams[tr]))<5 or len(np.unique(cams[te]))<2:continue
 A=Q[tr];Z=A[:,[0,2]];mid=np.median(Z,axis=0);cov=np.cov(Z.T);eig,U=np.linalg.eigh(cov);along=U[:,-1];normal=U[:,0]
 if normal[0]>0:normal=-normal
 l=(Z-mid)@along;nrm=(Z-mid)@normal;shift=float(np.median(nrm));base=mid+normal*shift;err=np.median(abs(nrm-shift));hTest=Q[te];testErr=np.median(abs((hTest[:,[0,2]]-base)@normal))
 lo,hi=np.percentile(l,[5,95]);yb,yt=np.percentile(A[:,1],[5,95]);yh=np.percentile(hTest[:,1],[5,95])
 if hi-lo<12 or hi-lo>130 or yt-yb<20 or err>8 or testErr>12 or abs(yt-yh[1])>25 or abs(normal[0])<.35:continue
 # Extend to ground only as a physically plausible inferred volume. Actual
 # observed front patch support and bounds retained for transparency.
 planes.append({'id':f'unmapped-{i}','frontCenterXZ':base.tolist(),'tangentXZ':along.tolist(),'normalXZ':normal.tolist(),'alongRangeM':[float(lo),float(hi)],'observedHeightRangeM':[float(yb),float(yt)],'estimatedRoofM':float(min(yt,yh[1])+3),'trainPoints':int(tr.sum()),'testPoints':int(te.sum()),'trainCameras':len(np.unique(cams[tr])),'testCameras':len(np.unique(cams[te])),'trainPlaneMedianM':float(err),'reservedPlaneMedianM':float(testErr),'limits':'Cross-supported elevated front plane; inferred down to terrain and estimated volume thickness, not surveyed building or known identity.'})
rep={'totalStereoSamples':len(P),'trainStereoSamples':int((~hold).sum()),'reservedStereoSamples':int(hold.sum()),'outsideMapStereoSamples':int(unknown.sum()),'referenceMaps':len(np.unique(cam)),'estimatedHeightCorrections':heights,'acceptedUnmappedFrontPlanes':planes,'limits':'Only earlier frozen training cameras, every fifth depth map reserved from fitting. Stereo uncertainty increases with distance; avoid mapped footprints by 25m. Existing published heights retained. Independently reserved depth maps are not independent image appearance validation.'}
(out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k not in ['estimatedHeightCorrections','acceptedUnmappedFrontPlanes']},flush=True);print('height candidates',len(heights),'plane candidates',len(planes),flush=True)
# Actual diagnostic plan view. Color measured points by elevation, yellow
# proposed footprints/planes. No fabricated sky image.
W0,H0=1100,850;im=Image.new('RGB',(W0,H0),'#17232d');dr=ImageDraw.Draw(im)
def xy(x,z):return (20+(x-xmin)/(xmax-xmin)*(W0-40),20+(z-zmin)/(zmax-zmin)*(H0-40))
for b in buildings:dr.polygon([xy(*v) for v in b['ring']],outline='#587080')
for v in P[::max(1,len(P)//120000)]:
 x,y,z=v;dr.point(xy(x,z),fill=(int(min(230,45+y*.45)),170,130))
for a in planes:
 c=np.asarray(a['frontCenterXZ']);u=np.asarray(a['tangentXZ']);lo,hi=a['alongRangeM'];dr.line([xy(*(c+lo*u)),xy(*(c+hi*u))],fill='yellow',width=3)
for h in heights:
 b=next(q for q in buildings if q['id']==h['id']);dr.polygon([xy(*v) for v in b['ring']],outline='#ffb347',width=3)
dr.text((6,4),'Cross-supported training stereo / mapped footprints / inferred accepted candidates',fill='white');im.save(out/'audit-map.jpg',quality=92)
