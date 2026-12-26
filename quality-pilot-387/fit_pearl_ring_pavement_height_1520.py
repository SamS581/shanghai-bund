"""Estimate relative camera height above mapped Lujiazui Ring deck from
actual pavement feature tracks and known geographic horizontal baseline.
Only training-candidate cameras, never whole-photo reserves. Robust
planar coincidence and a reserved-match test; no geodetic altitude claim."""
import json,cv2,numpy as np,math,time,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-height-1520';D.mkdir(exist_ok=True)
g=json.load(open(P/'journey-map-plan-1493-public.json'));o=g['originWGS84'];e=ET.parse(P/'map/pearl-context.osm').getroot();N={x.get('id'):(float(x.get('lon')),float(x.get('lat')))for x in e.findall('node')};w=next(x for x in e.findall('way')if x.get('id')=='48876367');v=np.array([N[x.get('ref')]for x in w.findall('nd')]);v[:,0]=(v[:,0]-o['lon'])*o['metersPerDegLon'];v[:,1]=(o['lat']-v[:,1])*o['metersPerDegLat'];z=np.linalg.lstsq(np.c_[2*v[:-1],np.ones(len(v)-1)],(v[:-1]**2).sum(1),rcond=None)[0];center=z[:2];radius=58.75;rad=np.linalg.norm(v-center,axis=1)
n=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));cand=[q for q in n if q.get('sequence')=='r2KyS04ZVvRltxAJsOonIe' and q['role']=='train-candidate'];files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')}
cam=[]
for q in cand:
 x=np.array([q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]])
 if abs(np.linalg.norm(x-center)-radius)<4.25:cam.append(q)
C=np.array([[q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]]for q in cam]);R=np.array([q['rotationCameraToWorld']for q in cam]);cv2.setNumThreads(2);sift=cv2.SIFT_create(nfeatures=2700,contrastThreshold=.018,edgeThreshold=10)
features=[];t=time.time()
for i,q in enumerate(cam):
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_GRAYSCALE_4);assert im is not None;H,W=im.shape
 # Only lower image incl pavement; exclude extremely distorted nadir
 a=np.zeros_like(im);a[int(H*.57):int(H*.83),:]=255
 kp,des=sift.detectAndCompute(im,a);pts=np.array([x.pt for x in kp]);theta=(pts[:,0]+.5)/W*2*np.pi;el=(.5-(pts[:,1]+.5)/H)*np.pi;ray=np.stack([np.sin(theta)*np.cos(el),np.sin(el),-np.cos(theta)*np.cos(el)],1)@R[i].T
 features.append((ray,des));print('features',i,len(kp),round(time.time()-t,1),flush=True)
# Sample nearest geographically distinct points (avoid duplicate traversals).
BF=cv2.BFMatcher(cv2.NORM_L2);I=[];J=[];U=[];V=[];H0=[];pairRows=[]
for i in range(len(cam)):
 dd=np.linalg.norm(C-C[i],axis=1);idx=[int(j)for j in np.argsort(dd) if j>i and 2.5<dd[j]<12][:3]
 for j in idx:
  ra,da=features[i];rb,db=features[j]
  if da is None or db is None:continue
  ab=BF.knnMatch(da,db,k=2);ba=BF.knnMatch(db,da,k=2);rev={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.73*n.distance};pairs=[(m.queryIdx,m.trainIdx)for m,n in ab if m.distance<.73*n.distance and rev.get(m.trainIdx)==m.queryIdx]
  if len(pairs)<8:continue
  pp=np.array(pairs);a=ra[pp[:,0]];b=rb[pp[:,1]]
  ok=(a[:,1]<-.25)&(b[:,1]<-.25);a=a[ok];b=b[ok]
  if len(a)<8:continue
  u=-a[:,[0,2]]/a[:,1,None];v2=-b[:,[0,2]]/b[:,1,None];delta=u-v2;den=(delta*delta).sum(1);B=C[j]-C[i];h=(delta@B)/np.maximum(den,1e-8);p=C[i]+u*h[:,None];err=np.linalg.norm(delta*h[:,None]-B,axis=1)
  ring=np.linalg.norm(p-center,axis=1);good=(h>1.1)&(h<5.1)&(err<.24)&(abs(ring-radius)<4.6)&(den>.10)
  if good.sum()<5:continue
  I.extend([i]*int(good.sum()));J.extend([j]*int(good.sum()));U.extend(u[good]);V.extend(v2[good]);H0.extend(h[good]);pairRows.append({'i':i,'j':j,'matches':int(good.sum()),'heightMedian':float(np.median(h[good])),'baselineM':float(dd[j])})
  print('match',i,j,int(good.sum()),round(float(np.median(h[good])),3),flush=True)
I,J=np.array(I),np.array(J);U,V,H0=np.asarray(U),np.asarray(V),np.asarray(H0);assert len(I)>500
hist,edges=np.histogram(H0,bins=np.arange(1.1,5.21,.10));mode=(edges[hist.argmax()]+edges[hist.argmax()+1])*.5
# Uniform ground implies common capture device height; remove obvious
# person/rail-height matches around secondary modes prior to robust fit.
keep=abs(H0-mode)<.50;I,J,U,V,H0=I[keep],J[keep],U[keep],V[keep],H0[keep];B=C[J]-C[I];rng=np.random.default_rng(1520);reserve=rng.random(len(I))<.20;train=~reserve;ix=np.flatnonzero(train);cnt=np.bincount(np.r_[I[train],J[train]],minlength=len(C));Hprior=float(np.median(H0[train]))
def res(h):return U*h[I,None]-V*h[J,None]-B
def fn(h):return np.r_[res(h)[train].ravel(),.12*(h-Hprior)]
sp=lil_matrix((len(ix)*2+len(C),len(C)),dtype='i1')
for k,q in enumerate(ix):sp[2*k:2*k+2,I[q]]=1;sp[2*k:2*k+2,J[q]]=1
for k in range(len(C)):sp[len(ix)*2+k,k]=1
fit=least_squares(fn,np.full(len(C),Hprior),bounds=(max(1.1,mode-.7),min(5.1,mode+.7)),loss='soft_l1',f_scale=.075,jac_sparsity=sp.tocsr(),max_nfev=70)
base=np.full(len(C),Hprior);h=fit.x;valid=cnt>=6
def met(y,idx):
 v=np.linalg.norm(res(y)[idx],axis=1);return {'medianM':float(np.median(v)),'p90M':float(np.quantile(v,.9)),'count':len(v)}
rep={'mapWay':'https://www.openstreetmap.org/way/48876367','actualMapCenterXZ':center.tolist(),'mapRadiusMedianM':float(np.median(rad)),'mapRadiusBoundsM':[float(rad.min()),float(rad.max())],'publishedDiameterM':117.5,'publishedDeckWidthM':9.7,'publishedMinClearanceM':5.7,'engineeringSource':'https://www.cnssce.org/32/201301/1596.html','trainCameraCandidates':len(cand),'inRingTrainCameras':len(cam),'matchedPairs':len(pairRows),'qualifiedPairs':int(np.sum(keep)),'pavementHeightModeM':float(mode),'heightPriorMedianM':Hprior,'correctedHeightMedianM':float(np.median(h[valid])),'correctedHeightRangeM':np.quantile(h[valid],[0,.1,.9,1]).tolist(),'camerasWithSixTrainingMatches':int(valid.sum()),'reservedMatchBefore':met(base,reserve),'reservedMatchAfter':met(h,reserve),'success':bool(fit.success),'limits':'Ground matches are geometry/pavement candidates, not semantic truth; reserve individual matched edges, not independent appearance photos. Deck absolute y adopted from published 7.9m over assumed local grade, not surveyed altitude.'}
D0=-3.43+7.9;poses=[]
for i,q in enumerate(cam):
 if valid[i]:poses.append({'id':q['id'],'worldXYZ':[float(C[i,0]),float(D0+h[i]),float(C[i,1])],'rotationCameraToWorld':q['rotationCameraToWorld'],'relativeHeightAboveDeckM':float(h[i]),'trainingEdges':int(cnt[i])})
(D/'ring-height-1520-public.json').write_text(json.dumps(rep,indent=2));(D/'ring-qualified-poses-1520-private.json').write_text(json.dumps(poses,indent=2));np.savez_compressed(D/'ring-height-observations-1520-private.npz',I=I,J=J,U=U,V=V,C=C,h=h,train=train)
print(rep,flush=True)
