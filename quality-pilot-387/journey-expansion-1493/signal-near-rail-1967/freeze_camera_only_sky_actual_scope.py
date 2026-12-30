"""Freeze source q79 and exact integrated river masks before candidate actual.
Source direction and semantic labels; no candidate image visible.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates,binary_erosion
D=json.load(open('CP1367-camera-sky-unanimous-depth-frozen-private.json'));G=np.array(D['gate']);GP=np.pad(G,((0,0),(1,1)),mode='wrap');coef=np.array(D['skyFit'])
def rays(c):
 w,h=c['resolution'];xx,yy=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);f=w*c['lens']/36;d=np.stack([(xx-w/2)/f,(h/2-yy)/f,-np.ones_like(xx)],-1);d=Rotation.from_euler('xyz',c['rotation']).apply(d.reshape(-1,3));d/=np.linalg.norm(d,axis=-1)[:,None];return d
def gate(d):
 e=np.arcsin(np.clip(d[:,2],-1,1));a=np.arctan2(d[:,1],d[:,0]);u=(a/(2*np.pi)+.5)*180;v=e/(np.pi/2)*45;return map_coordinates(GP,[v-.5,u+.5],order=1,mode='nearest')*(e>0)
def basis(d):
 x,y,z=d.T;return np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,z*z,x*(1-z)**2,y*(1-z)**2],-1)
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
q=P[79];assert q['role']=='holdout';base=f"holdout/{q['id']}";rgb=np.asarray(Image.open(io.BytesIO(Z.read(base+'-rgb.webp'))).convert('RGB'),dtype=np.float32)/255;lab=np.asarray(Image.open(io.BytesIO(Z.read(base+'-labels.png'))))
C=json.load(open('magnolia-face11-prior-q79-actual-audit-private.json'))['camera'];w,h=C['resolution'];d=rays(C);cam=d@B@np.asarray(q['rotationCameraToWorld']);lon=np.arctan2(-cam[:,0],cam[:,2]);lat=np.arcsin(np.clip(cam[:,1],-1,1))
def pano_coords(W,H):return [(0.5-lat/np.pi)*H-.5,(lon/(2*np.pi)+.5)*W-.5]
sr=np.stack([map_coordinates(rgb[:,:,i],pano_coords(rgb.shape[1],rgb.shape[0]),order=1,mode='wrap') for i in range(3)],-1).reshape(h,w,3);sl=map_coordinates(lab,pano_coords(lab.shape[1],lab.shape[0]),order=0,mode='wrap').reshape(h,w)
weight=gate(d).reshape(h,w);sky=binary_erosion(sl==10,iterations=4);core=sky&(weight>=.5);building=binary_erosion(sl==2,iterations=4);outside=(weight<.001);horizon=np.abs(d[:,2].reshape(h,w))<np.sin(np.deg2rad(4));lower=~(sky|core)&outside
prior=np.asarray(Image.open('magnolia-face11-prior-q79-actual-private.png').convert('RGB'),dtype=np.float32)/255
pred=np.clip(basis(d)@coef,0,1).reshape(h,w,3);expected=prior*(1-weight[:,:,None])+pred*weight[:,:,None]
sourceBefore=float(np.mean(abs(prior[core]-sr[core])));sourcePredict=float(np.mean(abs(expected[core]-sr[core])))
assert core.sum()>5000 and sky.sum()>core.sum()
np.savez_compressed('CP1367-q79-sky-actual-fixed-masks-private.npz',source=sr,weight=weight,sky=sky,core=core,building=building,outside=outside,horizon=horizon)
# Exact integrated river prior actual, no source pixel ground truth. Source-safe
# expected direction scope and visible sky diagnostic from archived blue sky.
I=json.load(open('CP1309-river-replacement-prior-audit-private.json'))['views'][0]['camera'];w,h=I['resolution'];r=rays(I);iw=gate(r).reshape(h,w);ip=np.array(Image.open('CP1309-river-replacement-prior-fourth-45-river-actual-private.png').convert('RGB'),dtype=float)/255
ref=np.median(ip[12:80,90:180].reshape(-1,3),axis=0);priorSky=np.max(abs(ip-ref),axis=-1)<.035;icore=priorSky&(iw>=.5);ioutside=iw<.001;ihorizon=np.abs(r[:,2].reshape(h,w))<np.sin(np.deg2rad(4))
np.savez_compressed('CP1367-river-sky-actual-fixed-masks-private.npz',weight=iw,priorFlatSkyDiagnostic=priorSky,core=icore,outside=ioutside,horizon=ihorizon)
out=dict(q79=dict(camera=C,sourceCorePixels=int(core.sum()),sourceSkyPixels=int(sky.sum()),buildingPixels=int(building.sum()),outsidePixels=int(outside.sum()),horizonPixels=int(horizon.sum()),actualPriorCoreMAE=sourceBefore,analyticExpectedCoreMAE=sourcePredict,expectedRelativeReduction=1-sourcePredict/sourceBefore),integratedRiver=dict(camera=I,priorFlatSkyDiagnosticPixels=int(priorSky.sum()),corePixels=int(icore.sum()),outsidePixels=int(ioutside.sum()),horizonPixels=int(ihorizon.sum())),criteria=dict(minimumQ79CoreSourceErrorReduction=.15,maximumBuildingSourceMAERegression=.01,maximumOutsideMeanRGBChange=.002,maximumOutsideStrongChangedFraction=.005,strongChange=.03,maximumHorizonMeanRGBChange=.002,minimumRiverCoreMeanChange=.01),limits='Q79 independent whole source reference; integrated walking eye lacks direct pixel ground truth, use frozen effect/control and visual coherence. Analytic expected is not actual rendering.')
Path('CP1367-actual-gates-frozen-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
