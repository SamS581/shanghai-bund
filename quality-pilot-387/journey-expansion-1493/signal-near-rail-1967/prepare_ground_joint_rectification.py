"""Source-only close-pavement rectification on existing exact refined deck.
Ground semantic and available agreeing stereo-depth gates; never copies source
photos into scene. Whole holdout roles untouched until separate validation.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
TRAIN=[84,86,87,88,89,90,91,93,94];HOLD=[85,92,95];assert all(P[i]['role']=='train'for i in TRAIN) and all(P[i]['role']=='holdout'for i in HOLD)
STEP=.025;S=np.arange(260.,278.,STEP);C=np.arange(-2.5,2.5,STEP);D=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);s=np.linspace(D['stationStart'],D['stationEnd'],len(V));G=np.empty((len(S),len(C),3),np.float32)
for k,st in enumerate(S):
 q=np.array([[np.interp(st,s,V[:,i,j]) for j in range(3)]for i in range(31)]);side=q[-1,:2]-q[0,:2];side/=np.linalg.norm(side);x=(q[:,:2]-q[15,:2])@side
 assert np.all(np.diff(x)>0) and x[0]<C[0] and x[-1]>C[-1]
 for j in range(3):G[k,:,j]=np.interp(C,x,q[:,j])
def project(i,withDepth):
 q=P[i];o=B@np.asarray(q['cameraLocalM']);dv=G-o;dist=np.linalg.norm(dv,axis=-1);ray=dv@B@np.asarray(q['rotationCameraToWorld']);ray/=np.maximum(dist[...,None],1e-7);u=(np.arctan2(-ray[...,0],ray[...,2])/(2*np.pi)+.5)%1;v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 b=f"{q['role']}/{q['id']}";lab=np.asarray(Image.open(io.BytesIO(Z.read(b+'-labels.png'))));h,w=lab.shape
 gate=binary_erosion(np.isin(lab,[0,1]),iterations=2);sem=map_coordinates(gate.astype(np.uint8),[v*h-.5,u*w-.5],order=0,mode='wrap')>0
 valid=(dist>1.2)&(dist<11.)&((o[2]-G[...,2])/dist>.35)&sem
 rec=dict(row=i,role=q['role'],staticGeometricSamples=int(valid.sum()),knownDepthSamples=0,knownDepthAgreement=0,knownDepthMedianResidualM=None)
 if withDepth:
  depth=np.load(io.BytesIO(Z.read('depth/'+q['id']+'.npz')));dh,dw=depth['shape'];A=np.full((dh,dw),np.nan,np.float32);ix=depth['index'];good=(depth['agree']>=2)&np.isfinite(depth['depth'])&(depth['depth']>0);A.ravel()[ix[good]]=depth['depth'][good];z=map_coordinates(A,[v*dh-.5,u*dw-.5],order=0,mode='wrap');known=valid&np.isfinite(z);res=np.abs(z-dist);agree=known&(res<=np.maximum(.25,.12*dist));valid&=(~known)|agree;rec.update(knownDepthSamples=int(known.sum()),knownDepthAgreement=int(agree.sum()),knownDepthMedianResidualM=float(np.median(res[known])) if known.any()else None)
 im=np.asarray(Image.open(io.BytesIO(Z.read(b+'-rgb.webp'))).convert('RGB'),np.float32)/255;h,w=im.shape[:2];rgb=np.stack([map_coordinates(im[:,:,k],[v*h-.5,u*w-.5],order=1,mode='wrap')for k in range(3)],-1);l=rgb@np.array([.2126,.7152,.0722])
 # 10 cm local baseline removes broad exposure/lighting and selected dark bands.
 ww=gaussian_filter(valid.astype(np.float32),4,mode='nearest');smooth=gaussian_filter(l*valid,4,mode='nearest')/np.maximum(ww,1e-5);inside=valid&(ww>.9)
 hp=(l-smooth)/np.maximum(smooth,.05);hp[~inside]=np.nan;rgb[~inside]=np.nan;rec['highpassSamples']=int(inside.sum());return hp.astype(np.float32),rgb.astype(np.float32),rec
if __name__=='__main__':
 import sys
 role=sys.argv[1];assert role in ('train','holdout');rows=TRAIN if role=='train'else HOLD
 HPS=[];RGB=[];reports=[]
 for i in rows:
  hp,rgb,rec=project(i,role=='train');HPS.append(hp);RGB.append(rgb);reports.append(rec);print(rec,flush=True)
 HPS=np.stack(HPS);RGB=np.stack(RGB);counts=np.isfinite(HPS).sum(0);med=np.nanmedian(HPS,axis=0);colors=np.nanmedian(RGB,axis=0);med[counts<(3 if role=='train'else 1)]=np.nan
 np.savez_compressed(f'CP1371-ground-joint-{role}-private.npz',world=G,station=S,cross=C,highpass=HPS,median=med,counts=counts,color=np.nan_to_num(colors),rows=rows)
 Image.fromarray(np.uint8(np.nan_to_num(np.clip(med*.9+.5,0,1))*255)).transpose(Image.Transpose.TRANSPOSE).save(f'CP1371-ground-joint-{role}-highpass-private.png')
 Image.fromarray(np.uint8(np.nan_to_num(np.clip(colors,0,1))*255)).transpose(Image.Transpose.TRANSPOSE).save(f'CP1371-ground-joint-{role}-color-private.png')
 Path(f'CP1371-ground-joint-{role}-audit-private.json').write_text(json.dumps(dict(role=role,stepM=STEP,stationSpanM=float(np.ptp(S)),crossSpanM=float(np.ptp(C)),frames=reports,supported3Texels=int((counts>=3).sum()),totalTexels=counts.size,limits='Observed scene color/highpass only. Available corroborated stereo depth tested; missing depth not assumed measured. Static labels and cross-camera agreement reduce moving ghosts, no direct source image baked.'),indent=2))
