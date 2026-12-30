"""Source-only low planter individual candidate envelopes from 3D measured points.
No synthetic ellipsoid/tree/ground base. Frozen train peak neighborhoods and
whole held semantic direction validation. Native identity/ground gate later."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,gaussian_filter1d,map_coordinates
from scipy.signal import find_peaks
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=np.load('CP1373-planter-train-depth-voxels-private.npz');L=D['local'];W=D['world'];frames=D['frames'];rawL=D['rawLocal'];rawRows=D['rawRows'];g=(L[:,1]>3)&(L[:,2]>.50)&(L[:,2]<1.8)
bins=np.arange(257,285.1,.15);hist=np.histogram(L[g,0],bins,weights=frames[g])[0];a=gaussian_filter1d(hist.astype(float),.9);peak=find_peaks(a,distance=5,prominence=5)[0];peaks=(bins[peak]+bins[peak+1])/2
# Predeclared individual local scope: no merged >1.5m cluster, no source base.
rules=dict(minVoxels=40,minThreeFrameVoxels=8,minTrainRawViews=4,halfStationWindowM=.65,minStationSpanM=.45,maxStationSpanM=1.3,minCrossSpanM=.35,minHeightSpanM=.20,minimumHeldViews=3,minHeldVisibleVoxels=25,minHeldVegetationPrecision=.90,maxHeldCameraDistanceM=21,minimumSourceClusters=2)
clusters=[]
for c0 in peaks:
 mask=g&(abs(L[:,0]-c0)<=rules['halfStationWindowM']);idx=np.where(mask)[0];q=L[idx];ww=W[idx];raw=(abs(rawL[:,0]-c0)<=rules['halfStationWindowM'])&(rawL[:,1]>3)&(rawL[:,2]>.5)&(rawL[:,2]<1.8)
 if len(q):
  lo,hi=np.quantile(q,[.05,.95],axis=0);span=hi-lo;support=int((frames[idx]>=3).sum());rawFrames=len(set(rawRows[raw].tolist()));ok=bool(len(q)>=rules['minVoxels']and support>=rules['minThreeFrameVoxels']and rawFrames>=rules['minTrainRawViews']and rules['minStationSpanM']<=span[0]<=rules['maxStationSpanM']and span[1]>=rules['minCrossSpanM']and span[2]>=rules['minHeightSpanM'])
 else:lo=hi=span=np.zeros(3);support=rawFrames=0;ok=False
 clusters.append(dict(index=len(clusters),stationPeak=float(c0),sourceVoxels=len(idx),threeFrameVoxels=support,rawTrainingViews=rawFrames,localBounds05_95=[lo.tolist(),hi.tolist()],localSpanM=span.tolist(),visibleSourceCenterWorld=np.median(ww,axis=0).tolist()if len(q)else None,sourceVoxelIndices=idx.tolist(),trainQualified=ok))
# Frozen train evidence saved before accessing held.
F=dict(rules=rules,trainClusters=clusters,limits='Measured visible source cluster extent only. Voxel points do not prove exact full shrub volume, base, ground, root, plant type, or plant density.')
Path('CP1373-planter-source-clusters-frozen-private.json').write_text(json.dumps(F,indent=2));print('train',[(q['index'],round(q['stationPeak'],2),q['sourceVoxels'],q['threeFrameVoxels'],q['trainQualified'])for q in clusters])
HOLD=[79,85,92,95,99];assert all(P[i]['role']=='holdout'for i in HOLD)
held=[]
for q in clusters:
 if not q['trainQualified']:continue
 p=W[q['sourceVoxelIndices']];obs=[]
 for i in HOLD:
  t=P[i];o=B@np.asarray(t['cameraLocalM']);dv=p-o;dist=np.linalg.norm(dv,axis=-1);r=dv@B@np.asarray(t['rotationCameraToWorld']);r/=dist[:,None];u=(np.arctan2(-r[:,0],r[:,2])/(2*np.pi)+.5)%1;v=.5-np.arcsin(np.clip(r[:,1],-1,1))/np.pi
  lab=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{t['id']}-labels.png"))));h,w=lab.shape;sem=map_coordinates(lab,[v*h-.5,u*w-.5],order=0,mode='wrap');visible=(dist<=rules['maxHeldCameraDistanceM'])&(sem!=255);n=int(visible.sum());veg=int(np.sum(visible&(sem==8)));precision=veg/n if n else None
  obs.append(dict(row=i,visibleVoxels=n,vegetationVoxels=veg,semanticPrecision=precision,passHeld=bool(n>=rules['minHeldVisibleVoxels']and precision>=rules['minHeldVegetationPrecision'])))
 qpass=sum(x['passHeld']for x in obs)>=rules['minimumHeldViews'];held.append(dict(index=q['index'],stationPeak=q['stationPeak'],obs=obs,passHeld=qpass))
out=dict(held=held,qualifiedSourceClusters=[x['index']for x in held if x['passHeld']],passSource=sum(x['passHeld']for x in held)>=rules['minimumSourceClusters'],limits='Whole holdout semantic projection of measured visible source voxels, not proof of physical rooting, object ownership, or independent silhouette completion. Native no-duplicate and planting-bed support still required.')
Path('CP1373-planter-source-clusters-held-private.json').write_text(json.dumps(out,indent=2));print('held',[(x['index'],[(z['row'],z['visibleVoxels'],round(z['semanticPrecision'],3)if z['semanticPrecision'] is not None else None,z['passHeld'])for z in x['obs']],x['passHeld'])for x in held]);print('SOURCE GATE',out['passSource'],out['qualifiedSourceClusters'])
