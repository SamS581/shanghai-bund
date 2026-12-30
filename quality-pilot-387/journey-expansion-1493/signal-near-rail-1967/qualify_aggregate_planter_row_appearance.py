"""NEW aggregate low planted-row visible occupancy, NOT exact individual shrub
reconstruction. Preserve CP1373 individual gate failure. Inferred representative
foliage may only use measured source-supported intervals after actual native
no-duplicate/grounded planter audit. Never fill unobserved gaps."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=np.load('CP1373-planter-train-depth-voxels-private.npz');L=D['local'];W=D['world'];frames=D['frames'];RAW=D['rawWorld'];RL=D['rawLocal'];RR=D['rawRows'];prior=json.load(open('CP1373-planter-source-clusters-held-private.json'));assert not prior['passSource']
Q=dict(stationFirstM=259,stationLastM=274,stationCellM=1.,crossBeyondDeckMinM=3.,crossBeyondDeckMaxM=5.,visibleHeightMinM=.5,visibleHeightMaxM=1.8,minTwoFrameVoxelsPerCell=20,minThreeFrameVoxelsPerCell=5,minHeldVisibleVoxelsPerCell=20,minHeldVegetationPrecision=.90,minIndependentWholeHeldPerCell=2,maxHeldDistanceM=21.,minimumQualifiedCells=7,minimumContinuousRunCells=2,minimumSeparateRuns=2,minAggregateHeldCellCoverage=.50,minAggregateHeldPrecision=.90,minAggregateHeldWholeViews=2,explicitExistingBedNativeSupportRequired=True,explicitNoDuplicateNativeDepthRequired=True,geometryIsInferredRepresentativeNotExactIndividual=True)
good=(L[:,1]>=Q['crossBeyondDeckMinM'])&(L[:,1]<=Q['crossBeyondDeckMaxM'])&(L[:,2]>=Q['visibleHeightMinM'])&(L[:,2]<=Q['visibleHeightMaxM'])
cells=[]
for i in range(Q['stationFirstM'],Q['stationLastM']):
 mask=good&(L[:,0]>=i)&(L[:,0]<i+1);idx=np.where(mask)[0];p=L[idx];n=len(idx);three=int((frames[idx]>=3).sum());ok=n>=Q['minTwoFrameVoxelsPerCell']and three>=Q['minThreeFrameVoxelsPerCell']
 cells.append(dict(stationCell=i,measuredVoxels=n,threeFrameVoxels=three,sourceVoxelIndices=idx.tolist(),localObservedBounds05_95=np.quantile(p,[.05,.95],axis=0).tolist()if n else None,trainQualified=bool(ok)))
F=dict(rules=Q,trainCells=cells,heldRows=[79,85,92,95,99],priorIndividualGateRemainsRejected=True,limits='Aggregate measured visible occupancy in fixed 1m registered intervals; no exact shrubs, physical complete surface, hidden base or unobserved interstitial fill.')
Path('CP1375-planter-aggregate-row-frozen-private.json').write_text(json.dumps(F,indent=2))
# Independent whole held source labels. Cell qualification and aggregate
# coverage were prescribed before held extraction; no threshold changes.
for c in cells:
 if not c['trainQualified']:continue
 p=W[c['sourceVoxelIndices']];obs=[]
 for i in F['heldRows']:
  q=P[i];assert q['role']=='holdout';o=B@np.asarray(q['cameraLocalM']);dv=p-o;dist=np.linalg.norm(dv,axis=-1);ray=dv@B@np.asarray(q['rotationCameraToWorld']);ray/=dist[:,None];u=(np.arctan2(-ray[:,0],ray[:,2])/(2*np.pi)+.5)%1;v=.5-np.arcsin(np.clip(ray[:,1],-1,1))/np.pi
  lab=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{q['id']}-labels.png"))));h,w=lab.shape;sem=map_coordinates(lab,[v*h-.5,u*w-.5],order=0,mode='wrap');vis=(dist<=Q['maxHeldDistanceM'])&(sem!=255);n=int(vis.sum());veg=int(np.sum(vis&(sem==8)));prec=veg/n if n else None;obs.append(dict(row=i,visibleVoxels=n,vegetationVoxels=veg,semanticPrecision=prec,passHeld=bool(n>=Q['minHeldVisibleVoxelsPerCell']and prec>=Q['minHeldVegetationPrecision'])))
 c['held']=obs;c['heldQualified']=sum(q['passHeld']for q in obs)>=Q['minIndependentWholeHeldPerCell']
selected=[c for c in cells if c.get('heldQualified')];ids=[c['stationCell']for c in selected];runs=np.split(np.array(ids),np.where(np.diff(ids)>1)[0]+1)if ids else []
aggregate=[]
for i in F['heldRows']:
 x=[q for c in selected for q in c['held']if q['row']==i];vis=sum(q['visibleVoxels']for q in x);veg=sum(q['vegetationVoxels']for q in x);coverage=sum(q['passHeld']for q in x)/max(1,len(selected));prec=veg/vis if vis else None
 aggregate.append(dict(row=i,aggregateVisibleVoxels=vis,vegetationVoxels=veg,cellCoverage=coverage,semanticPrecision=prec,passAggregate=bool(coverage>=Q['minAggregateHeldCellCoverage']and prec>=Q['minAggregateHeldPrecision'])))
ok=bool(len(selected)>=Q['minimumQualifiedCells']and sum(len(x)>=Q['minimumContinuousRunCells']for x in runs)>=Q['minimumSeparateRuns']and sum(x['passAggregate']for x in aggregate)>=Q['minAggregateHeldWholeViews'])
# Small source appearance palette from only measured cross-supported original
# training samples in qualified station cells; never physical albedo inference.
palette=[];sel=set(ids)
for i in np.unique(RR):
 q=P[int(i)];keep=np.isin(np.floor(RL[:,0]).astype(int),list(sel))&(RR==i)&(RL[:,1]>=3)&(RL[:,1]<=5)&(RL[:,2]>=.5)&(RL[:,2]<=1.8)
 p=RAW[keep]
 if not len(p):continue
 o=B@np.asarray(q['cameraLocalM']);d=p-o;dist=np.linalg.norm(d,axis=-1);ray=d@B@np.asarray(q['rotationCameraToWorld']);ray/=dist[:,None];u=(np.arctan2(-ray[:,0],ray[:,2])/(2*np.pi)+.5)%1;v=.5-np.arcsin(np.clip(ray[:,1],-1,1))/np.pi
 rgb=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{q['id']}-rgb.webp"))).convert('RGB'),np.float32)/255;h,w=rgb.shape[:2];a=np.stack([map_coordinates(rgb[:,:,j],[v*h-.5,u*w-.5],order=1,mode='wrap')for j in range(3)],-1);palette.extend(a.tolist())
out=dict(rules=Q,cells=cells,qualifiedStationCells=ids,continuousRuns=[x.tolist()for x in runs],selectedMeasuredVoxels=sum(c['measuredVoxels']for c in selected),aggregateHeld=aggregate,passAggregateSource=ok,sourcePaletteAppearanceRGBQuantiles=np.quantile(np.asarray(palette),[.1,.5,.9],axis=0).tolist()if palette else None,sourcePaletteSamples=len(palette),limits='Source-derived visible occupancy only, qualified intervals not full geometry. Representative low clipped foliage appearance would be inferred, only missing native visible cells with existing physically grounded planter support, no exact species or unobserved gap fill. Palette encoded source dusk appearance, not albedo/lighting calibration.')
Path('CP1375-planter-aggregate-row-held-private.json').write_text(json.dumps(out,indent=2));print('qualified',ids,'runs',[x.tolist()for x in runs],'voxels',out['selectedMeasuredVoxels']);print('aggregate',aggregate,'PASS',ok)
