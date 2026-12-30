"""Freeze exact aggregate source probe points and independently held visible rays;
ground probes choose observed points only, no invented root or geometry."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=np.load('CP1373-planter-train-depth-voxels-private.npz');W=D['world'];F=json.load(open('CP1375-planter-aggregate-row-held-private.json'));assert F['passAggregateSource'];selected=[q for q in F['cells']if q.get('heldQualified')];rows=[q['row']for q in F['aggregateHeld']if q['passAggregate']];assert len(rows)>=2 and len(selected)==11
cameras={};mask={}
for i in rows:
 q=P[i];o=B@np.asarray(q['cameraLocalM']);dv=W-o;dist=np.linalg.norm(dv,axis=-1);d=dv@B@np.asarray(q['rotationCameraToWorld']);d/=dist[:,None];u=(np.arctan2(-d[:,0],d[:,2])/(2*np.pi)+.5)%1;v=.5-np.arcsin(np.clip(d[:,1],-1,1))/np.pi;lab=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{q['id']}-labels.png"))));h,w=lab.shape;sem=map_coordinates(lab,[v*h-.5,u*w-.5],order=0,mode='wrap');mask[i]=(dist<=F['rules']['maxHeldDistanceM'])&(sem==8);cameras[str(i)]=o.tolist()
cells=[]
for q in selected:
 ids=q['sourceVoxelIndices'];p=W[ids];lo,hi=np.quantile(p[:,:2],[.15,.85],axis=0);xy=np.array([[x,y]for x in np.linspace(lo[0],hi[0],3)for y in np.linspace(lo[1],hi[1],3)]);ground=[]
 for t in xy:
  k=int(np.argmin(np.linalg.norm(p[:,:2]-t,axis=1)));a=int(ids[k])
  if a not in ground:ground.append(a)
 records=[dict(index=i,point=W[i].tolist(),heldVisible=[row for row in rows if mask[row][i]])for i in ids]
 cells.append(dict(stationCell=q['stationCell'],points=records,groundProbeIndices=ground))
Q=dict(nativeSameDepthToleranceM=.35,minVisibleSourceRaysBoth=15,minBothHeldMissingFraction=.30,minGroundSupportFraction=.90,minGroundClearanceBelowObservedM=.20,maxGroundClearanceBelowObservedM=1.80,nonvegetationGroundRequiresRecognizedPlantingOrLandwardBed=True,preserveNearerOccluders=True,neverFillUnobservedStationCells=True)
out=dict(cameras=cameras,cells=cells,rules=Q,sourceVoxelCount=sum(len(c['points'])for c in cells),groundProbeCount=sum(len(c['groundProbeIndices'])for c in cells),limits='Exact source points and selected independent held semantic-visible probes. Native geometry ray first-hit approximation does not evaluate alpha/transmission; conservatively count existing visible vegetation and nearer geometry as no-add. Ground modeled support, not surveyed root.')
Path('CP1375-planter-native-probes-private.json').write_text(json.dumps(out,indent=2));print(out['sourceVoxelCount'],out['groundProbeCount'],rows)
