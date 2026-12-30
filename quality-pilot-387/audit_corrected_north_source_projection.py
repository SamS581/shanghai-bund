"""CP1319 geographic sign correction source-only proof. No renderer."""
import json,numpy as np
from pathlib import Path
from osgeo import ogr
from scipy.spatial import cKDTree
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load((P/'north-ground-source-candidate-corrected-private.json').open())
OLD=json.load((P/'north-ground-source-candidate-private.json').open())
assert OLD['vertices']==D['vertices'] and OLD['faces']==D['faces'] and OLD['region_wkt']==D['region_wkt']
assert D['report']['old_bank_transform_samples']==2584 and D['report']['old_bank_transform_max_m']<1e-5
V=np.array(D['vertices']);F=D['faces'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
views=[]
for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()):
 if q['row'] not in [72,85,95]:continue
 O=B@np.asarray(q['cameraLocalM']);A=np.array(q['cameraFrame']);z=(V-O)@B@A.T;pix=np.array(q['principal'])+q['focalPx']*z[:,:2]/z[:,2:];n=0;area=0
 for f in F:
  a=pix[f]
  if (z[f,2]<=0).any() or min(a[:,0])>1100 or max(a[:,0])<0 or min(a[:,1])>700 or max(a[:,1])<0:continue
  aa=abs(float(np.sum(a[:,0]*np.roll(a[:,1],-1)-np.roll(a[:,0],-1)*a[:,1])))*.5*(.8**2)
  if aa>=.02:n+=1;area+=aa
 views.append(dict(row=q['row'],projectedFaces=n,projectedAreaUpperBoundPixels=area))
region=ogr.CreateGeometryFromWkt(D['region_wkt']);tree=cKDTree(V[:,:2])
C=json.load((R/'original-corridor-middle-pudong-train-cameras-private.json').open());T=json.load((R/'original-corridor-middle-pudong-tracks-private.json').open())
q=next(c for c in C if c['row']==83);O=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);W=np.array([t['world'] for t in T]);z=(W-O)@B@A.T;p=np.asarray(q['principal'])+q['focalPx']*z[:,:2]/z[:,2:];sel=(z[:,2]>0)&(p[:,0]>0)&(p[:,0]<445)&(p[:,1]>200)&(p[:,1]<388)&(W[:,2]>10)
in_land=[];ds=[]
for w in W[sel]:
 pt=ogr.Geometry(ogr.wkbPoint);pt.AddPoint_2D(float(w[0]),float(w[1]));in_land.append(region.Contains(pt));ds.append(tree.query(w[:2])[0])
rec=dict(legacyMapCoordinates='south-positive y; native=(x,-legacy_y,z)',newSourceCoordinates='north-positive y; native=(x,y,z), no second reflection',sourceGeometryIdentical=True,oldCrossings=D['report']['old_bank_transform_samples'],oldCrossingMaxM=D['report']['old_bank_transform_max_m'],views=views,anchorAboveGroundTrackCount=int(sel.sum()),trainingAnchorTracksInCorrectLand=int(sum(in_land)),trainingAnchorTracksWithin30MGround=int(sum(x<30 for x in ds)),limits='CP1318 wrongly reflected new north-positive ground, so its rejection pertains to that wrong placement. These calibrated analytic projection/track-map support checks do not measure true terrain or reveal native occlusion. No actual render or selection.')
(P/'north-ground-cp1319-corrected-projection-report.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec,indent=2))
