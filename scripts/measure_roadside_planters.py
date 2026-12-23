"""Approximate 2017 roadside planter footprints from contact points.
The registered road camera datum and sidewalk height are assumptions. These
are independent single-view ray intersections, not a unique inventory or
multiview triangulation. Use only spacing and approximate placement priors.
"""
import json, math
from pathlib import Path
import numpy as np
m=json.loads(Path('data/reconstruction/kartaview-waterfront-alignment.json').read_text())['models'][0]
local=m['localAlignment']; assert local['accepted']
f,cx,cy,k=m['camera']['1']['params']
rows=np.array(json.loads(Path('data/promenade-osm.json').read_text())['rows'])
# Visible near-corner points traced at 800x600 display resolution. Not all
# contacts are visible at the image edge; omit partly cropped examples.
annotations={47:[(479,592)],48:[(400,598),(749,576)],49:[(327,594),(677,576)],50:[(220,590),(520,577)],51:[(308,562),(572,558)]}
results=[];spacing=[]
for frame,points in annotations.items():
 v=next(v for v in local['views'] if v['name']==f'2924414-{frame:03}.jpg')
 C=np.array(v['camera']); F=np.array(v['forward']); U=np.array(v['up']); R=np.cross(F,U)
 world=[]
 for a,b in points:
  xd,yd=(a*1.75-cx)/f,(cy-b*1.75)/f
  x,y=xd,yd
  for _ in range(5):
   scale=1+k*(x*x+y*y);x,y=xd/scale,yd/scale
  ray=F+x*R+y*U;P=C+(.1-C[1])/ray[1]*ray
  roadCenter=np.interp(P[2],rows[:,0],rows[:,6]); offset=P[0]-(roadCenter+4.8)
  world.append(P);results.append({'frame':frame,'displayPixel':[a,b],'nearCorner':P.tolist(),'offsetFromEstimatedRoadEdgeM':float(offset)})
 if len(world)==2:spacing.append(float(np.linalg.norm(world[1]-world[0])))
report={'license':'CC BY-SA 4.0','credit':'© Grab and KartaView Contributors','sourceSequence':2924414,'sourceYear':2017,'assumedSidewalkHeightM':.1,'observations':results,'neighborDistancesM':spacing,'medianSpacingM':float(np.median(spacing)),'medianNearCornerOffsetM':float(np.median([r['offsetFromEstimatedRoadEdgeM'] for r in results])),'model':{'startZ':163,'endZ':218,'periodM':3.4,'roadOffsetM':7.15,'widthM':1.45,'heightM':.81},'limits':'Single-view rays, ground datum and camera alignment assumed. Exact planter count/locations are not surveyed; repeated geometry and modeled chains between observed locations.'}
Path('data/reconstruction/kartaview-roadside-planters.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
