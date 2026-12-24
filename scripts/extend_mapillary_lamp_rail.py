"""Extend existing provisional rail from actual fitted lamp centers.
The railway/fence itself is not inferred to be a measured surface."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for k in ['previous','poses','lamps','out']:p.add_argument(k,type=Path)
a=p.parse_args();prev=json.load(open(a.previous));poses=[q for q in json.load(open(a.poses))['poses'] if q['role']=='train'];track=np.array(sorted([q['cameraLocalM'] for q in poses],key=lambda q:q[2]));lamps=json.load(open(a.lamps));nodes=prev['nodes'][:];last=nodes[-1]['zM'];new=[]
for q in sorted(lamps['fixtures'],key=lambda q:q['centerWorldM'][2]):
 x,y,z=q['centerWorldM'];off=x-np.interp(z,track[:,2],track[:,0])
 if z<=last+1 or not 3.5<=off<=10.5:continue
 new.append({'zM':z,'offsetM':float(off),'measured':False,'lampAnchored':True,'lampFitViews':q.get('trainingViews',q.get('trainingObservationCount',None))})
nodes+=new
r={**prev,'nodes':nodes,'newLampAnchorCount':len(new),'limits':'Prior rail retained; new approximate path parallel to camera track, guided by validated lamp shades where available. Neither rail nor exact plinth geometry are surveyed.'}
a.out.write_text(json.dumps(r,indent=2)+'\n');print('new lamp anchors',len(new))
