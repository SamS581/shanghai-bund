"""Conservative northern rail path from triangulated lamp shade positions.
Rail profiles remain modeled, not measured. Existing approach stays unchanged
through the overlap; the extension follows the observed camera path."""
import argparse,json
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser()
for k in ['previous','poses','lamps','out']:p.add_argument(k,type=Path)
a=p.parse_args();old=json.load(open(a.previous));poses=[q for q in json.load(open(a.poses))['poses'] if q['role']=='train'];track=np.array(sorted([q['cameraLocalM'] for q in poses],key=lambda q:q[2]));lamps=json.load(open(a.lamps));r=old['rail'];join=float(old['views'][-1]['pose']['cameraLocalM'][2]);oldx=r['xAtZMinus64']+r['dxDz']*(join+64);off=float(oldx-np.interp(join,track[:,2],track[:,0]))
nodes=[{'zM':join,'offsetM':off,'measured':False,'previousJoin':True}]
for q in lamps['fixtures']:
 x,y,z=q['centerWorldM'];off=x-np.interp(z,track[:,2],track[:,0])
 if z<join-2 and 3.5<=off<=12:
  nodes.append({'zM':float(z),'offsetM':float(off),'measured':False,'lampAnchored':True,'fitViews':q['fitViews']})
nodes.sort(key=lambda q:q['zM'])
a.out.write_text(json.dumps({'source':lamps['source'],'nodes':nodes,'limits':'Approximate rail path guided by measured lamp shade positions; preserve previous rail at the seam. No claim of surveyed fence.'},indent=2)+'\n');print('North lamp anchors',len(nodes)-1)
