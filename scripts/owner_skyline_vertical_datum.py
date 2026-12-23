"""Approximate vertical registration of photographed skyline surfaces.
Known bank waterline and Shanghai Tower tip establish a height transform.
Source depth values and cross-supported statistics remain unchanged."""
import json
from pathlib import Path
import numpy as np
p=Path('data/reconstruction/owner-skyline-layers.json');m=json.loads(p.read_text());cal=json.load(open('data/reconstruction/owner-skyline-refined.json'))['views']
marks=[(400,405),(400,415),(400,435),(400,421),(400,425)]
tower=np.array([1446.49533333,462.26766667])
for i,v in enumerate(m['views']):
 R=np.array(v['worldToCamera']);K=np.array(v['K']);C=np.array(v['cameraLocalM']);x,y=marks[i]
 ray=np.array([x*.8,y*.8,1.])@np.linalg.inv(K).T@R;bankSlope=ray[1]/np.linalg.norm(ray[[0,2]])
 # The central bank is about 800 m from the promenade; tie its ray to
 # about 0 m nominal datum, with the camera still above the water.
 correction=bankSlope+C[1]/800
 c=cal[i];q=(np.array(c['calibrationPoints'][2])-[400,300])/c['focalPixels'];z=q.copy()
 for _ in range(8):z=q/(1+c['radial']*np.dot(z,z))
 ray=np.r_[z,1.]@R;dist=np.linalg.norm(tower-C[[0,2]]);height=C[1]+dist*(ray[1]/np.linalg.norm(ray[[0,2]])-correction)
 scale=(632-C[1])/(height-C[1]);scale=float(np.clip(scale,.93,1.12))
 v['verticalRegistration']={'waterlinePixel800':[x,y],'nominalBankDistanceM':800,'slopeCorrection':float(correction),'heightScale':scale,'uncorrectedBankHeightAt800M':float(C[1]+800*bankSlope),'correctedTowerTipHeightM':float(C[1]+(height-C[1])*scale),'limits':'Approximate horizon/waterline mark and map tower height. Not new stereo measurements; original depth remains intact.'}
 print(i,v['verticalRegistration'])
p.write_text(json.dumps(m,indent=2)+'\n')
