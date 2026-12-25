"""Correct the previously misidentified four-cylinder row: two independent
high-resolution frontal photos undeniably show six shafts, paired in the
middle. Use measured facade-window coordinates to rectify shaft axes and
widths. Estimate diameter/depth, not a claim of a full 3D triangulation."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838'
a=json.load(open(d/'atlas-838-report.json'))
# Center observations just under the capitals and approximate visible shaft
# width at one mid-height scanline. Frontal 2025 and independent 2021 images.
obs=[
 {'sourceIndex':0,'axes':[[557,516],[646,507],[679,506],[769,501],[802,500],[895,496]],'widths':[[539,557,634],[628,650,634],[660,680,634],[756,777,634],[788,809,634],[884,909,634]]},
 {'sourceIndex':1,'axes':[[649,516],[708,516],[722,516],[780,516],[796,516],[850,516]],'widths':[[645,656,600],[703,714,600],[718,729,600],[775,786,600],[790,801,600],[845,856,600]]}
]
def mapxy(H,P):
 q=np.c_[P,np.ones(len(P))]@np.linalg.inv(H).T;return q[:,:2]/q[:,2:]
for r in obs:
 H=np.array(a['sources'][r['sourceIndex']]['homography']);X=mapxy(H,r['axes']);r['alongM']=X[:,0].tolist()
 widths=[]
 for left,right,y in r['widths']: widths.append(abs(np.diff(mapxy(H,[[left,y],[right,y]])[:,0])[0]))
 r['shaftDiametersM']=widths
A=np.array([r['alongM'] for r in obs]);centered=A-A.mean(1,keepdims=True);sym=(centered[:,:3]*-1+centered[:,::-1][:,:3])*.5;half=np.median(sym,axis=0);centers=np.r_[-half,half[::-1]];diam=float(np.median([v for x in obs for v in x['shaftDiametersM']]))
rep={'sourceObservations':obs,'sixShaftCentersAlongM':centers.tolist(),'approximateDiameterM':diam,'pairSeparationM':[float(centers[2]-centers[1]),float(centers[4]-centers[3])],'crossSourceMedianCenteredDisagreementM':float(np.median(abs(centered[0]-centered[1]))),'limits':'Six shafts and paired spacing directly visible in two independent frontal photos. Approximate positions derived from measured neighboring window plane and symmetry; depth of shaft axis from older model preserved; width approximate, not a true six-shaft 3D triangulation.'}
assert np.diff(centers).min()>diam*.95,rep
(d/'six-shaft-842-report.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
