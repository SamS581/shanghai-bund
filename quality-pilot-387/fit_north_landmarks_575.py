"""Manually identified static architectural landmark tracks in native training
panorama crops; no automatic repeated-window matching and no heldout input.
Triangulates recognizable 3D roof and clock features, leaving one crop out."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387')
sources={}
for folder in ['north-landmarks-575','north-landmarks-575b']:
 sources[folder]={q['key']:q for q in json.load(open(p/folder/'manifest.json'))['sources']}
zs=[-195,-175,-155,-135,-115,-95]
tracks={
 'bankChinaEastRoofSouthCorner':('north-landmarks-575b',[(502,378),(619,410),(715,427),(808,457),(911,466),(986,480)]),
 'bankChinaEastRoofNorthCorner':('north-landmarks-575b',[(629,398),(729,425),(815,443),(900,470),(991,480),(1057,489)]),
 'peaceHotelLanternTop':('north-landmarks-575b',[(297,337),(433,374),(539,390),(650,419),(757,434),(839,451)]),
 'bankChinaSouthRoofWestCorner':('north-landmarks-575b',[None,None,(695,473),(773,500),(859,510),(925,520)]),
 'bankChinaEastCenterTopWindow':('north-landmarks-575b',[(562,426),(671,447),(765,465),(852,486),(948,498),(1018,510)]),
 'peaceEastRoofSouthCorner':('north-landmarks-575b',[None,(391,455),(508,473),(627,495),(748,508),(835,520)]),
 'peaceEastRoofNorthCorner':('north-landmarks-575b',[None,(470,469),(575,484),(686.5,506),(807,520),(879.5,528)]),
 'peaceLanternBaseRoofPeak':('north-landmarks-575b',[(298,365),(432,396),(539,415),(648,440),(757,460),(840,471)]),
 'customsNorthClockCenter':('north-landmarks-575',[(608,502),(620,496),(626,488),(636.5,482),(645,469.5),(655,459.5)]),
 'pointedSouthTowerApex':('north-landmarks-575',[(323,480),(320,479),(315.5,474.5),(310.5,467),(302.5,462.5),(297,457.5)]),
 'bundCenterCrownTop':('north-landmarks-575',[(699,460),(704,455),(708,450),(714,445.5),None,None]),
}
report={}
for key,(folder,xy) in tracks.items():
 C=[];V=[];qs=[];obs=[]
 for z,uv in zip(zs,xy):
  if uv is None:continue
  q=sources[folder][f'view-{z}'];R=np.array(q['rotationWorldToCamera']);w,h=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[w,h,w,h]
  u,v=uv;d=np.array([(u+.5-cx)/fx,(v+.5-cy)/fy,1.])@R;d/=np.linalg.norm(d)
  C.append(q['cameraWorldM']);V.append(d);qs.append(q);obs.append(uv)
 C=np.array(C);V=np.array(V)
 def solve(ids):
  M=np.eye(3)-V[ids,:,None]*V[ids,None,:];return np.linalg.solve(M.sum(0),(M@C[ids,:,None]).sum(0).ravel())
 def reproj(X,q,uv):
  v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));w,h=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[w,h,w,h];return float(np.linalg.norm([fx*v[0]/v[2]+cx-uv[0]-.5,fy*v[1]/v[2]+cy-uv[1]-.5]))
 X=solve(np.arange(len(C)))
 err=[reproj(X,q,uv) for q,uv in zip(qs,obs)]
 loo=[solve(np.array([j for j in range(len(C)) if j!=i])) for i in range(len(C))]
 lerr=[reproj(x,q,uv) for x,q,uv in zip(loo,qs,obs)]
 report[key]={'worldM':X.tolist(),'medianFitPx':float(np.median(err)),'maxFitPx':float(np.max(err)),'medianLeaveOneOutPx':float(np.median(lerr)),'maxLeaveOneOutPx':float(np.max(lerr)),'maxLeaveOneOutWorldM':float(max(np.linalg.norm(x-X) for x in loo)),'fitErrorsPx':err,'looErrorsPx':lerr,'trainingPixels':xy,'sourceFolder':folder}
(p/'north-landmarks-575/landmarks-fit-private.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:{x:v for x,v in q.items() if x in ('worldM','medianFitPx','maxFitPx','medianLeaveOneOutPx','maxLeaveOneOutWorldM')} for k,q in report.items()},indent=2))
