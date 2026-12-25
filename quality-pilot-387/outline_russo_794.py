"""Measured façade-plane outline and cornice/window header heights from
multiple independently calibrated training sources; front projection
depth on protruding trim approximate."""
from pathlib import Path
import numpy as np,json
p=Path('quality-pilot-387');d=p/'russo-front-792';m=json.load(open(d/'window-axes-792-private.json'));M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'white-facade-front-707/manifest.json'))['sources']};C=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
# Actual visible front face vertical boundaries, cornice line, upper window
# and lower opening lintel. Edge offsets approximate for projecting trim.
obs={
 'leftEdge':{15:[949,785],40:[924,802],60:[887,795]},
 'rightEdge':{40:[1288,801],60:[1153,817]},
 'corniceTop':{15:[1190,742],40:[1118,764],60:[1033,775]},
 'corniceBottom':{15:[1190,756],40:[1118,781],60:[1033,792]},
 'friezeBottom':{15:[1190,784],40:[1118,802],60:[1033,806]},
 'upperWindowTopOuter':{15:[1012,800],40:[982,814],60:[934,813]},
 'upperWindowTopInner':{15:[1190,791],40:[1118,807],60:[1033,807]},
 'upperWindowBottomOuter':{15:[1012,852],40:[982,852],60:[934,854]},
 'upperWindowBottomInner':{15:[1285,850],40:[1185,852],60:[1082,853]},
 'lowerOpeningTopOuter':{40:[982,888],60:[934,885]}
}
def intersect(k,u):
 q=M[k];K=q['intrinsicsNormalized'];ray=np.r_[(np.array(u)/np.array(q['imageSize'])-K[2:])/K[:2],1.]@np.array(q['rotationWorldToCamera']);X=np.array(q['cameraWorldM']);t=np.dot(C-X[[0,2]],E)/np.dot(ray[[0,2]],E);P=X+t*ray;return [float((P[[0,2]]-C)@N),float(P[1])]
fits={k:{'observedAlongHeightM':[intersect(j,u) for j,u in vs.items()]} for k,vs in obs.items()}
for k,q in fits.items():q['medianAlongHeightM']=np.median(q['observedAlongHeightM'],axis=0).tolist();q['rangeM']=np.ptp(q['observedAlongHeightM'],axis=0).tolist()
rep={'fit':fits,'limits':'Ray-plane locations for visible front outline and approximate trim levels. Protrusions/occlusion and landmark marking uncertainty remain, actual lower openings partly obscured.'};(d/'outline-794-private.json').write_text(json.dumps(rep,indent=2));print({k:v['medianAlongHeightM'] for k,v in fits.items()})
