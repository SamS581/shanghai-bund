"""Fit bounded vertical front and side surfaces from independently
triangulated red-brick frontage landmarks. The footprint depth and roof
profile outside these surfaces are not measured. Only training data is used."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-west-red-landmark-fit-private.json'))
def pt(k):
    assert D[k]['selected']
    return np.array(D[k]['world'])
A=pt('front_left_eave');B=pt('front_right_eave');C=pt('side_left_eave');LB=pt('front_left_stone_band');RB=pt('front_right_stone_band');RL=pt('front_right_lower_edge')
out=[]
for name,pts,ends in [('front',np.array([A,B,LB,RB,RL]),[A,B]),('side',np.array([A,C]),[C,A])]:
    o=pts[:,:2].mean(0);_,_,v=np.linalg.svd(pts[:,:2]-o,full_matrices=False);t=v[0];norm=np.array([-t[1],t[0]])
    along=sorted(float((x[:2]-o)@t) for x in ends);z0=float(RL[2]);z1=float(np.mean([x[2] for x in ends]));res=np.abs((pts[:,:2]-o)@norm)
    out.append(dict(name=name,center=o.tolist(),tangent=t.tolist(),normal=norm.tolist(),along=along,height=[z0,z1],points=len(pts),medianResidualM=float(np.median(res)),limits='Vertical physical surface inferred between independent triangulated landmarks. Side lower extent copied from front base; roof not included.'))
    print(name,'width',along[1]-along[0],'height',z1-z0,'median residual',np.median(res),flush=True)
(R/'original-corridor-west-red-surfaces-private.json').write_text(json.dumps(out,indent=2))
