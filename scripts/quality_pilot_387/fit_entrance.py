"""Triangulate prominent curved illuminated installation using static silhouette landmarks
from seven training views only. Curved shell and light behavior remain estimated."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
P=Path('quality-pilot-387');vs=json.load(open('bench-train-383/views.json'))
# Visible top of outer left end, lower left panel edge, inner curved rim's front
# leading edge, and fixed illuminated red motif as a low-confidence reference.
# Coordinates labeled on training images; occluded/uncertain entries omitted.
marks={
 'left_outer_upper':{0:[566,465],1:[608,464],2:[648,464],3:[721,462],4:[761,464],5:[793,462],6:[820,457]},
 'left_outer_lower':{1:[608,501],2:[648,505],3:[721,508],5:[793,500],6:[819,507]},
 'inner_left_rim':{0:[610,466],1:[650,465],2:[688,465],3:[767,467],4:[806,466],5:[833,465],6:[861,464]},
 'red_motif_center':{1:[737,495],2:[772,493],3:[858,491],4:[886,491],6:[951,489]}
}
def ray(v,uv):
 C=np.array(v['cameraWorldM']);R=np.array(v['RworldToCam']);d=np.array([(uv[0]+.5-v['size']/2)/v['focal'],(uv[1]+.5-v['size']/2)/v['focal'],1.])@R;d/=np.linalg.norm(d);return C,d
def proj(v,p):
 C=np.array(v['cameraWorldM']);q=(p-C)@np.array(v['RworldToCam']).T;return q[:2]/q[2]*v['focal']+v['size']/2-.5
def fit(mark):
 A=[];b=[]
 for i,uv in mark.items():
  c,d=ray(vs[i],uv);Q=np.eye(3)-np.outer(d,d);A.append(Q);b.append(Q@c)
 x=np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0]
 def residual(p):return np.concatenate([proj(vs[i],p)-uv for i,uv in mark.items()])
 x=least_squares(residual,x,loss='soft_l1',f_scale=3).x
 return x,[float(np.linalg.norm(proj(vs[i],x)-uv)) for i,uv in mark.items()]
R={}
for k,m in marks.items():
 x,e=fit(m);loo=[float(np.linalg.norm(proj(vs[j],fit({i:v for i,v in m.items() if i!=j})[0])-m[j])) for j in m]
 R[k]={'worldM':x.tolist(),'medianPx':float(np.median(e)),'leaveOneOutMedianPx':float(np.median(loo)),'views':len(m),'marked':m}
print(json.dumps(R,indent=2));(P/'entrance-geometry.json').write_text(json.dumps({'landmarks':R,'limits':'Outer end and leading edge from real training correspondences. Curved inner rim and dynamic LED motif may move appearance with angle; do not claim complete measured geometry; only accept stable landmarks.'},indent=2))
