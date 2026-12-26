# Training-only perspective landmark triangulation; initial picks.
from pathlib import Path
import importlib.util,numpy as np,json
O=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('viewcrop',O/'crop_views.py');view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
C=view.C;W,H,F=view.W,view.H,view.F
# source crops exact manual 1050x650
tracks={
'asia_front_south_cornice':[(32,245,194),(34,258,194),(38,285,195),(40,302,195),(44,331,200),(48,365,208),(50,379,215)],
'asia_front_north_cornice':[(38,694,201),(40,701,210),(44,699,224),(48,697,239),(50,681,244),(56,664,251)],
'asia_front_left_window':[(32,295,221),(34,314,220),(38,342,215),(40,358,219),(44,391,225),(48,434,234),(50,443,239)],
'asia_front_left_arch':[(32,401,300),(34,418,307),(38,447,312),(40,460,312),(44,485,316),(48,522,312),(50,522,321)],
'asia_front_middle_arch':[(34,475,307),(38,503,310),(40,518,314),(44,535,318),(48,563,319),(50,558,322)],
'asia_front_right_arch':[(38,558,311),(40,574,318),(44,582,323),(48,594,324),(50,594,325)],
'asia_south_side_rear_cornice':[(44,292,219),(48,320,233),(50,314,239),(56,319,262),(60,331,260),(64,338,263)],
'asia_south_pavilion_upper':[(34,268,151),(38,297,151),(40,314,152),(44,344,157),(48,380,172),(50,394,182)],
'club_south_tower_dome':[(38,751,197),(40,749,207),(44,735,222),(48,715,232),(50,702,241),(56,683,258),(60,679,270),(64,666,276)],
}
def fit(obs):
 ds=[];cs=[]
 for i,x,y in obs:
  f,r,u=view.basis(C[i]);v=view.unit(f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u);ds.append(np.eye(3)-np.outer(v,v));cs.append(C[i])
 A=np.array(ds);q=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,cs))
 return q,[float(np.linalg.norm(view.project(C[i],q)-[x,y]))for i,x,y in obs]
res={}
for n,t in tracks.items():
 q,e=fit(t); print(n, q.round(3), np.round(e,1));res[n]={'xyz':q.tolist(),'errorsPx':e,'medianPx':float(np.median(e)),'n':len(t)}
(O/'manual-tracks-private.json').write_text(json.dumps({'tracks':tracks,'fits':res},indent=2))
