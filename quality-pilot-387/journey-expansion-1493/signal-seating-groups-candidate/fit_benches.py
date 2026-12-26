from pathlib import Path
import sys,json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
TAR=json.load(open(O/'bench-targets-private.json'));BF=1400
def proj(k,i,p):return projection(C[i],np.array(p),np.array(TAR[k]['target']),BF)
def points(p):
 # common orientation measured prior bench: long arm toward landward -t, short toward +s.
 s,t,Y,L,SS,wl,ws,ang=p;d=np.array([np.sin(ang),-np.cos(ang)]);e=np.array([np.cos(ang),np.sin(ang)]);a0=np.array([s,t])
 def q(x):zz=xz(x);return np.array([zz[0],Y,zz[1]])
 return np.array([q(a0),q(a0+d*L),q(a0+e*SS),q(a0+d*ws+e*wl),q(a0+e*SS+d*ws),q(a0+d*L+e*wl)])
# Manual distinct seat corners. For heavily occupied benches, avoid guessing hidden points; mark partial visible endpoints only.
# names 0 outer elbow riverward,1 outer long-arm end landward,2 outer short arm tip,3 inner elbow,4 inner short tip,5 inner long tip.
obs={
'BC':{
0:{61:[504,384],62:[515,385],63:[536,399],64:[568,396],65:[571,393],66:[574,380],68:[544,375],69:[550,370]},
1:{63:[519,337],64:[475,341],65:[470,331],66:[479,323],68:[462,350],69:[465,349]},
2:{61:[572,381],62:[586,381],63:[636,394],64:[642,389],65:[648,382],66:[641,371],68:[614,366],69:[614,363]},
},
'CD':{
0:{63:[568,391],64:[579,381],65:[582,378],66:[590,370]},
1:{63:[488,311],64:[457,334],65:[461,337],66:[472,331]}, # visible rear end mostly blocked, weak
2:{63:[622,380],64:[622,375],65:[632,362],66:[636,357]},
},
'DE':{
0:{57:[506,377],58:[511,382],59:[520,376],61:[554,379],62:[575,381],63:[588,382],65:[582,373]},
1:{57:[530,309],58:[534,310],59:[499,306],61:[487,327],62:[482,334],63:[469,343],65:[469,344]},
2:{57:[563,377],58:[566,381],59:[572,373],61:[606,375],62:[622,372],63:[645,374],65:[628,365]},
},
'EF':{
0:{58:[524,380],59:[541,376],60:[552,374],61:[562,370],62:[578,368],63:[602,366],65:[596,365]},
1:{58:[501,329],59:[498,334],60:[496,334],61:[492,332],62:[491,333],63:[489,342],65:[479,349]},
2:{58:[583,374],59:[593,369],60:[614,366],61:[627,362],62:[638,356],63:[649,355],65:[625,354]},
3:{59:[542,355],60:[552,352],61:[562,350],62:[574,345],63:[582,346]},
4:{58:[581,358],59:[590,355],60:[612,352],61:[625,349],62:[636,345],63:[646,344]},
5:{58:[552,329],59:[555,334],60:[553,333],61:[549,331],62:[544,331],63:[540,334]}
}}
# Fit each instance from actual image points, measured prior dimensions only bounds and soft prior for occluded lengths.
# Position/Y free first, compare candidate grade; foot support under selected grade physically inferred separately.
init={'BC':12.8,'CD':18.8,'DE':24.8,'EF':30.8}
reports={}
for k,oo in obs.items():
 start=init[k];p0=[start,-2.5,float(grade(np.array([start,-4])))+.45,3.51,1.22,.42,.65,0]
 def err(p):
  q=points(p);e=[]
  for j,obs0 in oo.items():
   for i,xy in obs0.items():
    # Mostly occupied benches CD/DE far endpoints estimated; weaker influence.
    w=.72 if k in ('CD','DE')and j==1 else 1.
    e.extend((proj(k,i,q[j])-xy)*w)
  # bounded soft structural priors from the observed neighboring bench; not hard clone
  e.extend([(p[3]-3.516)*3,(p[4]-1.196)*3,(p[5]-.419)*5,(p[6]-.648)*5,p[7]*30])
  return e
 l=[start-2,-3.3,-6.3,2.65,.72,.26,.40,-.14];h=[start+2.5,-1.9,-5.15,3.98,1.75,.80,.90,.14]
 p=least_squares(err,p0,bounds=(l,h),loss='soft_l1',f_scale=3).x;q=points(p)
 rr={j:{i:float(np.linalg.norm(proj(k,i,q[j])-xy))for i,xy in o.items()}for j,o in oo.items()}
 med=float(np.median([v for a1 in rr.values()for v in a1.values()]));pfoot=np.array([p[0],p[1]-.5]);dy=float(p[2]-grade(pfoot))
 out={'paramsS_T_SeatY_LongLength_ShortLength_LongWidth_ShortWidth_Angle':p.tolist(),'cornerXYZ':q.tolist(),'observationsCount':sum(len(o)for o in oo.values()),'medianPx':med,'residuals':rr,'seatHeightAboveSelectedGradeM':dy,'note':'Visible endpoints source fit. Occupied corner shape approximated using prior same observed L form; physical fallback, no people copied.'}
 reports[k]=out;print(k,p,med,dy,flush=True)
 for i in TAR[k]['views']:
  im=Image.open(O/f'bench-{k}-{i}-source-private.jpg');dr=ImageDraw.Draw(im);pts=proj(k,i,q)
  seq=[0,1,5,3,4,2,0];dr.line([tuple(pts[j])for j in seq],fill='lime',width=2)
  for j,(x,y)in enumerate(pts):dr.ellipse((x-3,y-3,x+3,y+3),outline='yellow',width=2);dr.text((x+5,y),str(j),fill='yellow')
  im.save(O/f'bench-{k}-{i}-fit-private.jpg')
(O/'bench-fits-public.json').write_text(json.dumps(reports,indent=2))
(O/'bench-observations-private.json').write_text(json.dumps(obs,indent=2))
