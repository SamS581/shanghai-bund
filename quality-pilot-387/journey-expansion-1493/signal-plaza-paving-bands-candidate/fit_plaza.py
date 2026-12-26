from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;J=O.parent
A=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
G=json.load(open(J/'signal-local-grade-candidate/grade-tracks-private.json')); gp=json.load(open(J/'signal-local-grade-candidate/local-grade-geometry-v1-public.json'))
W,H=1080,720
BT=np.array([191,-5.5,546.8]);BF=850;PT=np.array([176,-5.1,518.2]);PF=1100
def unit(v):return v/np.linalg.norm(v)
def basis(c,target):
 f=unit(target-c);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);return f,r,u
def projection(c,p,target,F):
 f,r,u=basis(c,target);d=np.asarray(p)-c;q=d@f
 return np.stack([F*(d@r)/q+W/2-.5,H/2-F*(d@u)/q-.5],-1)
def project(i,p,k):return projection(C[i],p,BT if k=='b' else PT,BF if k=='b' else PF)
def fit(ob):
 A=[];B=[]
 for (k,i),(x,y) in ob.items():
  T,F=(BT,BF) if k=='b' else (PT,PF);f,r,u=basis(C[i],T); ray=unit(f+(x-W/2+.5)*r/F-(y-H/2+.5)*u/F);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 fun=lambda p:np.concatenate([project(i,p,k)-xy for (k,i),xy in ob.items()])
 opt=least_squares(fun,p,loss='soft_l1',f_scale=2);return opt.x,{f'{k}{i}':float(np.linalg.norm(project(i,opt.x,k)-xy)) for (k,i),xy in ob.items()}
def b(o):return {('b',int(i)):xy for i,xy in o.items()}
def p(o):return {('p',int(i)):xy for i,xy in o.items()}
tracks={'near_landward':b(G['tracks']['band_end_far']),'near_riverward':b(G['tracks']['band_end_near']),
'far_landward':{**p({57:[400,416],58:[518,405],59:[535,408],60:[544,402],61:[561,399],63:[552,398]}),**b({69:[978,264],70:[921,280],71:[893,293],72:[836,299]})},
'far_riverward':{**p({59:[638,437],60:[649,425],61:[659,417],62:[657,409],63:[658,409]}),**b({69:[1038,267],70:[975,284],71:[945,294],72:[896,299]})},
# near bench pad corners, visually distinct region and unit pattern.
'bench_pad_end_landward': b({64:[357,351],65:[310,369],66:[299,384],68:[347,411],69:[367,410]}),
'bench_pad_end_riverward':b({64:[285,423],65:[295,443],66:[300,452],68:[420,459],69:[451,448]}),
# far planter / seating pad corners found independently of near bench crop.
'far_seat_landward':p({57:[392,313],58:[407,355],59:[464,385],60:[464,385],61:[473,392]}),
}
def run():
 out={}
 for k,ob in tracks.items():
  pt,e=fit(ob);out[k]={'xyz':pt.tolist(),'residualPx':e,'medianPx':float(np.median(list(e.values())))}
  print(k,pt.round(3),out[k]['medianPx'],{i:round(v,1)for i,v in e.items()})
 for k,ob in tracks.items():
  pt=np.array(out[k]['xyz']);print('grade',k,pt[1]- (np.array(gp['gradePlaneXZSlopeIntercept'])[:2]@(pt[[0,2]]-np.array(gp['gradePlaneCenterXYZ'])[[0,2]])+gp['gradePlaneXZSlopeIntercept'][2]))
 (O/'initial-tracks-private.json').write_text(json.dumps({'tracks':{k:{f'{a}{i}':x for (a,i),x in o.items()}for k,o in tracks.items()},'fit':out},indent=2))
 # overlay predicted points on both crops 
 colors=['#ff55ff','#00ccff','#00ff88','#ffaa00','#ee0000','#55ffff','#ffffff']
 for kind,ids in [('b',[64,65,66,68,69,70,71,72]),('p',[57,58,59,60,61,62,63,64,65])]:
  prefix='bench' if kind=='b' else 'planter';folder=J/('signal-lower-planter-candidate' if kind=='b'else 'signal-flower-planter-candidate')
  for i in ids:
   im=Image.open(folder/f'{prefix}-view-{i}-private.jpg');d=ImageDraw.Draw(im)
   for j,(k,v) in enumerate(out.items()):
    x,y=project(i,np.array(v['xyz']),kind);clr=colors[j]
    if -50<x<1130 and -50<y<770:d.ellipse((x-5,y-5,x+5,y+5),outline=clr,width=2);d.text((x+6,y),k,fill=clr)
   for pair in [('near_landward','far_landward'),('near_riverward','far_riverward'),('near_landward','near_riverward'),('far_landward','far_riverward')]:
    q=[tuple(project(i,np.array(out[k]['xyz']),kind))for k in pair]
    d.line(q,fill='lime',width=2)
   im.save(O/f'fit-{kind}{i}-private.jpg')
if __name__=='__main__':run()
