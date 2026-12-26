import sys,json
from pathlib import Path
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
def invground(ci,xy,k):
 T,F=(BT,BF)if k=='b'else(PT,PF);c=C[ci];f,r,u1=basis(c,T);p=np.array(xy);ray=unit(f+(p[0]-W/2+.5)*r/F-(p[1]-H/2+.5)*u1/F)
 t=(-6.3-c[1])/ray[1]
 for _ in range(4):
  q=c+ray*t;st=np.array([(q[[0,2]]-a)@u,(q[[0,2]]-a)@v]);t=(grade(st)-c[1])/ray[1]
 return c+ray*t
picks={
 'A-existing':('b',65,[500,385]),
 'B-front':('b',65,[750,368]),
 'C-front':('b',65,[985,354]),
 'B-rear':('b',65,[851,278]),
 'C-rear':('b',65,[1029,268]),
 'D-front':('b',68,[830,283]), # initial hypothesis see p65 b/c root actual need inspect
 'E-front':('b',68,[889,268]),
 'F-front':('b',68,[947,251]),
 'F-rear':('p',65,[216,390]),
}
q={k:invground(i,xy,t).tolist()for k,(t,i,xy)in picks.items()}
for k,p in q.items():
 d=np.array(p)[[0,2]]-a;print(k,np.round(p,2),[round(d@u,2),round(d@v,2)])
(O/'initial-roots-private.json').write_text(json.dumps(q,indent=2))
clrs=['#ff00ff','#00ffff','#ff5500','#ffff00','#00ff00','#ff77ff','#00bbff','#ffff77','#ffffff']
for kind,ids in [('b',[64,65,66,68,69,70]),('p',[57,59,61,63,65])]:
 prefix='bench'if kind=='b'else'planter';folder=J/('signal-lower-planter-candidate'if kind=='b'else'signal-flower-planter-candidate')
 for i in ids:
  im=Image.open(folder/f'{prefix}-view-{i}-private.jpg');dr=ImageDraw.Draw(im)
  for j,(k,p) in enumerate(q.items()):
   x,y=project(i,np.array(p),kind)
   if -20<x<1100 and -20<y<740:dr.ellipse((x-5,y-5,x+5,y+5),outline=clrs[j],width=2);dr.text((x+5,y),k,fill=clrs[j])
  im.save(O/f'roots-{kind}{i}-private.jpg')
