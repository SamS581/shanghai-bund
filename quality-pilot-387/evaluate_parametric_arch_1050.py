"""Independent fixed manually delineated crown silhouettes; no fit to reserve.
Low native angular resolution causes uncertain contour boundaries."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
p=Path(__file__).resolve().parent/'north-context-1016'
Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))}
G={k:np.asarray(json.load(open(p/f))['V']) for k,f in [('depthHull1033','arch-boundary-1033-geometry-private.json'),('parametric1049','parametric-arch-1049-geometry-private.json')]}
polys={'holdout--160':[(36,202),(44,185),(56,171),(70,158),(83,150),(96,143),(109,139),(120,146),(130,158),(137,174),(144,194),(146,210)],'holdout--83':[(64,222),(75,208),(84,193),(95,183),(106,175),(116,173),(126,165),(137,171),(147,185),(153,202),(159,225)],'holdout-121':[(105,258),(112,246),(122,235),(132,225),(144,218),(155,214),(164,222),(172,235),(181,250),(184,260)]}
def mask(xy,shape):
 im=Image.new('L',(shape[1],shape[0]));ImageDraw.Draw(im).polygon([tuple(a) for a in xy],fill=1);return np.asarray(im)>0
rows=[];out=Image.new('RGB',(1800,640*3),'#222')
for i,(k,xy) in enumerate(polys.items()):
 q=Q[k];assert q['role']=='holdout';m=mask(xy,q['shape']);im0=Image.open(p/(k+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im0);dr.line(xy+[xy[0]],fill='yellow',width=2);out.paste(im0,(0,i*640))
 row={'case':k,'fixedCrownPixels':int(m.sum())}
 for j,(key,P) in enumerate(G.items()):
  r=(P-q['C'])@np.asarray(q['R']).T;U=r[:,:2]/r[:,2:]*q['F']+np.array(q['shape'][::-1])/2;U=U[ConvexHull(U).vertices];b=mask(U,q['shape']);row[key]={'IoU':float((m&b).sum()/max(1,(m|b).sum())),'falseCoverage':float((b&~m).sum()/max(1,b.sum()))}
  im=Image.open(p/(k+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im);dr.line(xy+[xy[0]],fill='yellow',width=2);dr.line([tuple(u) for u in np.vstack([U,U[0]])],fill='cyan' if j else 'orange',width=2);out.paste(im,((j+1)*600,i*640))
 rows.append(row)
out.save(p/'parametric-arch-1050-reserve-private.jpg',quality=93)
rep={'rows':rows,'meanOldHullIoU':float(np.mean([r['depthHull1033']['IoU'] for r in rows])),'meanParametricIoU':float(np.mean([r['parametric1049']['IoU'] for r in rows])),'limits':'Fixed manually identified crown contour in native angular crops; no full render or roof material validation. Shape fit only on seven separate training photos.'}
(p/'parametric-arch-1050-public.json').write_text(json.dumps(rep,indent=2));print(rep)
