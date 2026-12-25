"""Fit the omitted Shanghai People's Heroes Memorial tower to mapped
footprint and hand-read TRAIN-only silhouette bounds from native images.
Three tapered stone pylons follow the documented shape, not a texture cutout.
The independent reserve overlays are generated separately after freezing."""
import json,xml.etree.ElementTree as ET,numpy as np,cv2
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'north-context-1016';out=d/'memorial-1078';out.mkdir(exist_ok=True)
root=ET.parse(p/'endpoint-map-1039/north-1039-public.osm').getroot();nodes={n.get('id'):(float(n.get('lon')),float(n.get('lat'))) for n in root.findall('node')};w=next(x for x in root.findall('way') if x.get('id')=='47007059');mapXZ=(np.array([nodes[x.get('ref')] for x in w.findall('nd')])-[121.48613468143118,31.239699856274573])*[95183.2,-111324.7];mapCenter=mapXZ.mean(0)
V={q['name']:q for q in json.load(open(d/'views-1016-private.json'))};# bounds read against native 900x640 grid, exclude saturated lamps and ambiguous bases.
# top approximate, not exact point correspondences; all values TRAIN.
marks={'train--189':{'top':[201,210],'rows':[[270,194,221],[350,187,229],[421,178,237]]},'train--142':{'top':[185,231],'rows':[[285,170,197],[350,162,206],[421,153,219]]},'train--91':{'top':[188,248],'rows':[[295,175,200],[360,166,207],[420,157,215]]},'train--21':{'top':[163,278],'rows':[[324,150,174],[380,141,179],[418,135,181]]},'train-59':{'top':[151,304],'rows':[[344,137,163],[380,131,169],[416,127,174]]},'train-150':{'top':[143,315],'rows':[[350,132,154],[390,127,155],[418,120,159]]},'train-250':{'top':[135,325],'rows':[[350,125,145],[367,123,146]]}}
# Pylons taper spatially and lean radially inward. x/z center, lower and top
# elevations, bottom/top center radii, radial/tangential cross sections, yaw.
F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
def vertices(x):
 cx,cz,base,top,r0,r1,w0,w1,d0,d1,yaw=x;P=[]
 for i in range(3):
  a=np.deg2rad(yaw+i*120);rad=np.array([np.cos(a),np.sin(a)]);tan=np.array([-rad[1],rad[0]]);vt=[]
  for h,r,w,dep in [(base,r0,w0,d0),(top,r1,w1,d1)]:
   c=np.array([cx,cz])+rad*r
   for t,u in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]:
    v=c+t*w*tan+u*dep*rad;vt.append([v[0],h,v[1]])
  P.append(np.array(vt))
 return P
def proj(P,q):
 a=(np.asarray(P)-np.asarray(q['C']))@np.asarray(q['R']).T;return a[...,:2]/a[...,2,None]*q['F']+[q['shape'][1]/2,q['shape'][0]/2]
def silhouette(x,q):
 return cv2.convexHull(proj(np.concatenate(vertices(x)),q).astype('f4')).reshape(-1,2)
def bounds_at(hull,y):
 xx=[]
 for a,b in zip(hull,np.roll(hull,-1,0)):
  if min(a[1],b[1])<=y<max(a[1],b[1]):xx.append(a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))
 return (min(xx),max(xx)) if xx else (hull[:,0].mean(),hull[:,0].mean())
def resid(x):
 rr=[]
 for k,a in marks.items():
  h= silhouette(x,V[k]);tip=h[h[:,1]<h[:,1].min()+8];rr.extend([(tip[:,0].mean()-a['top'][0])/4,(h[:,1].min()-a['top'][1])/6])
  for y,l,r in a['rows']:
   l0,r0=bounds_at(h,y);rr.extend([(l0-l)/4,(r0-r)/4])
 # OSM polygon is a plaza envelope, not surveyed pylon centers; soft map prior.
 rr.extend([(x[0]-mapCenter[0])/6,(x[1]-mapCenter[1])/6,(x[4]-7.8)/4,(x[5]-1.8)/1.5,(x[6]-4.7)/2,(x[7]-2.8)/1.4,(x[8]-4.5)/2,(x[9]-2.5)/1.4, max(0.,x[9]/2+.4-x[5])*8])
 return np.array(rr)
lo=[mapCenter[0]-10,mapCenter[1]-10,2.,45.,3.,.7,2.,1.3,2.,1.,-180];hi=[mapCenter[0]+10,mapCenter[1]+10,13.,68.,12.,4.,9.,5.,9.,5.,180];best=None
for yaw in [-90,-60,-30,0,30,60,90]:
 x0=[mapCenter[0],mapCenter[1],8.,56.,7.8,1.8,4.7,2.8,4.5,2.5,yaw]
 res=least_squares(resid,x0,bounds=(lo,hi),diff_step=.002,loss='soft_l1',f_scale=1.5,max_nfev=350)
 if best is None or res.cost<best.cost:best=res
x=best.x;P=vertices(x);names=['centerX','centerZ','baseY','topY','bottomRadiusM','topRadiusM','bottomTangentialM','topTangentialM','bottomRadialM','topRadialM','yawDegrees'];fit=dict(zip(names,map(float,x)));record={'parameters':fit,'pylonVertices':[q.tolist() for q in P],'faces':[list(f) for f in F],'mapFootprintXZ':mapXZ.tolist(),'sources':['© OpenStreetMap contributors ODbL 1.0, way 47007059','https://english.shanghai.gov.cn/en-ScenicSpots/20231222/3c838927c4f047498c47a9c0943caf45.html','https://www.meet-in-shanghai.net/cn/news/the-lighting-renovation-of-the-peoples-heroes-memorial-tower-was-completed-937794/'],'limits':'Pylon geometry is approximate, fitted to hand-read exterior silhouettes and documented three-pillar arrangement. No source photograph textures embedded. Platform and unseen details estimated; no navigation change.'};(out/'geometry-1078-private.json').write_text(json.dumps(record,indent=2));(out/'training-marks-1078-private.json').write_text(json.dumps(marks,indent=2));rows=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17);proof=Image.new('RGB',(3*480,3*350),'#252525');dr=ImageDraw.Draw(proof)
for i,(k,mark) in enumerate(marks.items()):
 q=V[k];im=Image.open(d/(k+'-private.png')).convert('RGB');dd=ImageDraw.Draw(im);h=silhouette(x,q)
 for vi in P:
  xy=proj(vi,q)
  for f in F:dd.line([tuple(xy[j]) for j in f]+[tuple(xy[f[0]])],fill='#53ffc7',width=2)
 errs=[]
 for y,l,r in mark['rows']:
  l0,r0=bounds_at(h,y);errs +=[abs(l0-l),abs(r0-r)];dd.line((l,y,r,y),fill='#ffcb54',width=2)
 rows.append({'case':k,'medianSilhouetteErrorPx':float(np.median(errs)),'topYErrorPx':float(abs(h[:,1].min()-mark['top'][1]))});im=im.crop((65,155,300,490));im.thumbnail((460,320));proof.paste(im,(i%3*480,i//3*350));dr.text((i%3*480+4,i//3*350+324),k+' | green fit, gold training bounds',font=font,fill='white')
proof.save(out/'training-proof-1078-private.jpg',quality=94);report={'fit':fit,'trainingViews':len(rows),'trainingRows':rows,'mapCenterXZ':mapCenter.tolist(),'mapCenterOffsetM':float(np.linalg.norm(x[:2]-mapCenter)),'limits':record['limits']};(out/'report-1078-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
