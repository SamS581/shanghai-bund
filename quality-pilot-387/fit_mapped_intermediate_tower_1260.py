"""Mapped footprint cross-check for an observed stepped skyline tower.
Use source-only manually marked roof bands, infer one vertical height on a
known fixed OSM polygon. Separate two training-check views, no reserve fit."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227')
Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'];q=next(x for x in json.load(open(p/'intermediate-masses-1258-private.json')) if x['way']=='1352843193');V=np.array(q['footprint'][:-1]);roof=json.load(open(p/'intermediate-roofs-1259-private.json'))[0];xyz=np.array(roof['centerXYZ'])
O=np.array([[565,620,421],[557,613,420],[555,615,412],[548,602,412],[550,604,408],[576,624,401],[574,622,395]],float)
def project(q,Y):
 P=np.column_stack((V[:,0],np.full(len(V),Y),V[:,1]));u=(P-np.asarray(q['C']))@np.asarray(q['R']).T;return u[:,:2]/u[:,2,None]*q['F']+[q['shape'][1]/2,q['shape'][0]/2]
def coords(Y):
 a=[project(q,Y) for q in Q];return np.array([[b[:,0].min(),b[:,0].max(),np.median(b[:,1])] for b in a])
res=least_squares(lambda y:(coords(y[0])[:5]-O[:5]).ravel(),[xyz[1]],bounds=([70],[320]),loss='soft_l1',f_scale=3)
Y=float(res.x[0]);pred=coords(Y);e=np.abs(pred-O);dist=cv2.pointPolygonTest(V.astype('f4'),tuple(xyz[[0,2]]),True)
r={'source':'OSM building way1352843193; 5 calibrated source crop roof bands fit, 2 held-back training cameras, no whole-photo reserve fit. OSM ODbL; source imagery Mapillary CC BY-SA 4.0.','roofY':Y,'fitMedianPixelError':float(np.median(e[:5])),'checkMedianPixelError':float(np.median(e[5:])),'roofCenterTriangulatedInsideFootprintM':float(dist),'footprintAreaM2':q['areaM2'],'limits':'Roof height inferred from matched views. Actual facades and detailed stepped appearance not yet modeled or rendered; formal identity unverified.'}
(p/'intermediate-tower-1260-public.json').write_text(json.dumps(r,indent=2));(p/'intermediate-tower-1260-private.json').write_text(json.dumps({'footprint':V.tolist(),'roofY':Y,'observed':O.tolist(),'predicted':pred.tolist()},indent=2));print(r)
proof=Image.new('RGB',(1600,620*4),'#222')
for i,q in enumerate(Q):
 im=Image.open(p/(q['name']+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im);a,b,c=O[i];dr.line([(a,c),(b,c)],fill='white',width=2);U=project(q,Y);dr.line([tuple(z) for z in list(U)+[U[0]]],fill='lime',width=2)
 x=i%2*800;y=i//2*620;proof.paste(im,(x,y));ImageDraw.Draw(proof).text((x+4,y+602),q['name']+(' check' if i>=5 else ' fit')+' | white photo roof, green mapped footprint height',fill='white')
proof.save(p/'intermediate-tower-1260-proof-private.jpg',quality=94)
