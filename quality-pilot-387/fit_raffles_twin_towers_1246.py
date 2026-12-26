"""Raffles City The Bund twin 263 m towers: exact OSM east footprint,
official owner height, west footprint inferred by translating equal-size
east shape within mapped commercial parcel. Calibrated whole-photo
training views and fixed measured roof extents. No reserve fit."""
import xml.etree.ElementTree as ET,json,numpy as np,cv2
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'views-private.json'));r=ET.parse('recovery/queue-680/raffles-context-1246.osm').getroot();N={q.attrib['id']:(float(q.attrib['lon']),float(q.attrib['lat'])) for q in r.findall('node')}
def poly(id):
 e=next(x for x in r.findall('way') if x.attrib['id']==id);a=np.array([N[x.attrib['ref']] for x in e.findall('nd')]);a=a[:-1] if np.allclose(a[0],a[-1],rtol=0,atol=1e-9) else a
 return np.stack([(a[:,0]-121.48613468)*95183.2,(31.23969986-a[:,1])*111324.7],1)
east=poly('730914401');site=poly('442978946').astype('f4');ec=east.mean(0);baseY=-3.4;top=baseY+263
O=np.array([[[624,685,362],[688,745,373]],[[619,681,362],[686,747,371]],[[614,676,359],[681,740,369]],[[612,670,358],[678,735,366]],[[615,670,353],[680,735,362]],[[638,691,348],[706,760,356]],[[637,690,342],[705,755,350]]],float)
def project(poly,q):
 P=np.stack([poly[:,0],np.full(len(poly),top),poly[:,1]],1);v=(P-np.asarray(q['C']))@np.asarray(q['R']).T;H,W=q['shape'];u=v[:,:2]/v[:,2,None]*q['F']+[W/2,H/2];return np.array([u[:,0].min(),u[:,0].max(),np.median(u[:,1])])
E=np.array([project(east,q) for q in Q]);# translation per source from east roof observation, not geometry adjustment
shift=np.stack([(O[:,1,:2].mean(1)-E[:,:2].mean(1)),O[:,1,2]-E[:,2]],1)
# Use only 5 training camera rows and two separate source checks; preserve known east footprint.
def western(a):
 dx,dz,scale=a;return (east-ec)*scale+ec+[dx,dz]
def pred(a,cal):
 w=np.array([project(western(a),q) for q in Q])
 if cal:w=w+np.stack([shift[:,0],shift[:,0],shift[:,1]],-1)
 return w
def clearance(poly):
 return min(cv2.pointPolygonTest(site,tuple(map(float,z)),True) for z in poly)
def fun(a):
 w=western(a);return np.r_[(pred(a,True)[:5]-O[:5,0]).ravel(),(a[2]-1)*9,max(0,4-clearance(w))*3]
s=least_squares(fun,[-100,-20,1.],bounds=([-200,-130,.8],[-50,100,1.2]),loss='soft_l1',f_scale=3,max_nfev=1000);a=s.x;w=western(a);pred0=pred(a,False);pred1=pred(a,True);e0=np.abs(pred0-O[:,0]);e1=np.abs(pred1-O[:,0]);rep={'source':'CapitaLand official two 50-storey 263m office towers https://www.capitaland.com/en/about-capitaland/newsroom/news-releases/international/2021/jul/CapitaLand-welcomes-over-300k-shoppers-to-RCTB-in-China-on-opening-day.html; OSM ODbL 1.0 east tower 730914401, commercial site 442978946; actual Mapillary 2026 calibrated source panoramas CC BY-SA 4.0.','eastCenterXZ':ec.tolist(),'westCenterXZ':w.mean(0).tolist(),'roofY':top,'publishedHeightM':263,'westShapeScale':float(a[2]),'westSiteClearanceM':clearance(w),'knownEastCenterCorrectionPx':shift.tolist(),'trainRawMedianPx':float(np.median(e0[:5])),'trainEastRegisteredMedianPx':float(np.median(e1[:5])),'checkRawMedianPx':float(np.median(e0[5:])),'checkEastRegisteredMedianPx':float(np.median(e1[5:])),'limits':'East footprint and owner height are mapped/published. West shape and position inferred from equal tower configuration and actual source roof, not directly surveyed; small per-camera source registration uses known east tower only. No holdout image fit.'}
(p/'raffles-1246-public.json').write_text(json.dumps(rep,indent=2));(p/'raffles-1246-private.json').write_text(json.dumps({'east':east.tolist(),'west':w.tolist(),'site':site.tolist(),'topY':top,'sourceObserved':O.tolist(),'eastPredicted':E.tolist(),'shift':shift.tolist(),'westPredRaw':pred0.tolist(),'westPredRegistered':pred1.tolist()},indent=2));print(rep,flush=True)
proof=Image.new('RGB',(800*2,620*4),'#222');dr=ImageDraw.Draw(proof)
for j,q in enumerate(Q):
 pic=Image.open(p/(q['name']+'-private.png'));g=ImageDraw.Draw(pic)
 for t,ob in enumerate(O[j]):
  x0,x1,y=ob;g.line([(x0,y),(x1,y)],fill='white',width=3)
 for n,col in [(pred0[j],'orange'),(pred1[j],'lime'),(E[j],'cyan')]:
  x0,x1,y=n;g.line([(x0,y),(x1,y)],fill=col,width=2)
 x=j%2*800;y=j//2*620;proof.paste(pic,(x,y));dr.text((x+3,y+602),q['name']+(' check' if j>=5 else ' fit')+' | white obs, cyan mapped east, orange raw west, lime registered west',fill='white')
proof.save(p/'raffles-1246-proof-private.jpg',quality=93)
