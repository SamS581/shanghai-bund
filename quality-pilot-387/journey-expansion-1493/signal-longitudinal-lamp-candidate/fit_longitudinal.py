from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;J=D.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];target=np.array([153.,0.,481.]);F=790.
def unit(a):return a/np.linalg.norm(a)
def basis(c):
 f=unit(target-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def project(c,q):
 f,r,u=basis(c);x=np.asarray(q)-c;return np.stack([599.5+F*x@r/(x@f),449.5-F*x@u/(x@f)],-1)
def ray(c,p):
 f,r,u=basis(c);return unit(f+(p[0]-599.5)/F*r+(449.5-p[1])/F*u)
def tri(o):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in o.items():
  r=ray(C[i],p);M=np.eye(3)-np.outer(r,r);A+=M;b+=M@C[i]
 return np.linalg.solve(A,b)
# Lamp features cap crest, lens center, lower rim and pole-to-pier contact when unoccluded. 
# Distinct lamp C south of existing B; D one step farther south.
obs={
 'C':{
 'cap':{65:[1156.5,429],66:[1101,432],67:[1023.8,444.5],68:[996,446],69:[959,449.2],70:[923.5,445.5]},
 'rim':{65:[1156,446.7],66:[1101.3,449.6],67:[1022.4,460.5],68:[995.7,458.9],69:[958,461.4],70:[923.5,456]},
 'foot':{65:[1155,521],67:[1020.8,511.5],68:[994,500],69:[956.9,517],70:[922.5,499.5]},
 'width':{65:14,66:15.1,67:12.5,68:11.7,69:10.5,70:9.5}
 },
 'D':{
 'cap':{67:[1125,452],68:[1079.4,456.6],69:[1025.7,462],70:[973.4,460.8]},
 'rim':{67:[1124,470],68:[1077.9,470.4],69:[1024.4,476.5],70:[972.7,476.1]},
 'foot':{67:[1120.5,525.2],68:[1075,527.5],69:[1023,527],70:[971,529]},
 'width':{67:16.5,68:15.8,69:14,70:13.3}
 }
}
training={'C':[65,66,67,68],'D':[67,68,69]}
# Fix common vertical axis; cap and rim heights independent. Foot not enforced if hidden.
for label,o in obs.items():
 t=training[label]
 init=tri({i:p for i,p in o['cap'].items()if i in t})
 def err(q,data=t,which=('cap','rim')):
  E=[]
  for j,key in enumerate(which):
   for i,p in o[key].items():
    if i in data:E.extend(project(C[i],[q[0],q[2+j],q[1]])-p)
  return np.array(E)
 a=least_squares(lambda q:err(q),[init[0],init[2],init[1],init[1]-.45],loss='soft_l1',f_scale=2)
 q=a.x;print(label,'fit',q,'train',np.round(err(q).reshape(-1,2),2),'reserve',np.round(err(q,[i for i in range(62,71)if i not in t]).reshape(-1,2),2))
 # Independent foot triangulation and constrained fit vertical axis. Foot here may be rail-level not exact stone cap.
 ft={i:p for i,p in o['foot'].items()if i in t}
 if len(ft)>1:
  f=tri(ft);r=least_squares(lambda y:np.concatenate([project(C[i],[q[0],y[0],q[1]])-p for i,p in ft.items()]),[f[1]],loss='soft_l1',f_scale=2)
  print('foot free',f,'fixed y',r.x,'train foot',[(i,np.round(project(C[i],[q[0],r.x[0],q[1]])-p,1))for i,p in ft.items()],'res',[(i,np.round(project(C[i],[q[0],r.x[0],q[1]])-p,1))for i,p in o['foot'].items()if i not in t])
 print('diameters',[(i,o['width'][i]*(np.array([q[0],q[2],q[1]])-C[i])@basis(C[i])[0]/F)for i in o['width']])
# Northern N1: rightmost discrete shade directly before A, still visible away from opposite-bank line.
# Adjacent tiny highlights overlap bend so no extra claims unless consistent.
for label,o in {
'N1':{62:[946,432.5],63:[934,434],64:[916,433.5],65:[901,435],66:[882,436.5],67:[850,440],68:[841,441.5],69:[837,441],70:[829,443]},
'N2':{62:[932,432],63:[926,432.5],64:[908,433.5],65:[892,433.5],66:[874,435],67:[843,438],68:[833,440],69:[828,441],70:[818,441]}
}.items():
 t=[62,63,64,65,66,67,68];p=tri({i:q for i,q in o.items()if i in t});print(label,p,[(i,np.round(project(C[i],p)-q,1))for i,q in o.items()])
# Durable report: selected C,D shade-only candidates; uncertain ground and additional north highlights documented.
from PIL import Image,ImageDraw
import xml.etree.ElementTree as ET
P=J/'signal-tower-daylight-candidate-1709/source163-context-audit-private';xml=ET.parse(P/'journey-corridor.osm').getroot();orig=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];ns={x.get('id'):[(float(x.get('lon'))-orig['lon'])*orig['metersPerDegLon'],(orig['lat']-float(x.get('lat')))*orig['metersPerDegLat']]for x in xml.findall('node')};bank=np.array([ns[e.get('ref')]for e in xml.find("way[@id='160033684']").findall('nd')]);delta=bank[1:]-bank[:-1]
existing=json.load(open(J/'signal-night-near-lantern-candidate-1708/lantern-candidates-public.json'))['landmarks']
def nearbank(q):
 a=np.clip(np.sum((q-bank[:-1])*delta,axis=1)/np.sum(delta*delta,axis=1),0,1);b=bank[:-1]+a[:,None]*delta;ix=int(np.argmin(np.linalg.norm(b-q,axis=1)));cross=delta[ix,0]*(q[1]-b[ix,1])-delta[ix,1]*(q[0]-b[ix,0]);return {'way':'160033684','nearestXZ':b[ix].tolist(),'distanceM':float(np.linalg.norm(b[ix]-q)),'signedOffsetM':float(cross/np.linalg.norm(delta[ix])),'segment':ix,'note':'Negative is waterward in this segment, like previously accepted A/B lamp-axis fits. Map is not independently surveyed rail.'}
out={}
for label,o in obs.items():
 t=training[label];resid=sorted(set(o['cap'])-set(t));init=tri({i:p for i,p in o['cap'].items()if i in t})
 def err(q,data=t):
  return np.concatenate([project(C[i],[q[0],q[2+j],q[1]])-p for j,key in enumerate(['cap','rim'])for i,p in o[key].items()if i in data])
 a=least_squares(lambda q:err(q),[init[0],init[2],init[1],init[1]-.45],loss='soft_l1',f_scale=2);q=a.x;rt=np.linalg.norm(err(q).reshape(-1,2),axis=1);rr=np.linalg.norm(err(q,resid).reshape(-1,2),axis=1)
 ft={i:p for i,p in o['foot'].items()if i in t};free=tri(ft);r=least_squares(lambda y:np.concatenate([project(C[i],[q[0],y[0],q[1]])-p for i,p in ft.items()]),[free[1]],loss='soft_l1',f_scale=2);foot=r.x[0]
 widths=[];colors=[]
 for i in t:
  widths.append(o['width'][i]*(np.array([q[0],q[2],q[1]])-C[i])@basis(C[i])[0]/F)
  src=np.asarray(Image.open(J/'signal-north-roadside-saplings-candidate'/f'planting-{i}-private.jpg').convert('RGB'));x,y=(np.array(o['cap'][i])+np.array(o['rim'][i]))/2;w=o['width'][i]*.24;h=(o['rim'][i][1]-o['cap'][i][1])*.22
  pix=src[int(y-h):int(y+h+1),int(x-w):int(x+w+1)].reshape(-1,3);colors.extend(pix[(pix[:,0]>120)&(pix[:,1]>120)&(pix[:,0].astype(float)+20>=pix[:,2])].tolist())
 footr={str(i):float(np.linalg.norm(project(C[i],[q[0],foot,q[1]])-p))for i,p in o['foot'].items()}
 loo=[]
 for i in t:
  z=least_squares(lambda q:err(q,[j for j in t if j!=i]),q,loss='soft_l1',f_scale=2).x;loo.append({'excluded':i,'axisDisplacementM':float(np.linalg.norm(z[:2]-q[:2])),'reserveErrorMedianPx':float(np.median(np.linalg.norm(err(z,[i]).reshape(-1,2),axis=1)))})
 out[label]={'axisXZ':q[:2].tolist(),'capTopY':float(q[2]),'lowerRimY':float(q[3]),'shadeHeightM':float(q[2]-q[3]),'visibleWidthMedianM':float(np.median(widths)), 'footCandidateY':float(foot),'footFreeXYZ':free.tolist(),'nominalPoleHeightM':float(q[2]-foot),'footPixelErrors':footr,'training':t,'reserved':resid,'trainMedianPx':float(np.median(rt)),'trainMaxPx':float(rt.max()),'reserveMedianPx':float(np.median(rr)),'reserveMaxPx':float(rr.max()),'leaveOneTrainingView':loo,'distanceToExistingAxesM':{k:float(np.linalg.norm(q[:2]-np.array(existing[k]['footXYZ'])[[0,2]]))for k in ['A','B']},'mapCheck':nearbank(q[:2]),'emittingLensAppearanceSRGB':np.median(colors,axis=0).tolist()if colors else None,'colorSampleCount':len(colors),'appearanceNote':'Dusk apparent illuminated shade only; clipped white/yellow pixels, no calibrated output, power or illumination intensity. Use existing selected lantern material as comparative starting point, not assumed watts.','limits':'Cap/rim manual silhouette mark fit; foot estimates are uncertain, often obscured by rail/people. No pier geometry validated; support/clearance and possible duplicates need actual scene check. Do not extrapolate shoreline.'}
 for i in t+resid:
  src=Image.open(J/'signal-north-roadside-saplings-candidate'/f'planting-{i}-private.jpg').convert('RGB');d=ImageDraw.Draw(src)
  for j,k in enumerate(['cap','rim']):
   if i in o[k]:
    x,y=o[k][i];d.ellipse([x-4,y-4,x+4,y+4],outline='yellow',width=2);x,y=project(C[i],[q[0],q[2+j],q[1]]);d.ellipse([x-4,y-4,x+4,y+4],outline='red',width=2)
  src.save(D/f'{label}-projection-{i}-private.jpg',quality=90)
rep={'description':'Two additional separately visible local lantern shades south of already selected A/B, source-calibrated XYZ; no actual light placed, anchoring unresolved. Northern close highlights rejected (ambiguous feature identity).','candidates':out,'northRejection':'N1/N2 discrete bright highlights directly before A near shoreline bend: inconsistent triangulation, training horizontal errors up to17.4px and fit roots within 4–5m from A, no stable pier; reject these identifications. Need additional north-looking captures or larger viewpoint separation.'}
(D/'longitudinal-lantern-candidates-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(out,indent=2))
