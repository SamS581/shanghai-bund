"""Fit the separate south-facing 2025 public pedestrian source cameras to
metric physical landmarks. Two measured old lamp axes and source-derived
head profile, finance crown and Bund Center crown control rotation/position;
finance parapet corners and visible next pier cap are geometric reserves.
Only three TRAIN photos; one entire south appearance reserve untouched.
No source color used for geometry optimization."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348';o=d/'south-registration-1357';o.mkdir(exist_ok=True)
S=[r for r in json.load(open(d/'manifest-original-1348-private.json')) if r['sequence'].startswith('16dc') and r['role']=='train-candidate'];assert len(S)==3
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];L={q['name']:q for q in json.load(open(p/'rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open(p/'lamp-pier-493-scene-report.json'))['supportSizes']}
def ground(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def lamp(k):
 key=f'lamp pole.{k:03d}';lo,hi=np.asarray(L[key]['lo']),np.asarray(L[key]['hi']);x=(lo[0]+hi[0])/2;z=-(lo[1]+hi[1])/2;return np.array([x,hi[2]+.39,z]),np.array([x,lo[2]+H[key],z])
fin=json.load(open(p/'south-finance-981/crown-profile-983-public.json'));bund=json.load(open(p/'bund-center-871/fit-872-public.json'));F=np.r_[fin['crownCenterXZ'][0],fin['bulbY'],fin['crownCenterXZ'][1]];B=np.r_[bund['centerXZ'][0],bund['highestPetalHeightM']-1.5,bund['centerXZ'][1]]
# Annotated at 768x576 of actual TRAIN originals. Lamp top and pole-to-cap
# join, second lamp top; distant crown bulb and upper crown tip median.
# Reserve actual frontal parapet edges plus visible second pole/cap join.
uv={0:[[228,162],[228,300],[296,233],[323,199],[643,140]],
    1:[[239,162],[244,300],[310,232],[338,196],[671,115]],
    3:[[261,151],[264,305],[339,232],[369,201],[731,106]]}
reserve={0:[[312,224],[334,224],[296,287]],1:[[328,223],[349,222],[310,288]],3:[[358,228],[380,225],[340,296]]}
# Solve source local yaw/pitch/roll against the actual metric model. Test
# closest lamp alternatives rather than silently force wrong identity;
# require same pair for three images and realistic camera height.
def R(a):
 yaw,pitch,roll=np.deg2rad(a);fw=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),-np.cos(yaw)*np.cos(pitch)]);r=np.cross(fw,[0,1,0]);r/=np.linalg.norm(r);down=np.cross(fw,r);m=np.stack([r,down,fw]);c,s=np.cos(roll),np.sin(roll);return np.array([[c,-s,0],[s,c,0],[0,0,1]])@m
def project(P,a,K):
 X=(np.asarray(P)-a[:3])@R(a[3:]).T;q=X[:,:2]/np.maximum(X[:,2,None],.05);fx,fy,cx,cy,k1,k2=K;r2=(q*q).sum(1);q*=1+k1*r2[:,None]+k2*r2[:,None]**2;return q*[fx,fy]+[cx,cy],X[:,2]
origin=np.array([121.48638421652,31.238658624573]);c0=np.array([24.56,116.23]);rows=[];out={};allfits=[]
for first,second in [(22,21),(21,20),(20,19),(6,7)]:
 fits=[]
 P1,B1=lamp(first);P2,B2=lamp(second);pts=np.array([P1,B1,P2,F,B]);res=np.array([fin['frontLeftWorldM'],fin['frontRightWorldM'],B2])
 for q in S:
  i=q['sourceIndex'];f,k1,k2=q['metadata']['camera_parameters'];K=[f*768,f*768,384,288,k1,k2];xz=c0+(np.asarray(q['metadata']['computed_geometry']['coordinates'])-origin)*[95100.,-111100.];start=np.array([xz[0],ground(*xz)+1.5,xz[1],180,-3,0.])
  U=np.array(uv[i]);V=np.array(reserve[i])
  def err(a):
   pp,z=project(pts,a,K);return np.r_[(pp-U).ravel()/np.repeat([2,2,3,2.5,4],2),np.maximum(0,.5-z)*50,(a[[0,2]]-xz)/2.5,(a[1]-ground(a[0],a[2])-1.5)/.35,a[5]/4]
  lo=[xz[0]-8,ground(*xz)+.55,xz[1]-8,155,-15,-8];hi=[xz[0]+8,ground(*xz)+2.4,xz[1]+8,205,12,8]
  opt=least_squares(err,start,bounds=(lo,hi),loss='soft_l1',f_scale=2.,max_nfev=200);a=opt.x;P,_=project(pts,a,K);U0,_=project(res,a,K);ctrl=np.linalg.norm(P-U,axis=1);rv=np.linalg.norm(U0-V,axis=1)
  fits.append({'i':i,'q':q,'a':a,'K':K,'P':P,'U':U,'V':V,'U0':U0,'ctrl':ctrl,'rv':rv,'eyeHeight':a[1]-ground(a[0],a[2]),'geopriorDeltaM':float(np.linalg.norm(a[[0,2]]-xz))})
 score=np.median(np.concatenate([z['ctrl'] for z in fits]))+np.median(np.concatenate([z['rv'] for z in fits]))*.7
 allfits.append((float(score),first,second,fits));print(first,second,'score',score,[(z['i'],np.round(z['a'],2).tolist(),np.round(z['ctrl'],1).tolist(),np.round(z['rv'],1).tolist()) for z in fits],flush=True)
score,first,second,fits=min(allfits,key=lambda z:z[0]);proof=Image.new('RGB',(3*768,610),'#222');dr=ImageDraw.Draw(proof)
for j,z in enumerate(fits):
 i=z['i'];a=z['a'];q=z['q'];im=Image.open(d/q['file']).convert('RGB').resize((768,576));g=ImageDraw.Draw(im)
 for a0,b0 in zip(z['U'],z['P']):g.line([tuple(a0),tuple(b0)],fill='cyan',width=2);g.ellipse((a0[0]-3,a0[1]-3,a0[0]+3,a0[1]+3),outline='white',width=1)
 for a0,b0 in zip(z['V'],z['U0']):g.line([tuple(a0),tuple(b0)],fill='orange',width=2);g.ellipse((a0[0]-3,a0[1]-3,a0[0]+3,a0[1]+3),outline='yellow',width=1)
 proof.paste(im,(j*768,0));dr.text((j*768+4,580),f"TRAIN south {i}: median control {np.median(z['ctrl']):.2f}px, reserve {np.median(z['rv']):.2f}px",fill='white')
 qual=bool(np.median(z['ctrl'])<4 and np.max(z['ctrl'])<10 and np.median(z['rv'])<8 and z['eyeHeight']>1 and z['eyeHeight']<2.1 and z['geopriorDeltaM']<5)
 row={'sourceIndex':i,'medianControlPx768':float(np.median(z['ctrl'])),'maxControlPx768':float(np.max(z['ctrl'])),'reservedLandmarkErrorsPx768':z['rv'].tolist(),'reservedMedianPx768':float(np.median(z['rv'])),'eyeHeightM':float(z['eyeHeight']),'geopriorDeltaM':z['geopriorDeltaM'],'qualifiedCandidate':qual};rows.append(row);out[str(i)]={'id':q['id'],'file':q['file'],'C':a[:3].tolist(),'R':R(a[3:]).tolist(),'Knormalized':[z['K'][0]/768,z['K'][1]/576,.5,.5],'radial':z['K'][4:],'qualifiedCandidate':qual}
proof.thumbnail((1536,610));proof.save(o/'south-registration-1357-private.jpg',quality=94);rep={'selectedLampIndices':[first,second],'candidatePairScores':[{'first':a,'next':b,'score':s} for s,a,b,_ in allfits],'rows':rows,'qualifiedTrainingCameras':sum(x['qualifiedCandidate'] for x in rows),'limits':'Geographic physical landmark candidate, approximate crown silhouette and lamp profile controls. Three TRAIN source cameras only; one whole south appearance reserve untouched. Reserve geometry controls independent of optimization; true surveyed accuracy unknown.'};(o/'poses-1357-private.json').write_text(json.dumps(out,indent=2));(o/'registration-1357-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
