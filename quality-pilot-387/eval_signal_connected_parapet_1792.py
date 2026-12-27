"""Independent reference comparison of the continuous stone parapet and graded paving."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-connected-parapet-render-1792';D=J/'signal-middle-parapet-1780';C=J/'signal-south-parapet-views-1769';B=J/'signal-south-parapet-next-1773';a=json.load(open(O/'connected-render-public.json'));crop=a['cropXYXY'];cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(B/'parapet-camera-public.json'))['views']if q['row']>=81});p=json.load(open(D/'joint-middle-wall-public.json'));P=np.array(p['wallTopXYZ']);Q=np.array(p['wallBaseXYZ']);u=np.gradient(Q[:,[0,2]],axis=0);u/=np.linalg.norm(u,axis=1)[:,None];n=np.stack([u[:,1],-u[:,0]],1);E=Q.copy();E[:,[0,2]]+=n*5;E[:,1]-=.16
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)-np.array(crop[:2]),z
W=crop[2]-crop[0];H=crop[3]-crop[1];res=a['localReserves'];out={'limits':'Neutral static approximation masks on independently captured whole photos, based on pre-fit 3D measured wall and candidate 5m ground region. Moving people may remain; no claims on unseen surfaces. Whole crop included.','rows':[]};im=Image.new('RGB',(3*550,len(res)*195));dr=ImageDraw.Draw(im)
for k,i in enumerate(res):
 if not (O/f'{i}-candidate.png').exists():continue
 f=(C if i<81 else B)/f'source{i}-parapet-private.jpg';ref=Image.open(f).convert('RGB').crop(tuple(crop));v=np.asarray(ref,float)/255;neutral=(v.max(2)-v.min(2)<.18)&(v.mean(2)>.16)&(v.mean(2)<.93);m={}
 for label,top,bottom in [('wall',P,Q),('deck',Q,E)]:
  mask=Image.new('L',(W,H));d=ImageDraw.Draw(mask)
  for j in range(len(top)-1):
   x,zz=project(i,np.array([top[j],top[j+1],bottom[j+1],bottom[j]]))
   if np.min(zz)>1:d.polygon([tuple(q)for q in x],fill=1)
  m[label]=(np.asarray(mask)>0)&neutral
 m['combined']=m['wall']|m['deck'];row={'reserve':i,'maskPixels':{k:int(q.sum())for k,q in m.items()},'variants':{}}
 for j,label in enumerate(['source','baseline','candidate']):
  pic=ref if j==0 else Image.open(O/f'{i}-{label}.png').convert('RGB');dr.text((j*550+4,k*195+3),f'{i} {label}',fill='white');im.paste(pic.resize((550,170)),(j*550,k*195+21))
  if j:
   q=np.asarray(pic,float)/255;e=np.abs(q-v);b=np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(v,(2,2,0)));row['variants'][label]={'wholeRawMAE':float(e.mean())}
   for name,z in m.items():row['variants'][label][name+'RawMAE']=float(e[z].mean())if z.any()else None;row['variants'][label][name+'BroadMAE']=float(b[z].mean())if z.any()else None
 out['rows'].append(row)
(O/'connected-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'connected-comparison-private.jpg',quality=94);print(json.dumps(out,indent=2))
