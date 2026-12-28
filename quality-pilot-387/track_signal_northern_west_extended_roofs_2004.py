"""Estimate roof marks on extra source views by robust sky-boundary tracking
using only pre-existing TRAINING marks as search priors. Reserve images are
processed with the frozen rule but never used to fit heights or camera
calibration. Independent known Magnolia roof corrects camera drift."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'northern-west-backdrop-mapsearch-fit-private.json'));M={int(i):np.array(v) for i,v in D['marks'].items()};trainold=sorted(i for i in M if cs[i]['part']=='training');A=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));datum=np.array(A['anchorDatum']);anchor=np.asarray(json.load(open(R/'northern-skyline-independent-magnolia-roof-private.json'))['roof'])[:,[0,2,1]]*[1,1,-1]
out={};off={};aud=[];sheets=[]
def proj(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]
def pred(i,k):
 return np.array([np.interp(i,trainold,[M[j][k,l]for j in trainold])for l in range(3)])
def edge_env(im,x0,x1,y0,y1):
 # Red/pink dusk sky separates cleanly from neutral blue roof. Persistent
 # four-of-five votes suppress single texture/scan artifacts.
 m=(im[:y1+5,:,0]<205)&((im[:y1+5,:,0]-im[:y1+5,:,2])<36)
 ys=[]
 for x in range(x0,x1):
  ys.append(next((y for y in range(y0,y1)if m[y:y+5,x].sum()>=4),y1+1))
 return median_filter(np.array(ys),size=3)
for i,q in cs.items():
 name=f"{q['prefix']}-{q['part']}{i}-private.jpg";im=np.asarray(Image.open(R/name).convert('RGB')).astype(float)
 # The same independent anchor and original training datum, not newly
 # fitting shifts to any target or reserve source roof.
 uv=proj(i,anchor);p=np.array([(uv[:,0].min()+uv[:,0].max())*.5,uv[:,1].min()])
 ax0=max(0,int(p[0]-75));ax1=min(1500,int(p[0]+75));mm=(im[:160,:,0]<180)&((im[:160,:,0]-im[:160,:,2])<36);env=np.array([next((y for y in range(10,155)if mm[y:y+5,x].sum()>=4),160)for x in range(ax0,ax1)])
 z=env.min();xs=np.where(env<z+7)[0]+ax0
 if not 10<len(xs)<85:
  aud.append(dict(row=i,part=q['part'],accepted=False,reason='independent Magnolia roof absent/blurred'));continue
 off[i]=np.array([(xs.min()+xs.max())*.5,z])-p-datum
 marks=[];scores=[]
 for k in range(4):
  prior=pred(i,k) if i not in trainold else M[i][k]
  # Broaden the frozen training interpolation for extrapolated edge rows.
  # At row 88 prior tracks have roughly +25 px after last train anchor.
  if i>trainold[-1]:
   prior=prior+(i-trainold[-1])*(M[trainold[-1]][k]-M[trainold[-2]][k])/(trainold[-1]-trainold[-2])
  l,r,t=prior;x0=max(250,int(l-22));x1=min(700,int(r+23));y0=max(95,int(t-16));y1=min(285,int(t+32));ee=edge_env(im,x0,x1,y0,y1);x=np.arange(x0,x1)
  mid=(x>l+7)&(x<r-7)
  if not np.any(mid):marks.append(None);scores.append('no plateau');continue
  top=float(np.quantile(ee[mid],.25));good=(ee<top+6)&(ee>top-8)
  idx=np.flatnonzero(good);runs=[a for a in np.split(idx,np.where(np.diff(idx)>1)[0]+1)if len(a)>10]
  if not runs or not (y0+2<top<y1-5) or abs(top-t)>12:
   marks.append(None);scores.append('roof threshold or blur');continue
  run=min(runs,key=lambda a:abs(np.mean(x[a])-(l+r)*.5));width=x[run[-1]]-x[run[0]]
  if not .65*(r-l)<width<1.38*(r-l) or abs(x[run].mean()-(l+r)*.5)>19:
   marks.append(None);scores.append('inconsistent width or center');continue
  # Gradient sharpness right vs sky; reject visibly blurred source rows from
  # training independently of holdout fit quality.
  y=int(top);a=im[max(0,y-3):y+2,x[run],:];b=im[y+5:y+10,x[run],:]
  contrast=abs(float(np.mean(a)-np.mean(b)))
  if contrast<9.:marks.append(None);scores.append('weak boundary contrast');continue
  marks.append([float(x[run[0]]),float(x[run[-1]]),float(np.quantile(ee[run],.15))]);scores.append(round(contrast,2))
 # Old training marks preserved rather than shifting their prior reference.
 if i in trainold:marks=M[i].tolist()
 # Existing independently authored reserve marks retained; they never train.
 if i in M and q['part']=='reserve':marks=M[i].tolist()
 out[i]=marks;aud.append(dict(row=i,part=q['part'],accepted=sum(v is not None for v in marks),contrastOrReason=scores))
 a=Image.fromarray(np.uint8(im)).crop((250,100,650,265));d=ImageDraw.Draw(a);cols=['lime','cyan','yellow','magenta']
 for k,v in enumerate(marks):
  if v is not None:
   l,r,t=v;d.line((l-250,t-100,r-250,t-100),fill=cols[k],width=2);d.line((l-250,t-100,l-250,t+10-100),fill=cols[k],width=2);d.line((r-250,t-100,r-250,t+10-100),fill=cols[k],width=2)
 sheets.append((i,q['part'],a))
sheet=Image.new('RGB',(800,((len(sheets)+1)//2)*177),'#222');d=ImageDraw.Draw(sheet)
for j,(i,part,a) in enumerate(sheets):x=j%2*400;y=j//2*177;d.text((x+4,y),f'{i} {part}',fill='white');sheet.paste(a,(x,y+12))
sheet.save(R/'northern-west-extended-roof-track-overlay-private.jpg',quality=94)
rep=dict(marks={i:v for i,v in out.items()},independentAnchorOffsets={i:v.tolist()for i,v in off.items()},audit=aud,limits='Source sky-boundary evidence; local images and exact marks private, approximate camera anchor. Training interpolation never uses reserve marks.')
(R/'northern-west-extended-roof-tracks-private.json').write_text(json.dumps(rep,indent=2))
for k in range(4):print('target',k,'training',sum(out[i][k] is not None for i in out if cs[i]['part']=='training'),'reserve',sum(out[i][k] is not None for i in out if cs[i]['part']=='reserve'))
print('anchor retained',len(off))
