"""Do not force a cross-station merge when 1146 has no qualified bridge.
Retain each independently registered local pavement region only where at
least two same-station source images agree; conflicting overlap is removed.
This still yields fixed geometric planar appearance from real photos, but
requires independent registered source checks before selection. No inpaint.
"""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/public-day-ground-1146');out=p/'local-consensus-1147';out.mkdir(exist_ok=True);r=json.load(open(p/'report-1146-public.json'));E=r['allPairwiseFits'];step=r['gridM'];T={0:np.eye(3),3:np.eye(3)}
for i,j in [(1,0),(2,1),(4,3)]:
 e=next(q for q in E if q['from']==i and q['to']==j);assert e['qualified'];T[i]=T[j]@np.vstack([e['A'],[0,0,1]])
# Image 5 rejected by both same-station registrations. Do not force it.
V={}
for i,A in T.items():
 im=np.asarray(Image.open(p/f'ortho-{i}-private.png').convert('RGBA'));h,w=im.shape[:2];rgb=cv2.warpAffine(im[...,:3],A[:2],(w,h),flags=cv2.INTER_LINEAR);mask=cv2.warpAffine(im[...,3],A[:2],(w,h),flags=cv2.INTER_NEAREST)>127;mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'))>0;V[i]=(rgb.astype('f4')/255,mask)
def local(ids):
 rgb=np.stack([V[k][0] for k in ids]);a=np.stack([V[k][1] for k in ids]);s=a.sum(0);total=np.zeros((h,w),'f4');good=np.zeros((h,w),'u1');best=np.zeros((h,w,3),'f4');bestErr=np.full((h,w),1e6,'f4')
 for i in range(len(ids)):
  for j in range(i+1,len(ids)):
   e=abs(rgb[i]-rgb[j]).mean(-1);ok=a[i]&a[j]&(e<.07);choose=ok&(e<bestErr);best[choose]=rgb[i][choose];bestErr[choose]=e[choose];good|=ok;total+=ok
 return best,good>0,bestErr,s
A,a,eA,nA=local([0,1,2]);B,b,eB,nB=local([3,4]);both=a&b;e=abs(A-B).mean(-1);conflict=both&(e>.055);a&=~conflict;b&=~conflict
# Do not pretend an unqualified bridge is true registration. If the two
# station patches overlap in current geometry, use A as fixed anchor
# in that overlap only if already compatible color; never blend seams.
chosenB=b&~a;ok=a|b;color=np.where(a[...,None],A,B);alpha=np.uint8(np.where(ok,255,0));im=np.dstack([np.uint8(np.clip(color*255+.5,0,255)),alpha]);im[~ok]=0
Image.fromarray(im).save(out/'observed-local-day-ground-1147-private.png')
# Per-station masks retained explicitly for later re-registration.
for k,rgb,m in [('A',A,a),('B',B,b)]:
 z=np.dstack([np.uint8(np.clip(rgb*255+.5,0,255)),np.uint8(m)*255]);z[~m]=0;Image.fromarray(z).save(out/f'station-{k}-1147-private.png')
ys,xs=np.where(ok);assert len(xs)>0;lo=(max(0,xs.min()-20),max(0,ys.min()-20));hi=(min(w,xs.max()+20),min(h,ys.max()+20));im=im[lo[1]:hi[1],lo[0]:hi[0]];Image.fromarray(im).save(out/'observed-local-day-ground-1147-crop-private.png')
pr=Image.new('RGB',(960,450),'#222');dr=ImageDraw.Draw(pr)
for j,(lab,rgb,m) in enumerate([('Station A independent consensus',A,a),('Station B independent consensus',B,b),('Conflicting overlap removed',color,ok)]):
 im0=np.uint8(np.where(m[...,None],rgb*255,0))[lo[1]:hi[1],lo[0]:hi[0]];q=Image.fromarray(im0);q.thumbnail((320,420));pr.paste(q,(j*320,0));dr.text((j*320+3,424),lab,fill='white')
pr.save(out/'local-ground-1147-proof-private.jpg',quality=95)
report={'gridM':step,'boundsXZ':r['boundsXZ'],'cropIndexBounds':[int(v) for v in lo+hi],'qualifiedStationASources':[0,1,2],'qualifiedStationBSources':[3,4],'excludedSource':5,'stationAObservedM2':float(a.sum()*step**2),'stationBObservedM2':float(b.sum()*step**2),'overlapRemovedConflictM2':float(conflict.sum()*step**2),'crossStationCompatibleColorButUnregisteredM2':float((both&~conflict).sum()*step**2),'totalObservedM2':float(ok.sum()*step**2),'sameStationAgreementThresholdRGB':.07,'crossStationConflictThresholdRGB':.055,'limits':'Same-station photo consistency and source-plane registration only; cross-station geometric bridge failed qualification. Keep conflicting overlap transparent and same-station patches explicit. Source colors actual, no extrapolation; geographic alignment remains approximate and independent source/actual scene test required.'}
(out/'report-1147-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
