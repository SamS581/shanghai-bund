"""Three actual training/day photographs show a rectangular maintenance
access panel, with small round latch, on the real granite pier. Rectify
only the visible front plane and measure normalized panel placement.
No whole-photo appearance reserve used. Repeated pier details inferred."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'near-lamp-stone-1320/access-panel-1328';d.mkdir(exist_ok=True)
# Manual observations on enlarged ungridded 480px-wide clips, mapped back
# to actual native pixels by recorded original crop size/origin.
O={
3:{'box':[850,640,1020,790],'front':[[105,53],[361,66],[363,342],[104,286]],'panel':[[140,139],[314,169],[315,307],[139,264]],'latch':[225,214]},
4:{'box':[930,640,1090,800],'front':[[94,64],[408,82],[414,401],[95,332]],'panel':[[138,164],[347,193],[349,355],[139,312]],'latch':[242,249]},
5:{'box':[1100,670,1320,850],'front':[[95,61],[415,87],[426,373],[99,293]],'panel':[[146,147],[367,186],[370,333],[149,275]],'latch':[245,225]}}
rows=[];rectified=[];proof=Image.new('RGB',(1200,450),'#222');dr=ImageDraw.Draw(proof)
for i,(k,o) in enumerate(O.items()):
 im=Image.open(p/f'north-day-{k}.png-private.bin').convert('RGB');I=np.asarray(im);x0,y0,x1,y1=o['box'];f=(x1-x0)/480;native=lambda x:np.asarray(x,dtype='f4')*f+[x0,y0]
 front=native(o['front']).astype('f4');panel=native(o['panel']).astype('f4');latch=native([o['latch']]).astype('f4')
 dest=np.array([[0,0],[399,0],[399,399],[0,399]],'f4');H=cv2.getPerspectiveTransform(front,dest);warp=cv2.warpPerspective(I,H,(400,400),flags=cv2.INTER_CUBIC);uv=cv2.perspectiveTransform(panel[None,:,:],H)[0]/399;lu=cv2.perspectiveTransform(latch[None,:,:],H)[0,0]/399
 rectified.append(warp.astype('f4')/255);im=Image.fromarray(warp);g=ImageDraw.Draw(im);g.line([tuple(x*399) for x in np.r_[uv,uv[:1]]],fill='cyan',width=2);g.ellipse((lu[0]*399-4,lu[1]*399-4,lu[0]*399+4,lu[1]*399+4),outline='orange',width=2);proof.paste(im,(i*400,0));dr.text((i*400+3,410),f"training {k} front rectification",fill='white')
 row={'sourceIndex':k,'panelLeftTopNormalized':uv[0].tolist(),'panelRightTopNormalized':uv[1].tolist(),'panelRightBottomNormalized':uv[2].tolist(),'panelLeftBottomNormalized':uv[3].tolist(),'latchNormalized':lu.tolist(),'panelNormalizedBounds':[float(np.mean(uv[[0,3],0])),float(np.mean(uv[[1,2],0])),float(np.mean(uv[[0,1],1])),float(np.mean(uv[[2,3],1]))]};rows.append(row);print(row,flush=True)
bounds=np.median([q['panelNormalizedBounds'] for q in rows],axis=0);latch=np.median([q['latchNormalized'] for q in rows],axis=0);rep={'rows':rows,'medianPanelBoundsNormalized':bounds.tolist(),'medianLatchNormalized':latch.tolist(),'limits':'Same pier front geometry in three training photos; normalized rectangular access door and circular latch. Approximate manual perspective rectification, no surveyed groove width/depth; repeated detail on same fixture style is inferred.'};(d/'access-panel-1328-public.json').write_text(json.dumps(rep,indent=2));proof.save(d/'access-panel-1328-proof-private.jpg',quality=94)
# Remove broad source exposure variation; use only relative observed stone
# variations, not baked lighting or the measured access-panel seam itself.
from scipy.ndimage import gaussian_filter
C=np.stack(rectified);C=np.where(C<=.04045,C/12.92,((C+.055)/1.055)**2.4);C=C/np.maximum(np.median(C,axis=(1,2),keepdims=True),.02)
med=np.median(C,axis=0);blur=gaussian_filter(med,(20,20,0));ratio=np.clip(med/np.maximum(blur,.1),.78,1.22);Y,X=np.mgrid[:400,:400]/399.;a,b,c,e=bounds
seam=((abs(X-a)<.02)|(abs(X-b)<.02))&(Y>c-.02)&(Y<e+.02);seam|=((abs(Y-c)<.02)|(abs(Y-e)<.02))&(X>a-.02)&(X<b+.02);seam|=((X-latch[0])**2+(Y-latch[1])**2)<.024**2
detail=.5*(1+.75*(ratio-1));detail[seam]=.5;Image.fromarray(np.uint8(np.clip(detail,0,1)*255+.5)).save(d/'pier-relative-detail-1328.png');print(rep,flush=True)
