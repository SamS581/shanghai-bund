"""Fit a bounded scenic vegetation band to mapped far-bank line and three
calibrated training photographs from the west shore. Individual positions,
crown sizes and species are inferred from source agreement, not a botanical
survey. This is only distant scenery, not a new navigable region.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json
from scipy.ndimage import binary_opening,binary_closing,distance_transform_edt
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-far-bank-planting-1671';O.mkdir(exist_ok=True)
data=np.load('/tmp/1671-far-bank.npz'); # exported from exact existing bank walk strip in base959
V=data['walk_V'];edge=V[1::2] # inner landward edge
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
delta=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ']);f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
W,H,F=900,600,600
def project(q,c):
    q=q-np.asarray(c);d=q@f
    if d<=0:return None
    return np.array([W/2-.5+F*(q@r)/d,H/2-.5-F*(q@u)/d])
def xyz(v):return np.array([v[0],v[2],-v[1]])
ims={i:np.asarray(Image.open(J/'signal-river-source-reference-1669'/f'source{i}-river-private.jpg').convert('RGB')).astype('f4') for i in(62,65,70)}
masks={}
for i,a in ims.items():
    rr,gg,bb=a.transpose(2,0,1);gray=a.mean(2)
    # Actual observed dark olive/green area; avoid gold or gray facades.
    good=(gg>rr*1.025)&(gg>bb*1.025)&(gray>12)&(gray<120)
    good[:328]=0;good[368:]=0
    good=binary_closing(good,structure=np.ones((2,2)))
    masks[i]=good
s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(edge[:,:2],axis=0),axis=1))]
candidates=[]; rejected=0
for z in np.arange(0,s[-1],7.5):
    x=np.array([np.interp(z,s,edge[:,k])for k in range(3)])
    # inward bank side approximated by mapped eastward land geometry;
    # crown center offsets from 2 to 14m beyond walk strip.
    best=None
    for offset in (3,8,13):
      for height in(3.5,5.,6.5,8.):
        root=x.copy();root[0]+=offset;root[2]=-3.315
        center=root+[0,0,height*.68]
        supports=[]
        for i,a in ims.items():
            uv=project(xyz(center),C[i]);top=project(xyz(root+[0,0,height]),C[i]);base=project(xyz(root+[0,0,height*.28]),C[i])
            if uv is None or top is None:continue
            px,py=uv;rad=max(2,int(round(height*F/(np.linalg.norm(xyz(center)-C[i]))*.65)))
            x0,x1=max(0,int(px-rad)),min(W,int(px+rad+1));y0,y1=max(0,int(top[1]-1)),min(H,int(base[1]+2))
            if x1<=x0 or y1<=y0:continue
            m=masks[i][y0:y1,x0:x1];ratio=float(m.mean())
            if m.sum()>=4 and ratio>=.24:
                col=np.median(a[y0:y1,x0:x1][m],0);supports.append((i,ratio,col.tolist(),[float(px),float(py)]))
        if len(supports)<2:continue
        score=np.mean([q[1]for q in supports])+.08*len(supports)-.01*offset/5
        if best is None or score>best['score']:
            best={'positionBlender':root.tolist(),'heightM':height,'offsetM':offset,'score':score,'support':supports,'sourceColorRGB':np.median([q[2]for q in supports],0).tolist(),'bankStationM':float(z)}
    if best is not None:candidates.append(best)
    else:rejected+=1
rep={'realMappedBankLineLengthM':float(s[-1]),'crownCandidates':len(candidates),'unsupportedCandidates':rejected,'twoCamera':sum(len(q['support'])==2 for q in candidates),'threeCamera':sum(len(q['support'])==3 for q in candidates),'candidateHeightRangeM':[min(q['heightM']for q in candidates),max(q['heightM']for q in candidates)]if candidates else [],'limits':'Source-informed dark green band in three training crops, independent-photo validation not yet performed. Individual tree shapes and crown positions are estimates along mapped waterfront, not a survey. No walkable Pudong extension.'}
(O/'far-bank-planting-public.json').write_text(json.dumps(rep,indent=2))
(O/'far-bank-crowns-private.json').write_text(json.dumps(candidates,indent=2))
# Diagnostic actual photo crops with inferred projected crown centers.
from PIL import ImageDraw
for i,a in ims.items():
    im=Image.fromarray(np.uint8(a));dr=ImageDraw.Draw(im)
    for q in candidates:
        for si,score,col,uv in q['support']:
            if si==i:dr.ellipse((uv[0]-2,uv[1]-2,uv[0]+2,uv[1]+2),outline=(238,255,63))
    im.save(O/f'source{i}-projected-crowns-private.jpg',quality=93)
print(json.dumps(rep,indent=2))
