"""Native multiview dusk wall texture from the actual measured roadside
retaining face; conservative visible stone-only sample masks remove rail,
signs, display, people and ground. Independent whole-source reserves excluded."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from scipy.signal import find_peaks
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];F=K[0,0];cc=K[:2,2];p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal']);u0,u1=D['leftU'],D['rightU'];y0=D['groundCandidate'];y1=max(D['leftTop'],D['rightTop']);density=185
W=int(np.ceil((u1-u0)*density));H=int(np.ceil((y1-y0)*density));Uu,Yy=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y1-(np.arange(H)+.5)/H*(y1-y0));P=p+Uu[...,None]*U;P[...,1]=Yy;top=D['leftTop']+(Uu-u0)/(u1-u0)*(D['rightTop']-D['leftTop']);inside=(Yy<=top)&~((Uu>D['openingLeftU'])&(Uu<D['openingRightU'])&(Yy<D['openingTop'])&(Yy>D['openingBottomCandidate']))
# Actual source-only visible wall polygons, handrail foreground omitted.
polys={62:[[716,580],[870,558],[870,648],[840,648],[793,623],[742,601]],65:[[586,634],[856,580],[854,849],[833,852],[811,823],[740,790],[681,731],[626,679]],67:[[795,826],[1208,672],[1209,1178],[1160,1160],[1035,1045],[912,944],[849,881]]}
raw=[];masks=[];stats=[]
for i,poly in polys.items():
 im=cv2.imread(str(O/f'local-canopy-source{i}-private.jpg'));h,w=im.shape[:2];mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.array(poly,np.int32)],255)
 for lab,r in S.items():
  ps=np.array(r['observations'][str(i)],np.int32);cut=np.zeros_like(mask);cv2.fillPoly(cut,[ps],255);cut=cv2.dilate(cut,np.ones((9,9),np.uint8));mask[cut>0]=0
 # The inset is a real separate opening. Reject warm/saturated/blue bright
 # panels/people as well as remaining dark powder-coated handrail samples.
 B,G,Rr=im.astype(np.float32).transpose(2,0,1);lum=(B+G+Rr)/3;span=np.max(im,axis=2).astype(float)-np.min(im,axis=2)
 mask[(lum<44)|(lum>205)|(span>49)]=0;mask=cv2.erode(mask,np.ones((3,3),np.uint8))
 co=(P-C[i])@A.T;uv=co[...,:2]/co[...,2,None]*F+cc;x=uv[...,0].astype(np.float32);y=uv[...,1].astype(np.float32)
 col=cv2.remap(im,x,y,cv2.INTER_LINEAR).astype(np.float32);m=(cv2.remap(mask,x,y,cv2.INTER_NEAREST)>180)&inside&(co[...,2]>0)
 raw.append(col);masks.append(m);stats.append({'row':i,'visibleStoneTexels':int(m.sum())})
B=np.stack(raw);V=np.stack(masks);med=np.nanmedian(np.where(V[...,None],B,np.nan),axis=0);delta=np.nanmean(abs(B-med[None]),axis=3);valid=V&(delta<18);count=valid.sum(0);obs=(count>=2)&inside
# Blend only mutually consistent source colors with at least two supports.
col=np.divide((B*valid[...,None]).sum(0),np.maximum(count[...,None],1));source=np.where(obs[...,None],col,0)
# Small gaps nearest supported source only, no extended baked people.
distance,ij=distance_transform_edt(~obs,return_indices=True);bounded=(distance<18)&inside;source[bounded&~obs]=source[ij[0][bounded&~obs],ij[1][bounded&~obs]]
alpha=np.uint8(np.clip(1-(distance-3)/15,0,1)*255);alpha[~inside]=0;atlas=np.dstack([np.uint8(np.clip(source,0,255)),alpha]);cv2.imwrite(str(O/'stairwell-display-wall-observed-native-private.png'),atlas)
# Evaluate measured dominant horizontal slab courses only from observed strip.
lum=np.sum(col*[.0722,.7152,.2126],axis=2);g=np.abs(np.diff(lum,axis=0));sel=obs[1:]&obs[:-1];score=np.sum(g*sel,axis=1)/np.maximum(sel.sum(1),1);score=cv2.GaussianBlur(score[:,None].astype('float32'),(1,7),1.2)[:,0];peaks,props=find_peaks(score,distance=int(.20*density),prominence=.7);peaks=peaks[(peaks>15)&(peaks<H-15)]
rep={'limits':'Actual measured front wall geometry, three native training sources, explicit visibility masks (including actual logo/display and real inset), >=2 color corroboration required. Bounded fill <0.10m, unobserved areas require physical material not direct photo.','atlasDimensions':[W,H],'observedTexels':int(obs.sum()),'observedAreaM2':float(obs.sum()/density**2),'boundedFillTexels':int((bounded&~obs).sum()),'totalWallAreaM2':float(inside.sum()/density**2),'horizontalSeamCandidatesMFromTop':(peaks/density).tolist(),'sourceStats':stats}
(O/'stairwell-display-wall-observed-atlas-public.json').write_text(json.dumps(rep,indent=2));(O/'stairwell-display-wall-atlas-bounds-private.json').write_text(json.dumps({'u0':u0,'u1':u1,'y0':y0,'y1':y1}));print(rep,flush=True)
