"""Measured middle heritage-side vegetation cells from native prepared training
depth and semantics. Two independent views per 0.25m cell, no held-out fit.
No inference of actual species or exact individual leaves/trunks."""
import zipfile,io,json,numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T
G=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text()) for r in ('third','fourth')];V=np.concatenate([np.array(q['vertices']).reshape(-1,31,3)for q in G]);S=np.concatenate([np.linspace(q['stationStart'],q['stationEnd'],len(q['vertices'])//31)for q in G]);edge=V[:,-1];side=edge[:,:2]-V[:,0,:2];side/=np.linalg.norm(side,axis=1,keepdims=True);tree=cKDTree(edge[:,:2]);centerTree=cKDTree(V[:,15,:2]);world=[];rows=[];color=[]
for row,q in enumerate(P):
 if q['role']!='train':continue
 _,ci=centerTree.query(C[row,:2]);ifcam=S[ci]
 if not 195<ifcam<320:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read('depth/'+id+'.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];L=np.asarray(Image.open(io.BytesIO(Z.read('train/'+id+'-labels.png'))));lh,lw=L.shape;sem=L[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 I=np.asarray(Image.open(io.BytesIO(Z.read('train/'+id+'-rgb.webp'))).convert('RGB'));ih,iw=I.shape[:2];Q=I[np.minimum((yu+.5)/h*ih,ih-1).astype(int),np.minimum((xu+.5)/w*iw,iw-1).astype(int)]
 ok=(sup>=2)&(dep>2.5)&(dep<42)&(sem==8);theta=((xu[ok]+.5)/w-.5)*2*np.pi;e=(.5-(yu[ok]+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);W=(np.asarray(q['cameraLocalM'])+ray@np.asarray(q['rotationCameraToWorld']).T*dep[ok,None])@B.T
 dd,k=tree.query(W[:,:2]);lat=((W[:,:2]-edge[k,:2])*side[k]).sum(-1);height=W[:,2]-edge[k,2];good=(S[k]>220)&(S[k]<290)&(lat>-2.0)&(lat<16)&(height>1.4)&(height<17)&(dd<19)&(abs(S[k]-ifcam)<33)
 world.append(W[good]);rows.append(np.full(good.sum(),row,np.int16));color.append(Q[ok][good])
a=np.concatenate(world);r=np.concatenate(rows);c=np.concatenate(color);step=.25;key=np.floor(a/step).astype(np.int32);K,ix=np.unique(key,axis=0,return_inverse=True);count=np.bincount(ix);n=len(K);pairs=np.unique(np.c_[ix,r],axis=0);views=np.bincount(pairs[:,0],minlength=n);mean=np.stack([np.bincount(ix,weights=a[:,k],minlength=n)/count for k in range(3)],1);rgb=np.stack([np.bincount(ix,weights=c[:,k],minlength=n)/count for k in range(3)],1);ok=(count>=3)&(views>=2)
Q=mean[ok];_,k=tree.query(Q[:,:2]);lat=((Q[:,:2]-edge[k,:2])*side[k]).sum(-1);height=Q[:,2]-edge[k,2];station=S[k];cols=rgb[ok];np.savez_compressed(R/'original-corridor-middle-canopy-cells-private.npz',world=Q.astype(np.float32),station=station,lateralFromEdgeM=lat,heightAboveDeckEdgeM=height,views=views[ok],counts=count[ok],rgb=cols.astype(np.uint8))
stats=[]
for lo in np.arange(220,290,5):
 t=(station>=lo)&(station<lo+5)
 if not t.any():continue
 stats.append(dict(bandIndex=int((lo-220)/5),cells=int(t.sum()),medianHeightM=float(np.median(height[t])),topHeight90M=float(np.quantile(height[t],.9)),medianLateralM=float(np.median(lat[t])),medianRGB=np.median(cols[t],axis=0).tolist(),color90=np.quantile(cols[t],.9,axis=0).tolist()))
# Physical depth cell profile, not a render. Visual source support only.
im=Image.new('RGB',(840,336),'#222');d=ImageDraw.Draw(im)
for s,l,h,col in zip(station,lat,height,cols):
 x=int((s-220)/70*840);y=int(310-h/17*300);d.point((x,y),fill=tuple(np.clip(col*1.5,0,255).astype(int)))
for k in range(15):
 x=k*60;d.line((x,0,x,320),fill='#777',width=1);d.text((x+3,4),str(k*5)+'m',fill='white')
im.save(R/'original-corridor-middle-canopy-cells-profile-private.jpg',quality=93)
report=dict(trainingSourceRows=len(set(r)),rawRecords=len(a),crossSupportedCells=len(Q),medianViews=float(np.median(views[ok])),voxelM=step,medianSourceRGB=np.median(cols,axis=0).tolist(),heightQuantilesM=np.quantile(height,[.1,.25,.5,.75,.9]).tolist(),bands=stats,limits='Depth-correlated vegetation cell evidence only, canopy form incomplete; source RGB contains illumination, not calibrated reflectance. Heldout photos excluded.')
(R/'original-corridor-middle-canopy-cells-audit-private.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k!='bands'});print([(q['bandIndex'],q['cells'],round(q['topHeight90M'],1),q['medianRGB'])for q in stats])
