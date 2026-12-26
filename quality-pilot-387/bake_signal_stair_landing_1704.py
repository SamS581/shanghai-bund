"""Project only manually isolated static landing pavement pixels onto the
provisional physical plane. No moving people, water, rails or source65 colors.
Multi-source corroboration tracked independently of single-source support.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-east-bank-rail-extension-candidate';S=J/'signal-stair-coherent-1703';O=J/'signal-stair-landing-color-1704';O.mkdir(exist_ok=True)
d=json.load(open(S/'stair-fit-1703-public.json'));t=d['topWarningStripe'];g=d['connectedGuardFit'];P=np.array(t['farObservedXYZ']);Q=np.array(t['nearObservedXYZ']);axis=np.array(g['axis']);side=(Q-P)/np.linalg.norm(Q-P);side[1]=0;side/=np.linalg.norm(side);width=np.linalg.norm(Q-P);length=g['commonEndM'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# polygon coordinates of visible bare landing from private source crops,
# chosen before reserve65 evaluation. Keep a 3px erosion at rails/curbs.
polygons={66:[(475,732),(895,712),(895,726),(500,744)],67:[(40,784),(400,768),(400,798),(40,814)],68:[(9,819),(245,808),(245,854),(9,869)]}
W,H=round(length*160),round(width*160);yy,xx=np.mgrid[:H,:W];ww=P[None,None,:]+(xx[:,:,None]+.5)/W*length*axis+(yy[:,:,None]+.5)/H*width*side;ww[:,:,1]=t['Y']
sumc=np.zeros((H,W,3));sumw=np.zeros((H,W));n=np.zeros((H,W),'u1');samples=[];weights=[];counts=[]
for i,poly in polygons.items():
 im=np.asarray(Image.open(A/f'source{i}-east-photo-private.jpg').convert('RGB'))/255
 m=Image.new('L',(900,900));ImageDraw.Draw(m).polygon(poly,fill=255);dist=distance_transform_edt(np.array(m)>0)
 v=ww-C[i];dep=v@f;x=449.5+600*(v@r)/dep;z=449.5-600*(v@u)/dep
 dd=map_coordinates(dist,[z,x],order=1,mode='constant',cval=0.)
 ok=(dd>3)&(dep>0)&(x>1)&(x<899)&(z>1)&(z<899)
 col=np.stack([map_coordinates(im[:,:,k],[z,x],order=1,mode='constant',cval=0.)for k in range(3)],-1)
 weight=np.clip((dd-3)/4,0,1)*np.clip((C[i,1]-ww[:,:,1])/np.maximum(np.linalg.norm(v,axis=-1),1),.04,1)*ok
 n+=ok;samples.append(col);weights.append(weight);counts.append({'source':i,'observedTexels':int(ok.sum())})
Acol=np.stack(samples);Wgt=np.stack(weights);avg=(Acol*Wgt[:,:,:,None]).sum(0)/np.maximum(Wgt.sum(0)[:,:,None],1e-8)
diff=np.max(abs(Acol-avg[None,:,:,:]),axis=-1);agree=(Wgt>0)&(diff<.115);strong=agree.sum(0)>=2
weight=np.where(strong,.82,np.where(n>=1,.52,0.))*np.clip(Wgt.sum(0)/.12,0,1)
# If multiple images disagree, suppress them, not hallucinate missing texture.
weight=np.where((n>=2)&(~strong),.10*weight,weight)
rgba=np.dstack([np.clip(avg,0,1),np.clip(weight,0,1)]);Image.fromarray(np.uint8(rgba*255+.5)).save(O/'landing-source-color-private.png')
Image.fromarray(np.uint8(np.clip(n,0,3)*85)).save(O/'landing-source-count-private.png')
rep={'W':W,'H':H,'lengthM':length,'widthM':width,'trainSourcePolygons':polygons,'sourceCounts':counts,'singleTexels':int((n==1).sum()),'multipleTexels':int((n>=2).sum()),'corroboratedTexels':int(strong.sum()),'alphaSupportedTexels':int((weight>.12).sum()),'source65Excluded':True,'limits':'Visual texture candidate on provisional physical floor, manual visible pavement masks, no assumed missing source coverage, no reflectance calibration. Single-source lower weight, disagreement suppressed.'}
(O/'landing-color-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
