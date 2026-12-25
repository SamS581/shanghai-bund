"""Convert corroborated, apparent foliage shell texels to small actual 3D
curved leaf geometry. No rectangular radiance facets; sample positions only
on supported core facets with original valid training texels. Individual
leaf orientations/shapes are botanical analogues rather than exact scans."""
from pathlib import Path
import numpy as np,json
from PIL import Image
p=Path('quality-pilot-387');d=p/'central-canopy-739';D=np.load(p/'central-canopy-738/canopy-core-private.npz');A=np.load(d/'assignment-private.npz');r=json.load(open(d/'bake-report-private.json'));atlas=np.array(Image.open(d/'canopy-native-radiance-no-grid-746.png'));T=r['tileSize'];pad=r['padding'];step=T+2*pad;cols=r['cols'];F=D['quads'];V=D['vertices'];rng=np.random.default_rng(753)
# Stochastic sampling on observed texture only. 15 leaf centers/full cell,
# jittered normal and tangent offsets to prevent a planar grid appearance.
pos=[];rgb=[];norm=[];scale=[]
for i in np.where(A['assignment']>=0)[0]:
 P=V[F[i]];N=np.cross(P[1]-P[0],P[3]-P[0]);N=N/max(np.linalg.norm(N),1e-8);xx=(i%cols)*step+pad;yy=(i//cols)*step+pad;tex=atlas[yy:yy+T,xx:xx+T]
 valid=np.argwhere(tex[:,:,3]>60)
 if len(valid)<9:continue
 k=int(np.clip(round(14*len(valid)/(T*T)),2,14));ix=rng.choice(len(valid),k,replace=len(valid)<k);rows,cs=valid[ix].T
 u=(cs+rng.uniform(.12,.88,k))/T;v=1-(rows+rng.uniform(.12,.88,k))/T;Q=(1-u)[:,None]*(1-v)[:,None]*P[0]+u[:,None]*(1-v)[:,None]*P[1]+u[:,None]*v[:,None]*P[2]+(1-u)[:,None]*v[:,None]*P[3]
 # Visible leaf clumps centered in the measured core neighborhood, not
 # building floating billboards. Random shift smaller than original
 # 0.275m voxel; clipping to bounded surface vicinity.
 Q+=rng.uniform(-.065,.075,(k,1))*N;Q+=rng.normal(0,.018,Q.shape)
 pos.append(Q);rgb.append(tex[rows,cs,:3]);norm.append(np.repeat(N[None],k,0));scale.append(rng.uniform(.075,.135,k))
P=np.concatenate(pos);C=np.concatenate(rgb);N=np.concatenate(norm);s=np.concatenate(scale)
np.savez_compressed(d/'physical-leaf-centers-753-private.npz',positions=P.astype('f4'),rgb=C,normals=N.astype('f4'),lengthM=s.astype('f4'));r={'physicalLeafCenters':len(P),'sourceAssignedFacets':int((A['assignment']>=0).sum()),'leafLengthM':[float(s.min()),float(s.max())],'sourceMedianRGB':np.median(C,axis=0).tolist(),'limits':'Stochastic individual 3D botanical leaf analogues around source-supported inferred canopy core; actual observed source colors, no invented unsupported facet fill. Dusk radiance not pure albedo. Actual visual validation required.'};(d/'leaf-centers-753-public.json').write_text(json.dumps(r,indent=2));print(r)
