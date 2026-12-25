"""Add physically modeled leaf density only on directly supported
northern opacity-core neighborhoods with strict green observed color.
Source RGB from vertices' nearest observed training foliage. No use of
holdouts; leaf positions/shape inferred inside the measured neighborhood."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');d=p/'north-canopy-606';D=np.load(p/'north-canopy-589/canopy-core-private.npz');A=np.load(d/'assignment-private.npz');rng=np.random.default_rng(775);V=D['vertices'];F=D['quads'];R=D['observedRGB'];depth=D['nearestDepthM'];Q=R[F].mean(1);D0=np.median(depth[F],axis=1);ok=(D0<.35)&(Q[:,1]>Q[:,0]*.88)&(Q[:,1]>Q[:,2]*1.08)&(Q.max(1)<.40)
pos=[];rgb=[];norm=[];scale=[]
for i in np.where(ok)[0]:
 P=V[F[i]];N=np.cross(P[1]-P[0],P[3]-P[0]);N/=max(np.linalg.norm(N),1e-8);k=14 if A['assignment'][i]<0 else 8
 u=rng.uniform(.06,.94,k);v=rng.uniform(.06,.94,k);W=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],axis=1);C=W@P+N[None]*rng.uniform(-.07,.045,(k,1))+rng.normal(0,.014,(k,3));J=np.clip(W@R[F[i]],0,1);J=np.uint8(J*255);pos.append(C);rgb.append(J);norm.append(np.repeat(N[None],k,axis=0));scale.append(rng.uniform(.065,.13,k))
P=np.concatenate(pos);C=np.concatenate(rgb);N=np.concatenate(norm);s=np.concatenate(scale)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);margin=np.interp(P[:,2],E[:,0],E[:,1])+np.interp(P[:,2],E[:,0],E[:,2])-P[:,0];assert margin.min()-s.max()>.2
np.savez_compressed(d/'physical-leaf-centers-775-private.npz',positions=P.astype('f4'),rgb=C,normals=N.astype('f4'),lengthM=s.astype('f4'));rep={'additionalPhysicalLeafCenters':len(P),'eligibleObservedCoreFaces':int(ok.sum()),'previousUnassignedFacesWithNearbyObservedGreen':int((ok&(A['assignment']<0)).sum()),'medianFaceDepthResidualM':float(np.median(D0[ok])),'minWestOfEnvelopeM':float(margin.min()-s.max()),'limits':'Supplement 765 using conservative directly supported neighboring 3D core faces and nearest measured training foliage color; actual leaves and precise interior volume inferred. No source texture grid. Needs independent/translated actual tests.'};(d/'leaf-centers-775-public.json').write_text(json.dumps(rep,indent=2));print(rep)
