"""Read-only existing low hedge source projection sample."""
import bpy,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';o=bpy.data.objects['1718 detailed source-fit six shrub crowns'];P=np.array([list(o.matrix_world@v.co)for v in o.data.vertices]);Q=P[:,[0,2,1]];Q[:,2]*=-1;r=np.random.default_rng(2003);Q=Q[r.choice(len(Q),min(20000,len(Q)),replace=False)];np.savez_compressed(R/'northern-existing-hedge-samples-private.npz',points=Q);print('hedge samples',len(Q),flush=True)
