"""Inspect the actual cap mesh's projected top centerline in fixed independent
camera geometry. No source colors or withheld traces used in reconstruction."""
import bpy,json,numpy as np,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';cases={q['label']:q for q in json.load(open(p/'rail-holdout-493/cases-private.json'))};variant=sys.argv[sys.argv.index('--')+1];o=bpy.data.objects['solid continuous rail cap'];a=np.array([o.matrix_world@v.co for v in o.data.vertices]);z=-a[:,1];P=[]
# collect center of the top vertices at each actual mesh station
for zi in np.arange(z.min(),z.max(),.10):
 v=a[np.abs(z-zi)<.085]
 if not len(v):continue
 v=v[v[:,2]>v[:,2].max()-.014];v=v.mean(0);P.append([v[0],v[2],-v[1]])
P=np.array(P);out={}
for k in ['142.73-holdout','163.88-holdout','247.60-holdout','49.75-holdout','281.92-holdout']:
 q=cases[k];C=np.asarray(q['C']);v=P[np.abs(P[:,2]-C[2])<33];r=(v-C)@np.asarray(q['RworldToCamera']).T;v=v[r[:,2]>.2];r=r[r[:,2]>.2];uv=r[:,:2]/r[:,2:]*q['focalPx']+q['size']/2-.5;out[k]=uv.tolist()
d=p/'rail-bay-497-actual';d.mkdir(exist_ok=True);(d/f'crest-{variant}.json').write_text(json.dumps(out,indent=2))
