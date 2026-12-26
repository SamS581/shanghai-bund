from fit_bench import fit
import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
tracks={
'trunk_at_ground':{64:[501,377],65:[502,378],66:[497,381],68:[504,390],69:[508,389],70:[508,390]},
'trunk_support_tie':{64:[493,279],65:[490,289],66:[486,295],68:[498,313],69:[508,322],70:[508,331]},
}
rows={}
for k,obs in tracks.items():
 p,e=fit(obs);loo={i:float(np.linalg.norm(fit({j:xy for j,xy in obs.items()if j!=i})[0]-p))for i in obs};rows[k]={'xyz':p.tolist(),'residualsPx':e,'medianPx':float(np.median(list(e.values()))),'leaveOneOutPositionChangeM':loo};print(k,rows[k])
(O/'tree-anchor-fit-private.json').write_text(json.dumps({'tracks':tracks,'fits':rows},indent=2))
