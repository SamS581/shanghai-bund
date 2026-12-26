from fit_bench import fit
from pathlib import Path
import numpy as np,json
O=Path(__file__).resolve().parent
# Second supported tree, immediately northward of already fitted trunk. Hand clicks of pit/trunk tie visible across camera traverse.
tracks={
'root':{60:[683,379],62:[714,397],64:[769,382],66:[713,357],68:[636,349],69:[620,349],70:[606,346],71:[592,346]},
'tie':{60:[680,301],62:[713,300],64:[777,283],66:[720,273],68:[641,274],69:[623,282],70:[612,283],71:[599,288]},
}
rows={}
for k,obs in tracks.items():
 p,e=fit(obs);rows[k]={'xyz':p.tolist(),'residualsPx':e,'medianPx':float(np.median(list(e.values())))};print(k,rows[k])
(O/'second-tree-fit-private.json').write_text(json.dumps({'tracks':tracks,'fits':rows},indent=2))
