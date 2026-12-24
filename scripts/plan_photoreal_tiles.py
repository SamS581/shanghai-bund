"""Geographic tile plan for a single streamed 496 m 3DGS walk.
Freeze globally held-out panorama IDs; overlapping training windows are allowed,
but each near-field world point has exactly one core owner for final rendering.
Far skyline and assumed sky are shared global layers, not duplicated in tiles.
"""
import argparse,json,zipfile,math
from pathlib import Path
import numpy as np
def plan(meta,core=40.,overlap=10.):
    rows=meta['poses'];roles={p['id']:p['role'] for p in rows};assert len(rows)==len(roles)
    cs=np.array([p['cameraLocalM'] for p in rows]);lo,hi=cs[:,2].min(),cs[:,2].max();n=math.ceil((hi-lo)/core);edges=np.linspace(lo,hi,n+1)
    tiles=[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        ws,we=a-overlap,b+overlap
        selected=[p for p in rows if ws<=p['cameraLocalM'][2]<=we]
        train=[p['id'] for p in selected if p['role']=='train'];held=[p['id'] for p in selected if p['role']=='holdout']
        owns=[p['id'] for p in rows if a<=p['cameraLocalM'][2] and (p['cameraLocalM'][2]<b or i==n-1)]
        assert train and held and not set(train)&set(held)
        tiles.append({'id':f'tile-{i:02d}','coreZ':[float(a),float(b)],'trainingZ':[float(ws),float(we)],'trainIds':train,'holdoutIds':held,'coreCameraIds':owns})
    owners=[id for t in tiles for id in t['coreCameraIds']];assert len(owners)==len(rows) and len(set(owners))==len(rows)
    assert set(id for t in tiles for id in t['trainIds'])=={id for id,r in roles.items() if r=='train'}
    assert set(id for t in tiles for id in t['holdoutIds'])=={id for id,r in roles.items() if r=='holdout'}
    return {'routeZ':[float(lo),float(hi)],'routeLongitudinalSpanM':float(hi-lo),'tileCount':len(tiles),'coreMaxM':core,'overlapEachSideM':overlap,
    'globalTrainingCameras':sum(r=='train' for r in roles.values()),'globalHoldouts':sum(r=='holdout' for r in roles.values()),'tiles':tiles,
    'renderingPolicy':'Near points belong to half-open core z intervals, last closed; train with overlap, trim or blend border only after validation. Shared far field and sky should be rendered once. Load adjacent tiles and evict distant tiles. Coverage is source availability, not trained geometry.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('output');p.add_argument('--core',type=float,default=40);p.add_argument('--overlap',type=float,default=10);a=p.parse_args()
    with zipfile.ZipFile(a.checkpoint) as z:r=plan(json.load(z.open('poses.json')),a.core,a.overlap)
    Path(a.output).write_text(json.dumps(r,indent=2));print([(v['id'],len(v['trainIds']),len(v['holdoutIds']),list(np.round(v['coreZ'],1))) for v in r['tiles']])
