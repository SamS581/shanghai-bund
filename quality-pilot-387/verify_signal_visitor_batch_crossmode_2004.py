"""Compare actual saved file fingerprints, not inferred scene names.
Geometry/UV and packed tile identity across three modes, baseline placement
fingerprint preserved separately for each mode."""
import json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');modes=('dusk','day','night');allrows={}
for mode in modes:
 base=json.loads((R/f'visitor-native-batch-{mode}-prior-fingerprint-public.json').read_text());candidate=json.loads((R/f'visitor-native-batch-{mode}-candidate-fingerprint-public.json').read_text());assert len(base)==len(candidate)==3
 for a,b in zip(base,candidate):
  for k in ('faces','vertices','originalUVandLocalMeshSHA256','instanceCount','instanceWorldTransformsSHA256'):assert a[k]==b[k],(mode,k,a[k],b[k])
  assert b['nativePackedTiles']>=30
 allrows[mode]=candidate
for i in range(3):
 for k in ('originalUVandLocalMeshSHA256','nativePackedTiles','nativePackedTileSHA256'):
  assert len(set(allrows[m][i][k]for m in modes))==1,(i,k)
rep={'allThreeModeGeometryAndOriginalUVExact':True,'eachModeInstanceCountAndPoseUnchanged':True,'nativePackedTileContentExactAcrossModes':True,'assets':3,'nativePackedTilesPerScene':sum(r['nativePackedTiles']for r in allrows['dusk']),'facesPerScene':sum(r['faces']for r in allrows['dusk']),'limits':'Existing source-licensed anonymous static figures only; this is exact file content and placement validation, not animated human realism.'};print(rep);(R/'visitor-native-batch-crossmode-public.json').write_text(json.dumps(rep,indent=2))
