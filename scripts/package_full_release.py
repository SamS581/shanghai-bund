"""Build standalone private full-route archive from exact manifest asset references,
preserving source license/attribution and no external network requirement."""
import json,zipfile,re,hashlib
from pathlib import Path
m=json.load(open('candidate-229-manifest.json'))
root=Path('qa-223/Full-scene')
overrides={'shared-far-owner-day-warm.ply':Path('owner-day-warmstart/init.ply'),'shared-far-owner-night-refined.ply':Path('owner-night-stereo-pruned/pruned-night.ply'),'owner-day-sky.png':Path('owner-day-sky/owner-day-sky.png')}
for t in m['splat']['tiles']:
 if t.get('quality')=='Geographic rail / observed pavement clearance cleanup':overrides[t['file']]=Path('rail-clear-228')/t['file']
for p in ['owner-day-photo-surfaces','owner-night-stereo-probes','owner-day-warm-probes']:
 for f in Path(p).iterdir():
  if f.suffix in ['.png','.webp','.bin','.ply']:overrides[f.name]=f
refs=set()
def walk(obj):
 if isinstance(obj,str) and re.fullmatch(r'[^/\\]+\.(?:ply|webp|png|bin|glb|js|wasm|jpg)',obj,re.I):refs.add(obj)
 elif isinstance(obj,list):
  for v in obj:walk(v)
 elif isinstance(obj,dict):
  for v in obj.values():walk(v)
walk(m)
files={n:overrides.get(n,root/n) for n in sorted(refs)}
missing=[k for k,v in files.items() if not v.is_file()];assert not missing,missing
readme="""Shanghai Bund — full captured shoreline (private development preview)
Extract the ZIP. Open Bund-quality-viewer.html in Chrome or Edge. Choose the Full-scene folder in the file chooser. Select Day, Dusk or Night and a route station, then Walk / mouse look. WASD / arrows, Esc to release. Coherent paving is enabled; original observation-only paving and generic crowds are optional. This is not a finished photorealistic experience: foreground buildings, vegetation, water, close fixtures and skyline contours remain imperfect.
Sources: andreymaznyak / Mapillary CC BY-SA 4.0 original privacy-blurred capture, filipb / Mapillary CC BY-SA 4.0, mapped OpenStreetMap geography ODbL, licensed public-domain/CC0 textures and Mint/Tevy generic figures (CC0). The owner-authorized 2025 imagery and derivatives in this private preview are for Samuel's use; they are not published in GitHub. Source photos sampled only where permitted. No real visitors individually reconstructed.
Day uses owner's actual photographic city surfaces plus inferred geometry, daylight sky fitted from observed angles, and display-referred RGB correction. Night uses 2025 measured owner skyline field and fitted lamp/river illumination; unseen colors estimated. Dusk is actual November 2026 capture with mixed learned and measured geometry.
The full captured route spans approximately 495.8m longitudinally (~513.7m along the curved centerline). Source and methods: https://github.com/SamS581/shanghai-bund
"""
out=Path('Bund-Integrated-229-Private-Playable-Preview.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 z.write('scene-work/dist-quality/Bund-quality-viewer.html','Bund-quality-viewer.html')
 z.write('candidate-229-manifest.json','Full-scene/scene-manifest.json')
 for name,p in files.items():z.write(p,'Full-scene/'+name)
 z.writestr('README.txt',readme)
with zipfile.ZipFile(out) as z:assert z.testzip() is None;assert all('Full-scene/'+n in z.namelist() for n in refs)
print('assets',len(files),'bytes',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
