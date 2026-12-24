"""Bounded Brush training; preserve complete exported checkpoints when time expires."""
import argparse, json, subprocess, time, re
from pathlib import Path
def completed_ply(p):
    try:
        with p.open('rb') as f:
            prop=0;n=None;vertex=False;other=False
            while True:
                b=f.readline()
                if not b or len(b)>4096:return False
                t=b.decode('ascii').strip()
                if t=='end_header':break
                if t.startswith('element '):
                    vertex=t.startswith('element vertex ')
                    if vertex:n=int(t.split()[-1])
                    else:other=True
                if vertex and t.startswith('property '):
                    if t.split()[1] not in ('float','float32'):return False
                    prop+=1
            return n is not None and n>0 and not other and prop>=17 and p.stat().st_size==f.tell()+4*n*prop
    except (OSError,ValueError,UnicodeDecodeError):return False
def main():
    ap=argparse.ArgumentParser();ap.add_argument('executable');ap.add_argument('training_directory');ap.add_argument('output')
    ap.add_argument('--embedded-alpha',action='store_true');ap.add_argument('--minutes',type=float,default=12);ap.add_argument('--resolution',type=int,default=1024)
    ap.add_argument('--steps',type=int,default=8000);ap.add_argument('--start-iter',type=int,default=0);ap.add_argument('--max-splats',type=int,default=600000)
    ap.add_argument('--export-every',type=int,default=250);ap.add_argument('--max-temp',type=int,default=85);ap.add_argument('--sample-seconds',type=int,default=15)
    a=ap.parse_args();exe=Path(a.executable).resolve();root=Path(a.training_directory).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    assert (root/'images').is_dir()
    images=[p for p in (root/'images').iterdir() if p.is_file()];n=len(images);assert n>0
    if a.embedded_alpha:
        # PNG IHDR: 8-bit RGBA (color type 6). Separate masking overwrites alpha in Brush v0.3.0.
        assert not (root/'masks').exists(), 'Embedded alpha requires no external masks'
        for p in images:
            with p.open('rb') as f:header=f.read(26)
            assert header[:8]==b'\x89PNG\r\n\x1a\n' and header[12:16]==b'IHDR' and header[24:26]==bytes([8,6]),p.name
    else:
        assert (root/'masks').is_dir() and n==len(list((root/'masks').iterdir()))
    assert a.steps>a.start_iter and a.sample_seconds>0
    args=[str(exe),'--total-steps',str(a.steps),'--start-iter',str(a.start_iter),'--max-resolution',str(a.resolution),'--max-splats',str(a.max_splats),
        '--refine-every',str(max(20,n)),'--growth-stop-iter',str(int(a.steps*.75)),'--sh-degree','2','--export-every',str(a.export_every),
        '--export-path',str(out),'--export-name','export_{iter}.ply',str(root)]
    print(args,flush=True);started=time.monotonic();timed=False;thermal=False;samples=[];hot=0
    with (out/'brush-training.log').open('wb') as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        deadline=started+a.minutes*60
        while p.poll() is None:
            now=time.monotonic()
            if now>=deadline:timed=True;break
            try:
                raw=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True).stdout.splitlines()[0]
                vals=[v.strip() for v in raw.split(',')]
                sample={'elapsed_s':now-started,'memoryMiB':int(vals[0]),'totalMemoryMiB':int(vals[1]),'temperatureC':int(vals[2]),'gpuUtilizationPct':int(vals[3]),'powerW':vals[4]}
                samples.append(sample);(out/'gpu-telemetry.json').write_text(json.dumps(samples,indent=2))
                hot=hot+1 if sample['temperatureC']>=a.max_temp else 0
                if hot>=3:thermal=True;break
            except (OSError,subprocess.SubprocessError,ValueError,IndexError):pass
            try:p.wait(timeout=min(a.sample_seconds,max(.1,deadline-time.monotonic())))
            except subprocess.TimeoutExpired:pass
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        code=p.returncode
    complete=sorted([x for x in out.glob('export_*.ply') if completed_ply(x)],key=lambda p:int(re.search(r'(\d+)\.ply',p.name).group(1)))
    result={'command':args,'elapsed_s':time.monotonic()-started,'time_cap':timed,'temperature_cap':thermal,'max_temperature_C':max((v['temperatureC'] for v in samples),default=None),'peak_memory_MiB':max((v['memoryMiB'] for v in samples),default=None),'exit_code':code,'complete_checkpoints':[p.name for p in complete]}
    (out/'run.json').write_text(json.dumps(result,indent=2));print(result)
    if not complete:raise SystemExit('No complete PLY exported. Inspect actual log before retrying.')
if __name__=='__main__':main()
