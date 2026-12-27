"""Exact routing at 129K with optional Strata CUDA stage timing."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import qwen_campaign as q

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--env',action='append',default=[])
    ap.add_argument('--exe')
    ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--set',action='append',default=[])
    ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--tokens', type=int,default=q.FULL)
    ap.add_argument('--repeat',type=int,default=1)
    a=ap.parse_args()
    out=Path(__file__).resolve().parent/'engine-profile'
    out.mkdir(exist_ok=True)
    orig=q.profile
    body=q.prompt(a.tokens)
    for i in range(a.index,a.index+a.repeat):
        key=f'{a.name}-{i}'
        if (out/(key+'.result')).exists():
            continue
        def profile(name):
            cfg=orig('reference')
            args=cfg['args']
            for setting in a.set:
                k,v=setting.split('=',1)
                k='--'+k
                if v=="unset":
                    pos=args.index(k)
                    del args[pos:pos+2]
                    continue
                if k in args:
                    args[args.index(k)+1]=v
                else:
                    args.extend([k,v])
            cfg['log']=str(out/(key+'.engine'))
            if a.exe:
                cfg['exe']=str(Path(a.exe).resolve())
            if a.timing:
                cfg['env'].update(STRATA_DECODE_TIMING='1',STRATA_VERIFY_PROFILE='1',STRATA_IO_STATS='1',STRATA_COMMIT_TIMING='1')
            cfg['env'].update(dict(x.split('=',1) for x in a.env))
            return cfg
        q.profile=profile
        with (out/(key+'.gpu')).open('w') as fp:
            gpu=subprocess.Popen(['nvidia-smi','dmon','-s','putcm','-d','1'],stdout=fp)
            try:
                row=q.run(out,key,a.tokens,key,body,a.evaluate)
            finally:
                gpu.terminate()
                gpu.wait()
        q.record(out,row)
        if 'error' in row:
            sys.exit(row['error'])
        (out/(key+'.result')).write_text(json.dumps(row,indent=2))
if __name__=='__main__':
    main()
