"""Compare cold and changed-suffix requests on one local exact-routing server."""
import json
import os
import subprocess
import time
from pathlib import Path

import qwen_campaign as q


def main():
    out = Path(__file__).resolve().parent
    body = q.prompt(q.FULL)
    env = dict(os.environ, PORT=str(q.PORT), HOST='127.0.0.1', MODE='exact',
               CONFIG=str(q.CONFIG), STRATA_ROUTE_TAIL_SKIP='0', STRATA_ROUTE_PRIOR='0')
    with (out/'qwen-warm.log').open('w') as log:
        server = subprocess.Popen(['bash',str(q.ROOT/'scripts/launch_strata.sh')],
                                  env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError('Server exited')
                try:
                    if q.request('/metrics')['engine']['model']==q.MODEL:
                        break
                except (KeyError,OSError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('startup')
            rows = []
            for suffix in ['Name the skill stock-check.', 'Name the skill inventory-check.']:
                before = q.request('/metrics')['totals']
                response = q.matrix.stream_chat_completion(q.URL,q.MODEL,body+'\n'+suffix,1850)
                after = q.request('/metrics')['totals']
                delta = {k: after[k]-before[k] for k in ('reused','decode_ms','output_tokens','prompt_tokens')}
                delta.update(ttft=response['t_first']-response['t_start'],
                             decode=delta['output_tokens']*1000/delta['decode_ms'],
                             recall=sum(x in response['text'] for x in q.matrix.NEEDLE_EXPECTED))
                print(delta,flush=True)
                rows.append(delta)
                (out/'qwen-warm.json').write_text(json.dumps(rows,indent=2)+'\n')
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__=='__main__':
    main()
