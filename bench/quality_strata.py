"""Paired held-out next-token calibration. No code from the model is executed."""
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import qwen_campaign as q

OUT=Path(__file__).resolve().parent/'engine-profile'


def cases():
    rng=random.Random(2050)
    for i in range(128):
        a,b,c=rng.sample(range(1,20),3)
        if i%4==0:
            text=f'({a} + {b}) * {c} is even'
            label=((a+b)*c)%2==0
        elif i%4==1:
            text=f'In Python, len(list(range({a}, {b}))) equals {abs(a-b)}'
            label=b>a
        elif i%4==2:
            text=f'In Python, {a} % {b} < {c}'
            label=a%b<c
        else:
            text=f'In ascending order, {a} comes before {b}'
            label=a<b
        yield text,'A' if label else 'B'


def evaluate(name):
    cfg=json.loads((OUT/f'direct-{name}-0.json').read_text())
    cfg['log']=str(OUT/f'labels-{name}.engine')
    config=OUT/f'labels-{name}.json'
    config.write_text(json.dumps(cfg,indent=2))
    path=OUT/f'labels-{name}.jsonl'
    results=[]
    env=dict(os.environ,CONFIG=str(config),MODE='exact',STRATA_ROUTE_TAIL_SKIP='0',STRATA_ROUTE_PRIOR='0',
             PORT=str(q.PORT),HOST='127.0.0.1')
    with (OUT/f'labels-{name}.log').open('w') as fp:
        server=subprocess.Popen(['bash',str(q.ROOT/'scripts/launch_strata.sh')],env=env,
                                stdout=fp,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError('startup')
                try:
                    if q.request('/metrics')['engine']['model']==q.MODEL:
                        break
                except (OSError,KeyError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('startup')
            with path.open('w') as stream:
                for text,label in cases():
                    payload=dict(model=q.MODEL,temperature=0,reasoning_effort='off',max_tokens=1,
                                 logprobs=True,top_logprobs=20,messages=[dict(role='user',
                                 content=f'Is this statement true? Reply with only A for true or B for false. Statement: {text}.')])
                    choice=q.request('/v1/chat/completions',payload)['choices'][0]
                    alts=choice['logprobs']['content'][0]['top_logprobs']
                    score=next((x['logprob'] for x in alts if x['token']==label),None)
                    row=dict(text=text,label=label,got=choice['message']['content'],score=score)
                    results.append(row)
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()
        finally:
            server.terminate()
            server.wait(timeout=30)
    print(name,len(results),sum(r['got']==r['label'] for r in results),
          math.exp(-statistics.mean(r['score'] for r in results)) if all(r['score'] is not None for r in results) else 'missing labels',flush=True)


if __name__=='__main__':
    for name in ['control','persistent','adaptive']:
        evaluate(name)
