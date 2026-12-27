"""Run model-generated Python only inside an isolated, read-only Linux sandbox."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASES = [('id,qty\na,1',True),('id,qty\na,1\na,2',False),('',False),
         ('a,3',False),('id,qty\n雪,2',True),('id,qty\na,-1',False),
         ('id,qty\na,no',False),('id,qty\n"a,b",2',True),
         ('id,qty\na,1\nb,23',True),('id,qty\na,',False),
         ('id,qty\na,1\nb,0\na,3',False),('qty\n2',False)]


def check(answer):
    blocks = re.findall(r'^`{3}(?:python|py)\s*\n(.*?)^`{3}',answer,re.M|re.S)
    code = next((b for b in blocks if 'def validate(' in b),None)
    tests = next((b for b in blocks if 'def test_' in b),None)
    if not code or not tests:
        return {'error':'missing Python blocks'}
    with tempfile.TemporaryDirectory() as directory:
        for module in ('validate','validator','inventory','inventory_validator'):
            (Path(directory)/(module+'.py')).write_text(code)
        (Path(directory)/'test_generated.py').write_text(tests)
        def run(program):
            cmd = ['prlimit','--as=268435456','--cpu=4','--fsize=65536','--',
                   'bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
                   '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
                   '--ro-bind',directory,'/work','--chdir','/work','/usr/bin/prlimit','--nproc=1','--','/usr/bin/python3','-ISB','-c',
                   "import sys;sys.path.insert(0,'/work');"+program]
            return subprocess.run(cmd,timeout=8,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        own = run("import unittest;unittest.main(module='test_generated')")
        hidden = run("from validate import validate;cases="+repr(CASES)+
                     "\nfor i,(text,expected) in enumerate(cases):\n try: print(i,validate(text) is expected)\n except Exception: print(i,False)")
        passed = sum(f'{i} True' in hidden.stdout.splitlines() for i in range(len(CASES)))
        return dict(generated_ok=own.returncode==0 and bool(re.search(r'Ran [4-9]\d* tests',own.stdout)),
                    independent=passed,total=len(CASES),detail=own.stdout[-220:] if own.returncode else '',
                    error=hidden.stdout[-200:] if hidden.returncode else '')


if __name__=='__main__':
    for file in sorted(Path(sys.argv[1]).glob('exact-*.md')):
        print(json.dumps(dict(file=file.stem,**check(file.read_text()))))
