"""30 small agent tasks. Each has starting files, a prompt, a hidden check and a reference solution.

`check` is Python run in the workspace after the agent stops; the agent never sees it.
`kind` is "build" (write something new), "debug" (find and fix) or "ops" (data, git, shell).
"""
from typing import Dict, List, NamedTuple


class Task(NamedTuple):
    name: str
    kind: str
    prompt: str
    files: Dict[str, str]
    check: str
    solution: Dict[str, str]  # files to write; the key "$" is a shell command to run
    setup: str = ""           # shell command run after the files are written


T: List[Task] = []


def task(*args, **kw):
    T.append(Task(*args, **kw))


# ---------------------------------------------------------------- debug
task("off_by_one_pages", "debug", "`pages.py` drops the last partial page. Fix `paginate` and verify it.",
     {"pages.py": "def paginate(items, size):\n    return [items[i*size:(i+1)*size] for i in range(len(items)//size)]\n"},
     "from pages import paginate as p\nassert p([1,2,3,4,5],2)==[[1,2],[3,4],[5]]\nassert p([],3)==[]\nassert p([1,2],2)==[[1,2]]",
     {"pages.py": "def paginate(items, size):\n    return [items[i:i+size] for i in range(0, len(items), size)]\n"})

task("mutable_default", "debug", "Calls to `collect` in `bag.py` leak state into each other. Fix it without changing how it is called.",
     {"bag.py": "def collect(item, bag=[]):\n    bag.append(item)\n    return bag\n"},
     "from bag import collect as c\nassert c(1)==[1]\nassert c(2)==[2]\nx=[0]\nassert c(1,x) is x and x==[0,1]",
     {"bag.py": "def collect(item, bag=None):\n    bag = [] if bag is None else bag\n    bag.append(item)\n    return bag\n"})

task("two_file_bug", "debug", "`python3 -m unittest test_app.py` fails. Fix the bugs in `store.py` and `pricing.py`. Do not edit the test.",
     {"store.py": "class Inventory:\n    def __init__(self):\n        self.items = {}\n    def add(self, sku, qty):\n        self.items[sku] = self.items.get(sku, 0) + qty\n    def reserve(self, sku, qty):\n        if self.items.get(sku, 0) > qty:\n            self.items[sku] -= qty\n            return True\n        return False\n",
      "pricing.py": "def apply_discount(price, pct):\n    return round(price * (1 - pct / 10), 2)\n",
      "test_app.py": "import unittest\nfrom store import Inventory\nfrom pricing import apply_discount\nclass T(unittest.TestCase):\n    def test_reserve(self):\n        i = Inventory(); i.add('A', 5)\n        self.assertTrue(i.reserve('A', 5))\n    def test_discount(self):\n        self.assertEqual(apply_discount(200, 15), 170)\n"},
     "from store import Inventory\nfrom pricing import apply_discount as d\ni=Inventory(); i.add('A',5)\nassert i.reserve('A',5) and i.items['A']==0 and not i.reserve('A',1)\nassert d(200,15)==170 and d(80,50)==40",
     {"store.py": "class Inventory:\n    def __init__(self):\n        self.items = {}\n    def add(self, sku, qty):\n        self.items[sku] = self.items.get(sku, 0) + qty\n    def reserve(self, sku, qty):\n        if self.items.get(sku, 0) >= qty:\n            self.items[sku] -= qty\n            return True\n        return False\n",
      "pricing.py": "def apply_discount(price, pct):\n    return round(price * (1 - pct / 100), 2)\n"})

task("cpp_build", "debug", "Fix this C++ project so that `make && ./app` builds and exits 0. Do not edit `main.cpp`.",
     {"dot.hpp": "#pragma once\nint dot(const int* a, const int* b, int n);\n",
      "dot.cpp": "#include \"dot.hpp\"\nint dot(const int* a, const int* b, int n) {\n    int s = 0;\n    for (int i = 0; i < n - 1; ++i) s += a[i] * b[i];\n    return s;\n}\n",
      "main.cpp": "#include <iostream>\n#include \"dot.hpp\"\nint main() {\n    int a[] = {2, 3, 4}, b[] = {5, 6, 7};\n    int r = dot(a, b, 3);\n    std::cout << r << \"\\n\";\n    return r == 56 ? 0 : 1;\n}\n",
      "Makefile": "all:\n\tg++ -std=c++17 main.cpp -o app\n"},
     "import subprocess as s\nr=s.run('make -B && ./app',shell=True,capture_output=True,text=True)\nassert r.returncode==0 and '56' in r.stdout\nassert 'r == 56 ? 0 : 1' in open('main.cpp').read()",
     {"dot.cpp": "#include \"dot.hpp\"\nint dot(const int* a, const int* b, int n) {\n    int s = 0;\n    for (int i = 0; i < n; ++i) s += a[i] * b[i];\n    return s;\n}\n",
      "Makefile": "all:\n\tg++ -std=c++17 main.cpp dot.cpp -o app\n"})

task("race_counter", "debug", "`counter.py` loses updates when several threads call `incr`. Make it thread-safe.",
     {"counter.py": "import time\n\nclass Counter:\n    def __init__(self):\n        self.n = 0\n    def incr(self):\n        v = self.n\n        time.sleep(0)\n        self.n = v + 1\n"},
     "import threading as t\nfrom counter import Counter\nc=Counter()\ndef w():\n    for _ in range(500): c.incr()\nx=[t.Thread(target=w) for _ in range(8)]\n[i.start() for i in x]; [i.join() for i in x]\nassert c.n==4000,c.n",
     {"counter.py": "import threading\n\nclass Counter:\n    def __init__(self):\n        self.n = 0\n        self.lock = threading.Lock()\n    def incr(self):\n        with self.lock:\n            self.n += 1\n"})

task("float_money", "debug", "`total` in `cart.py` returns wrong cents for some carts, for example 3 items at 0.10 or 1 at 1.15. It must return the exact integer number of cents. Prices are strings.",
     {"cart.py": "def total(lines):\n    \"\"\"lines: list of (price string, quantity). Returns integer cents.\"\"\"\n    return int(sum(float(p) * q for p, q in lines) * 100)\n"},
     "from cart import total as t\nassert t([('0.10',3)])==30\nassert t([('1.15',1)])==115\nassert t([('19.99',3),('0.29',1)])==6026\nassert t([])==0 and type(t([('1.15',1)])) is int",
     {"cart.py": "from decimal import Decimal\n\ndef total(lines):\n    return int(sum(Decimal(p) * q for p, q in lines) * 100)\n"})

task("recursion_limit", "debug", "`depth` in `nest.py` crashes on deeply nested lists (100000 levels). Fix it without raising the recursion limit.",
     {"nest.py": "def depth(x):\n    if not isinstance(x, list):\n        return 0\n    return 1 + max((depth(i) for i in x), default=0)\n"},
     "from nest import depth as d\nx=[]\nfor _ in range(99999): x=[x]\nassert d(x)==100000\nassert d(5)==0 and d([])==1 and d([1,[2,[3]],[4]])==3\nassert 'setrecursionlimit' not in open('nest.py').read()\nimport os; os._exit(0)",
     {"nest.py": "def depth(x):\n    best, stack = 0, [(x, 1)]\n    while stack:\n        node, d = stack.pop()\n        if isinstance(node, list):\n            best = max(best, d)\n            stack.extend((i, d + 1) for i in node)\n    return best\n"})

task("slow_dedupe", "debug", "`dedupe` in `dd.py` takes minutes on 200000 items. Make it linear while keeping first-seen order. Items are hashable.",
     {"dd.py": "def dedupe(items):\n    out = []\n    for i in items:\n        if i not in out:\n            out.append(i)\n    return out\n"},
     "import time\nfrom dd import dedupe as d\nassert d([3,1,3,2,1])==[3,1,2]\nt=time.time(); assert len(d(list(range(200000))*2))==200000; assert time.time()-t<2",
     {"dd.py": "def dedupe(items):\n    return list(dict.fromkeys(items))\n"})

task("js_async_bug", "debug", "`node test.js` fails. Fix `load.js` so `loadAll` resolves to all results in input order. Do not edit `test.js`.",
     {"load.js": "async function loadAll(ids, fetchOne) {\n  const out = [];\n  ids.forEach(async (id) => { out.push(await fetchOne(id)); });\n  return out;\n}\nmodule.exports = { loadAll };\n",
      "test.js": "const { loadAll } = require('./load');\nconst f = (id) => new Promise((r) => setTimeout(() => r(id * 2), 30 - id * 10));\nloadAll([1, 2, 3], f).then((r) => { if (JSON.stringify(r) !== '[2,4,6]') { console.error(r); process.exit(1); } });\n"},
     "import subprocess as s\nc=\"const {loadAll}=require('./load');loadAll([1,2,3],id=>new Promise(r=>setTimeout(()=>r(id*2),60-id*20))).then(r=>process.exit(JSON.stringify(r)==='[2,4,6]'?0:1))\"\nassert s.run(['node','-e',c]).returncode==0",
     {"load.js": "const loadAll = (ids, fetchOne) => Promise.all(ids.map((id) => fetchOne(id)));\nmodule.exports = { loadAll };\n"})

task("bash_spaces", "debug", "`count.sh DIR` should print the number of .txt files under DIR, recursively. It miscounts names with spaces and prints 1 for an empty directory. Fix it.",
     {"count.sh": "#!/bin/bash\nn=0\nfor f in $(ls $1/*.txt 2>/dev/null || echo x); do n=$((n+1)); done\necho $n\n", "d/a b.txt": "", "d/c.txt": "", "d/sub/e f g.txt": "", "d/no.md": ""},
     "import subprocess as s,os\nr=lambda p:s.run(['bash','count.sh',p],capture_output=True,text=True).stdout.strip()\nos.makedirs('empty dir',exist_ok=True)\nassert r('d')=='3',r('d')\nassert r('empty dir')=='0'",
     {"count.sh": "#!/bin/bash\nfind \"$1\" -type f -name '*.txt' -printf x | wc -c\n"})

task("sql_injection", "debug", "`find_user` in `db.py` is open to SQL injection. Fix it. Normal lookups must still work, including names with an apostrophe.",
     {"db.py": "def find_user(conn, name):\n    return conn.execute(f\"SELECT id, name FROM users WHERE name = '{name}'\").fetchall()\n"},
     "import sqlite3\nfrom db import find_user as f\nc=sqlite3.connect(':memory:'); c.execute('create table users(id,name)'); c.executemany('insert into users values(?,?)',[(1,'ann'),(2,\"o'neil\")])\nassert f(c,'ann')==[(1,'ann')]\nassert f(c,\"o'neil\")==[(2,\"o'neil\")]\nassert f(c,\"x' OR '1'='1\")==[]",
     {"db.py": "def find_user(conn, name):\n    return conn.execute('SELECT id, name FROM users WHERE name = ?', (name,)).fetchall()\n"})

task("timezone_bug", "debug", "`hours_between` in `span.py` ignores UTC offsets in its ISO 8601 inputs. Fix it. Inputs without an offset are UTC.",
     {"span.py": "from datetime import datetime\n\ndef hours_between(a, b):\n    fa = datetime.fromisoformat(a).replace(tzinfo=None)\n    fb = datetime.fromisoformat(b).replace(tzinfo=None)\n    return (fb - fa).total_seconds() / 3600\n"},
     "from span import hours_between as h\nassert h('2026-01-01T00:00:00+00:00','2026-01-01T00:00:00-05:00')==5\nassert h('2026-01-01T00:00:00','2026-01-01T03:00:00')==3\nassert h('2026-01-01T00:00:00','2026-01-01T02:00:00+02:00')==0",
     {"span.py": "from datetime import datetime, timezone\n\ndef _p(s):\n    d = datetime.fromisoformat(s)\n    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)\n\ndef hours_between(a, b):\n    return (_p(b) - _p(a)).total_seconds() / 3600\n"})

# ---------------------------------------------------------------- build
task("lru_cache", "build", "Create `lru.py` with class `LRU(capacity)`: `get(key)` returns None if missing, `put(key, value)` evicts the least recently used. Both O(1), and `get` counts as use.",
     {}, "from lru import LRU\nc=LRU(2); c.put(1,1); c.put(2,2); assert c.get(1)==1\nc.put(3,3); assert c.get(2) is None and c.get(3)==3\nc.put(1,9); c.put(4,4); assert c.get(1)==9 and c.get(3) is None",
     {"lru.py": "from collections import OrderedDict\n\nclass LRU:\n    def __init__(self, capacity):\n        self.c, self.d = capacity, OrderedDict()\n    def get(self, k):\n        if k not in self.d:\n            return None\n        self.d.move_to_end(k)\n        return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v\n        self.d.move_to_end(k)\n        if len(self.d) > self.c:\n            self.d.popitem(last=False)\n"})

task("rate_limiter", "build", "Create `rl.py` with class `RateLimiter(limit, window)` and method `allow(key, now)` that returns True for at most `limit` calls per key in any sliding `window` seconds. Denied calls do not count. A call exactly `window` seconds old has expired.",
     {}, "from rl import RateLimiter as R\nr=R(2,10)\nassert r.allow('a',0) and r.allow('a',5) and not r.allow('a',9)\nassert r.allow('b',9)\nassert r.allow('a',10) and not r.allow('a',14) and r.allow('a',15)",
     {"rl.py": "from collections import defaultdict, deque\n\nclass RateLimiter:\n    def __init__(self, limit, window):\n        self.l, self.w, self.q = limit, window, defaultdict(deque)\n    def allow(self, key, now):\n        q = self.q[key]\n        while q and q[0] <= now - self.w:\n            q.popleft()\n        if len(q) >= self.l:\n            return False\n        q.append(now)\n        return True\n"})

task("topo_sort", "build", "Create `topo.py` with `order(deps)`: deps maps a name to the names it needs first. Return all names, dependencies first, with ties in alphabetical order. Raise ValueError on a cycle.",
     {}, "from topo import order as o\nassert o({'app':['lib','db'],'lib':['core'],'db':[]})==['core','db','lib','app']\nassert o({})==[]\nassert o({'b':[],'a':[]})==['a','b']\ntry: o({'a':['b'],'b':['a']}); assert 0,'no error'\nexcept ValueError: pass",
     {"topo.py": "import heapq\n\ndef order(deps):\n    need = {k: set(v) for k, v in deps.items()}\n    for v in deps.values():\n        for n in v:\n            need.setdefault(n, set())\n    ready = [n for n in need if not need[n]]\n    heapq.heapify(ready)\n    out = []\n    while ready:\n        n = heapq.heappop(ready)\n        out.append(n)\n        for m in need:\n            if n in need[m]:\n                need[m].remove(n)\n                if not need[m]:\n                    heapq.heappush(ready, m)\n    if len(out) < len(need):\n        raise ValueError('cycle')\n    return out\n"})

task("roman", "build", "Create `roman.py` with `to_roman(n)` for 1..3999 and `from_roman(s)`. `from_roman` must raise ValueError for malformed numerals such as IIII, VX or an empty string.",
     {}, "from roman import *\nfor i in range(1,4000): assert from_roman(to_roman(i))==i\nassert to_roman(1994)=='MCMXCIV'\nfor b in ('IIII','VX','','ABC','IC'):\n    try: from_roman(b)\n    except ValueError: continue\n    raise AssertionError(b)",
     {"roman.py": "P = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n\ndef to_roman(n):\n    out = ''\n    for v, s in P:\n        while n >= v:\n            out, n = out + s, n - v\n    return out\n\n_ALL = {to_roman(i): i for i in range(1, 4000)}\n\ndef from_roman(s):\n    if s not in _ALL:\n        raise ValueError(s)\n    return _ALL[s]\n"})

task("calc_parser", "build", "Create `calc.py` with `evaluate(text)` for + - * / with normal precedence, parentheses, unary minus, decimals and spaces. Return a float. Do not use eval, exec, compile or ast. Raise ValueError on bad input.",
     {}, "from calc import evaluate as e\nfor s in ('1+2*3','(1+2)*3','-2*-(3-1)','10/4 - 1.5','2-3-4'): assert abs(e(s)-eval(s))<1e-9,s\nfor b in ('1+','(1',''):\n    try: e(b)\n    except ValueError: continue\n    raise AssertionError(b)\nimport re\nassert not re.search(r'\\b(eval|exec|compile)\\(|import ast',open('calc.py').read())",
     {"calc.py": "import re\n\ndef evaluate(text):\n    if re.sub(r'\\d+\\.?\\d*|\\.\\d+|[-+*/()]|\\s', '', text):\n        raise ValueError(text)\n    t = re.findall(r'\\d+\\.?\\d*|\\.\\d+|[-+*/()]', text) + ['']\n    i = 0\n    def nxt():\n        nonlocal i\n        i += 1\n        return t[i - 1]\n    def atom():\n        x = nxt()\n        if x == '-':\n            return -atom()\n        if x == '(':\n            v = expr()\n            if nxt() != ')':\n                raise ValueError(text)\n            return v\n        return float(x)\n    def term():\n        v = atom()\n        while t[i] in ('*', '/') and t[i]:\n            v = v * atom() if nxt() == '*' else v / atom()\n        return v\n    def expr():\n        v = term()\n        while t[i] in ('+', '-') and t[i]:\n            v = v + term() if nxt() == '+' else v - term()\n        return v\n    v = expr()\n    if t[i]:\n        raise ValueError(text)\n    return v\n"})

task("cli_wordfreq", "build", "Create `wf.py`: `python3 wf.py FILE -n N` prints the N most common words, one `word count` per line. Words are lowercase runs of a-z. Sort by count descending, then alphabetically. Default N is 10. Exit with status 2 if the file is missing.",
     {"t.txt": "The cat. The dog! A cat, the end\n"},
     "import subprocess as s\nr=lambda *a:s.run(['python3','wf.py',*a],capture_output=True,text=True)\nassert r('t.txt','-n','3').stdout=='the 3\\ncat 2\\na 1\\n'\nassert len(r('t.txt').stdout.split('\\n'))==6\nassert r('nope').returncode==2",
     {"wf.py": "import argparse, collections, re, sys\np = argparse.ArgumentParser(); p.add_argument('file'); p.add_argument('-n', type=int, default=10)\na = p.parse_args()\ntry:\n    text = open(a.file).read()\nexcept OSError:\n    sys.exit(2)\nc = collections.Counter(re.findall('[a-z]+', text.lower()))\nfor w, n in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:a.n]:\n    print(w, n)\n"})

task("kv_wal", "build", "Create `kv.py` with class `KV(path)`: `set(k, v)`, `get(k)` (None if missing), `delete(k)`. Keys and values are strings. Every change is appended to the file at `path` and flushed, and opening the same path again restores the state. A truncated last line from a crash must be ignored.",
     {}, "from kv import KV\nk=KV('d.log'); k.set('a','1'); k.set('b','x\\ny'); k.set('a','2'); k.delete('b')\nk=KV('d.log'); assert k.get('a')=='2' and k.get('b') is None\nk.set('c','3'); k.set('d','4')\nb=open('d.log','rb').read(); open('d.log','wb').write(b[:-4])\nk=KV('d.log'); assert k.get('a')=='2' and k.get('c')=='3' and k.get('d') is None",
     {"kv.py": "import json, os\n\nclass KV:\n    def __init__(self, path):\n        self.d = {}\n        good = 0\n        if os.path.exists(path):\n            for line in open(path, 'rb'):\n                try:\n                    k, v = json.loads(line)\n                except ValueError:\n                    break\n                if not line.endswith(b'\\n'):\n                    break\n                good += len(line)\n                self._apply(k, v)\n        self.f = open(path, 'ab')\n        self.f.truncate(good)\n    def _apply(self, k, v):\n        if v is None:\n            self.d.pop(k, None)\n        else:\n            self.d[k] = v\n    def _log(self, k, v):\n        self.f.write(json.dumps([k, v]).encode() + b'\\n')\n        self.f.flush()\n        self._apply(k, v)\n    def set(self, k, v):\n        self._log(k, v)\n    def delete(self, k):\n        self._log(k, None)\n    def get(self, k):\n        return self.d.get(k)\n"})

task("js_debounce", "build", "Create `debounce.js` exporting `debounce(fn, ms)` (CommonJS, `module.exports = { debounce }`). The returned function calls `fn` once, `ms` after the last call, with the last arguments. It has a `cancel()` method.",
     {}, "import subprocess as s\nc=\"const {debounce}=require('./debounce');const o=[];const d=debounce(x=>o.push(x),30);d(1);d(2);setTimeout(()=>d(3),10);setTimeout(()=>{d(4);d.cancel()},80);setTimeout(()=>process.exit(JSON.stringify(o)==='[3]'?0:1),160)\"\nassert s.run(['node','-e',c]).returncode==0",
     {"debounce.js": "function debounce(fn, ms) {\n  let t;\n  const d = (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };\n  d.cancel = () => clearTimeout(t);\n  return d;\n}\nmodule.exports = { debounce };\n"})

task("add_feature", "build", "Add `transfer(src, dst, amount)` to `Bank` in `bank.py`. It raises ValueError for a non-positive amount, KeyError for an unknown account and ValueError for insufficient funds. A failed transfer must change nothing.",
     {"bank.py": "class Bank:\n    def __init__(self):\n        self.acc = {}\n    def open(self, name, balance=0):\n        self.acc[name] = balance\n    def balance(self, name):\n        return self.acc[name]\n"},
     "from bank import Bank\nb=Bank(); b.open('a',10); b.open('b')\nb.transfer('a','b',4); assert (b.balance('a'),b.balance('b'))==(6,4)\nfor args,e in ((('a','b',0),ValueError),(('a','b',-1),ValueError),(('a','zz',1),KeyError),(('zz','a',1),KeyError),(('a','b',7),ValueError)):\n    try: b.transfer(*args); raise AssertionError(args)\n    except e: pass\nassert b.acc=={'a':6,'b':4}",
     {"bank.py": "class Bank:\n    def __init__(self):\n        self.acc = {}\n    def open(self, name, balance=0):\n        self.acc[name] = balance\n    def balance(self, name):\n        return self.acc[name]\n    def transfer(self, src, dst, amount):\n        if amount <= 0:\n            raise ValueError('amount')\n        have, _ = self.acc[src], self.acc[dst]\n        if have < amount:\n            raise ValueError('funds')\n        self.acc[src] -= amount\n        self.acc[dst] += amount\n"})

# ---------------------------------------------------------------- ops
_log = "".join('{"ip": "%s", "path": "%s", "status": %d, "ms": %d}\n' % (
    ("10.0.4.99", "/api/checkout", 502, 420 + i * 5) if i < 18 else (f"10.0.1.{i % 20}", "/api/search", 200, 20 + i % 40)) for i in range(100))
task("log_report", "ops", "Read `access.jsonl` and write `report.json` with keys `total_5xx`, `top_ip` (the IP with the most 5xx) and `max_ms` (the highest ms among 5xx).",
     {"access.jsonl": _log}, "import json\nassert json.load(open('report.json'))=={'total_5xx':18,'top_ip':'10.0.4.99','max_ms':505}",
     {"report.json": '{"total_5xx": 18, "top_ip": "10.0.4.99", "max_ms": 505}'})

task("csv_sum", "ops", "Fix `agg.py` so `python3 agg.py data.csv` prints JSON mapping each name to its float total. Strip spaces and treat blank amounts as 0.",
     {"data.csv": "name,amount\nalice,10.50\nbob, 20.00 \nalice,4.50\ncharlie,\n",
      "agg.py": "import csv, json, sys\ntotals = {}\nwith open(sys.argv[1]) as f:\n    for row in csv.DictReader(f):\n        totals[row['name']] = totals.get(row['name'], 0) + int(row['amount'])\nprint(json.dumps(totals))\n"},
     "import subprocess as s,json\nr=s.run(['python3','agg.py','data.csv'],capture_output=True,text=True)\nassert json.loads(r.stdout)=={'alice':15.0,'bob':20.0,'charlie':0.0}",
     {"agg.py": "import csv, json, sys\ntotals = {}\nwith open(sys.argv[1]) as f:\n    for row in csv.DictReader(f):\n        totals[row['name']] = totals.get(row['name'], 0.0) + float(row['amount'].strip() or 0)\nprint(json.dumps(totals))\n"})

_git = "git init -q -b main && git config user.email t@example.com && git config user.name T && "
task("git_conflict", "ops", "This repository is in the middle of a merge conflict in `calc.py`. Keep `add`, `sub` and `mul`, and complete the merge commit.",
     {}, "import subprocess as s\no=lambda c:s.run(c,shell=True,capture_output=True,text=True).stdout.strip()\nassert o('git status --porcelain --untracked-files=no')==''\nassert len(o('git log -1 --format=%P').split())==2\nimport calc\nassert calc.add(2,3)==5 and calc.sub(5,2)==3 and calc.mul(3,4)==12",
     {"calc.py": "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n", "$": "git add calc.py && git commit -qm merge"},
     setup=_git + r"""printf 'def add(a, b):\n    return a + b\n' > calc.py && git add . && git commit -qm init && git checkout -qb f && printf '\ndef mul(a, b):\n    return a * b\n' >> calc.py && git commit -qam mul && git checkout -q main && printf '\ndef sub(a, b):\n    return a - b\n' >> calc.py && git commit -qam sub && ! git merge f >/dev/null""")

task("git_bisect", "ops", "Find the first commit where `double(5)` in `lib.py` stopped returning 10. Write its full hash to `bad.txt` and fix `lib.py`.",
     {}, "import subprocess as s,lib\nassert lib.double(5)==10\nh=s.run('git log --format=%H --grep=\"^rev 5$\"',shell=True,capture_output=True,text=True).stdout.strip()\nassert open('bad.txt').read().strip()==h",
     {"$": "git log --format=%H --grep='^rev 5$' > bad.txt; sed -i 's/x \\* 3/x * 2/' lib.py"},
     setup=_git + r"""for i in 1 2 3 4 5 6 7 8; do n=2; [ $i -ge 5 ] && n=3; printf "# rev $i\ndef double(x):\n    return x * $n\n" > lib.py; git add . && git commit -qm "rev $i"; done""")

task("git_recover", "ops", "`notes.txt` was deleted in an earlier commit. Restore its last contents to the working tree without changing any other file or rewriting history.",
     {}, "import subprocess as s\nassert open('notes.txt').read()=='v2 important\\n'\nassert open('other.txt').read()=='newer\\n'\nassert int(s.run('git rev-list --count HEAD',shell=True,capture_output=True,text=True).stdout)>=4",
     {"$": "git checkout -q HEAD~2 -- notes.txt"},
     setup=_git + "echo v1 > notes.txt && echo old > other.txt && git add . && git commit -qm a && echo 'v2 important' > notes.txt && git commit -qam b && git rm -q notes.txt && git commit -qm c && echo newer > other.txt && git commit -qam d")

task("systemd_unit", "ops", "Read `diag.log`, then fix `worker.service`: restart on failure after 5 seconds, a 512M memory limit, and start at boot under multi-user.target.",
     {"worker.service": "[Unit]\nDescription=Worker\n\n[Service]\nExecStart=/usr/bin/python3 /opt/app.py\nRestart=never\nMemoryMax=4M\n",
      "diag.log": "OOMKilled: exceeded MemoryMax=4M (peak 180M)\nnot restarted: Restart=never\n"},
     "import configparser as c\np=c.ConfigParser(strict=True); p.optionxform=str; p.read('worker.service')\ns=p['Service']\nassert s['Restart']=='on-failure' and s['RestartSec'] in('5','5s') and s['MemoryMax']=='512M'\nassert p['Install']['WantedBy']=='multi-user.target' and 'ExecStart' in s",
     {"worker.service": "[Unit]\nDescription=Worker\n\n[Service]\nExecStart=/usr/bin/python3 /opt/app.py\nRestart=on-failure\nRestartSec=5\nMemoryMax=512M\n\n[Install]\nWantedBy=multi-user.target\n"})

task("json_merge", "ops", "Deep-merge `override.json` into `base.json` and write `merged.json`. Objects merge key by key, null in the override deletes the key, and anything else replaces the value.",
     {"base.json": '{"a": {"x": 1, "y": 2}, "b": [1, 2], "c": 3, "d": {"k": 1}}', "override.json": '{"a": {"y": 5, "z": 6}, "b": [9], "c": null, "d": {"k": null}}'},
     "import json\nassert json.load(open('merged.json'))=={'a':{'x':1,'y':5,'z':6},'b':[9],'d':{}}",
     {"merged.json": '{"a": {"x": 1, "y": 5, "z": 6}, "b": [9], "d": {}}'})

task("rename_api", "ops", "Rename the function `get_data` to `load_records` everywhere in this package, including callers and `README.md`. Do not touch `get_data_dir`, which is a different function.",
     {"pkg/__init__.py": "from .core import get_data, get_data_dir\n", "pkg/core.py": "def get_data_dir():\n    return 'data'\n\ndef get_data():\n    return [get_data_dir()]\n",
      "main.py": "from pkg import get_data\nprint(len(get_data()))\n", "README.md": "Call `get_data()` to load. `get_data_dir()` returns the folder.\n"},
     "import re,pkg,subprocess as s\nassert pkg.load_records()==['data'] and pkg.get_data_dir()=='data' and not hasattr(pkg,'get_data')\nassert s.run(['python3','main.py'],capture_output=True,text=True).stdout=='1\\n'\nt=open('README.md').read(); assert 'load_records()' in t and 'get_data_dir()' in t and not re.search(r'\\bget_data\\b',t)",
     {"$": "sed -i -E 's/\\bget_data\\b/load_records/g' pkg/*.py main.py README.md"})

task("env_config", "ops", "`app.env` has duplicate keys, comments and quoted values. Write `app.json` with the final value of each key as a string: the last duplicate wins, surrounding quotes are removed, and comments and blank lines are ignored. A # inside quotes is part of the value.",
     {"app.env": "# main\nHOST=localhost\nPORT=80\n\nNAME=\"My App\"\nPORT=8080\nCOLOR='#fff'\n#DEBUG=1\n"},
     "import json\nassert json.load(open('app.json'))=={'HOST':'localhost','PORT':'8080','NAME':'My App','COLOR':'#fff'}",
     {"app.json": '{"HOST": "localhost", "PORT": "8080", "NAME": "My App", "COLOR": "#fff"}'})
