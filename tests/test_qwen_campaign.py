import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'bench'))
import qwen_campaign as q


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.text = ' '.join(q.matrix.NEEDLE_EXPECTED)
        self.row = dict(prompt_tokens=q.FULL, target=q.FULL, completion_tokens=512,
                        decode=15, prefill=100, peak_vram_mib=3750, test_methods=8,
                        failures=[], pi=True, correct=16, label_ppl=1.1)

    def test_exact_only(self):
        for name in q.PROFILES:
            cfg = q.profile(name)
            self.assertEqual(cfg['env']['STRATA_ROUTE_TAIL_SKIP'],'0')
            self.assertEqual(cfg['env']['STRATA_ROUTE_PRIOR'],'0')
            args = cfg['args']
            self.assertLessEqual(int(args[args.index('--spec')+1]),4)

    def test_rejections(self):
        self.assertEqual(q.validate(self.row,self.text),[])
        for field,value in [('completion_tokens',511),('prompt_tokens',110000),
                            ('peak_vram_mib',3751),('decode',float('nan')),('reused',10000)]:
            self.assertTrue(q.validate(dict(self.row,**{field:value}),self.text))
        for answer in ['',self.text+' NaN', self.text+'\n'+('a long repeated line here\n'*15)]:
            self.assertTrue(q.validate(self.row,answer))

    def test_quality(self):
        self.assertTrue(q.qualified(self.row,self.row))
        for change in [dict(pi=False),dict(correct=15),dict(label_ppl=1.12),
                       dict(test_methods=7),dict(failures=['length'])]:
            self.assertFalse(q.qualified(dict(self.row,**change),self.row))
