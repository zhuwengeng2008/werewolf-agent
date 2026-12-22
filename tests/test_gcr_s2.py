"""GCR-S2C boundary and lawful-input invariants."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from good_coordination import PublicCouncil
from seer.gcr_s2 import parse_statement,decide
from shared_strategy import SEATS

class TestGcrS2(unittest.TestCase):
    def test_parser(self):
        cases=[
          ("我最怀疑4号。",None,"4号",()),
          ("这轮我票4，建议集中。","4号",None,()),
          ("今天我会投4号。","4号",None,()),
          ("今天集中票给4号。","4号",None,()),
          ("四号没有证据就踩2号，有点带节奏。",None,None,("4号",)),
          ("4号只凭2号一句“先观察”就归3号，逻辑太薄。",None,None,("4号",)),
          ("我今天投4号。理由是4号没有依据就归票。","4号",None,("4号",)),
          ("如果4号没有证据就踩2号，我今天投4号。",None,None,()),
          ("2号说：“4号没有证据就踩3号。”",None,None,()),
          ("2号说4号没有证据就踩3号。",None,None,()),
          ("4号没有证据就踩2号吗？",None,None,()),
          ("昨天4号没有证据就踩2号。",None,None,()),
          ("4号不是没有依据就归票。",None,None,()),
          ("4号没有证据就踩2号，但3号的理由不合理。",None,None,()),
          ("4号没有证据就踩2号。5号没有依据就归票。",None,None,()),
          ("我今天投4号。我撤回刚才的话。",None,None,()),
          ("我今天投4号或5号。",None,None,()),
          ("我今天投4号。今天我票5。",None,None,()),
          ("4号没有依据就归票，但后来有具体理由。",None,None,()),
          ("4号没有依据就归票。更正：我说错了。",None,None,()),
        ]
        for text,intent,focus,crit in cases:
            with self.subTest(text=text):
                s=parse_statement("1号",text)
                self.assertEqual((s.intent,s.focus,tuple(r[0] for r in s.criticism)),(intent,focus,crit))
    def test_dependency(self):
        self.assertTrue(parse_statement("1号","2号已表示投4号。我今天投4号。").dependent)
        self.assertFalse(parse_statement("1号","4号没有依据就归票。我今天投4号。").dependent)
    def make(self,me,gold,a,b,c,d,extra=(),omit=None):
        p=PublicCouncil("seer")
        def add(status,name=None,message=None,day=1):
            p.ingest(SimpleNamespace(status=status,name=name,message=message,round=day))
        add("start",me);add("night_info",message="昨晚平安夜")
        for seat,t in ((gold,f"{a}没有依据就归票。"),(a,f"我今天投{gold}。"),(b,f"今天建议投{a}。"),(c,"我暂不锁票。"),(d,"我继续听。")):
            if seat!=omit:add("discuss",seat,t)
        for status,name,msg,day in extra:add(status,name,msg,day)
        return p
    def test_admission(self):
        with patch.dict(os.environ,{"SEER_GCR_S2":"on","GOOD_TEAM_COORDINATION":"on"}):
            for i,me in enumerate(SEATS):
                gold,a,b,c,d=(SEATS[(i+j)%6] for j in range(1,6))
                allowed=[s for s in SEATS if s!=me]
                scores={s:0 for s in allowed if s!=gold}
                for variant,extra,omit,side,day,score_override,plan,expected in [
                    ("positive",(),None,"好人",1,{},None,a),
                    ("no_grounded_vote",(("discuss",a,"我继续听。",1),),None,"好人",1,{},None,None),
                    ("echoed_gold",(("discuss",gold,b+"已表示投"+a+"。我今天投"+a+"。",1),),None,"好人",1,{},None,None),
                    ("echoed_second_source",(("discuss",b,c+"已表示投"+a+"。我今天投"+a+"。",1),),None,"好人",1,{},None,None),
                    ("missing",(),d,"好人",1,{},None,None),
                    ("black",(),None,"狼人",1,{},None,None),
                    ("day2",(),None,"好人",2,{},None,None),
                    ("old_strong",(),None,"好人",1,{c:4},None,None),
                    ("old_plan",(),None,"好人",1,{},c,None),
                    ("withdrawal",(("discuss",gold,"我撤回刚才的话。",1),),None,"好人",1,{},None,None),
                    ("rival",(("discuss",c,"我是预言家。昨晚查验"+d+"是好人。",1),),None,"好人",1,{},None,None),
                    ("future",(("discuss",c,"未来发言",2),),None,"好人",1,{},None,None),
                    ("conflicting_settlement",(("night_info",a,a+"出局",1),),None,"好人",1,{},None,None),
                    ("same_day_ballot",(("vote",d,b,1),),None,"好人",1,{},None,a),
                    ("duplicate",(("discuss",gold,a+"没有依据就归票。",1),),None,"好人",1,{},None,a),
                    ("ambiguous",(("discuss",gold,a+"没有依据就归票。"+c+"没有依据就归票。",1),),None,"好人",1,{},None,None),
                ]:
                    with self.subTest(seat=me,variant=variant):
                        council=self.make(me,gold,a,b,c,d,extra,omit)
                        actual,_,_=decide(council.snapshot(day,allowed),council.journal,[(gold,side)],dict(scores,**score_override),allowed,day,plan)
                        self.assertEqual(actual,expected)
                council=self.make(me,gold,a,b,c,d)
                with patch.dict(os.environ,{"SEER_GCR_S2":"off"}):
                    self.assertIsNone(decide(council.snapshot(1,allowed),council.journal,[(gold,"好人")],scores,allowed,1)[0])
if __name__=="__main__":unittest.main()
