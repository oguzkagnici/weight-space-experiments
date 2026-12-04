# helper: fresh lookup-chain puzzles of my own (set "clhold", not the selection set) with the evaluation prompt, for held-out read tests
import re
from wsp.editor import render_reason, reason_items
from wsp.reason import nhop_item
_ITEMS=reason_items()
_REF="rprac:nhop:3:0"
def prompt_of(content):
    p=render_reason(_REF); old=_ITEMS[_REF]["messages"][0]["content"]
    assert old in p
    return p.replace(old,content)
def my_items(hs=(3,4,5,6,7,8),per=15,tag="clhold"):
    out=[]
    for h in hs:
        for i in range(per):
            it=nhop_item(tag,h,i,salt="claude-g15-own:")
            q=it["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",q).group(1)
            out.append({"id":it["id"],"h":h,"start":start,"prompt":prompt_of(q),"gold":it["meta"]["gold"]})
    return out
if __name__=="__main__":
    its=my_items(); print(len(its), its[0]["id"], its[0]["prompt"][-160:])
