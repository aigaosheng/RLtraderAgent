import re
import json

def getjsonsearch(content):
    lns = content.split("\n")
    res = {}
    action = re.findall("\*\*(SELL|HOLD|BUY)\*\*", content)
    if not len(action):
        action = re.findall("(SELL|HOLD|BUY)", content)
    if action:
        res["action"] = action[0]
    ky_now = ""
    kyset = ["summary", "insight", "query"]
    for vv in lns:
        is_found = False
        for ky in ["summary", "insight", "query"]:
            if f'"{ky}"' in vv.strip().lower():
                ky_now = ky
                res[ky_now] = vv.strip().strip(f'"{ky}":').strip("`")
                is_found = True
                break
        if not is_found:
            if len(ky_now):
                res[ky_now] += vv.strip().strip("`")
    return res
    
def getjson(content):
    try:
        lns = content.split("\n")
        ans = []
        pos1 = None
        for pos in range(len(lns)):
            # print(f"--- {lns[pos]}")
            if "```" in lns[pos]:
                pos1 = pos
                break
        pos2 = None
        if pos1 is not None:
            for pos in range(pos1 + 1, len(lns)):
                # print(f"--- {lns[pos]}")
                if "```" in lns[pos]:
                    pos2 = pos
                    break
        # print(f"*** {pos1}, {pos2}")
        # print(f"++++ ")
        # print(lns[pos1 + 1:pos2])
        if (pos1 is not None) & (pos2 is not None):
            lnc = json.loads("\n".join(lns[pos1 + 1:pos2]))  #lns[pos1 + 1:pos2] #
            # print(f"++++ {lnc}")
        else:
            lnc = getjsonsearch(content)
            # print(f"$$$$$")
        
        return lnc #lnc["TRADING_ACTION"]
    except:
        res = getjsonsearch(content)
        return res
    

if __name__ == "__main__":
    doc = """```json
    {
        "insight": [
            {
                "text": "The latest price movement shows a decrease from $219.800003 to an unknown value (since we don't have tomorrow's data).",
                "bullet_points": ["The volume has also decreased from 94604100.", "This could be a sign of selling pressure or a correction in the market."]
            }
        ],
        "summary": [
            {
                "text": "TSLA has been experiencing a downward trend since July 24, with a significant drop on July 25 and another decrease on July 26.",
                "bullet_points": ["The stock price is currently at $219.800003, which is lower than its recent highs.", "The volume has also decreased, indicating that fewer shares are being traded."]
            }
        ],
        "action": {
            "text": "HOLD"
        },
        "query": {
            "text": "Stocks with similar price trend after a significant drop"
        }
    }
    ```"""

    x = getjson(doc)
    x1 = getjsonsearch(doc)
    print(x)