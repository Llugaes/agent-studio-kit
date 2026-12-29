"""Per-turn, per-operation observations. No result cache or tool selection."""
from collections import defaultdict
from hashlib import sha256
import re, unicodedata

_EXTRACTORS={}

def register(op, items):
    """An optional host-local projection to text fragments. Does not alter a tool schema."""
    _EXTRACTORS[op]=items

def registered(op):
    return op in _EXTRACTORS

def fragments(op, output):
    fn=_EXTRACTORS.get(op)
    if not fn:return None
    try:
        chunks=fn(output)
        if chunks is None:return None
        parts=[]
        for s in chunks:
            if not isinstance(s,str) or len(s)>8192 or len(parts)>=32:return None
            text=' '.join(unicodedata.normalize('NFC',s).split())
            if text:parts.append(text)
        return parts
    except Exception:
        # A display hint must not invalidate successful reads or trigger retries.
        return None

def signature(s):
    exact=sha256(s.encode()).digest()
    numbers=tuple(re.findall(r'[+-]?\d+(?:[.,]\d+)*',s))
    shingles=frozenset(s[i:i+5] for i in range(len(s)-4)) if 40<=len(s)<=2048 else frozenset()
    return exact,numbers,shingles

class Evidence:
    def __init__(self):
        self.seen=defaultdict(list)
        self.notes={}
    def observe(self,op,out,step):
        items=fragments(op,out)
        if items is None:return
        turn=step['round']
        prior=self.seen[op]
        # Concurrent sibling reads cannot have informed each other's decisions.
        older=[x for r,x in prior if r<turn]
        keys=[signature(s) for s in dict.fromkeys(items)]
        prior.extend((turn,k) for k in keys)
        same=near=0
        for exact,numbers,grams in keys:
            if any(x==exact for x,_,_ in older):same+=1
            elif grams and any(g and n==numbers and len(g & grams)>=.80*len(g | grams)
                               for _,n,g in older):near+=1
        fresh=len(keys)-same-near
        step['evidenceDelta']=dict(total=len(keys),same=same,similar=near,fresh=fresh,prior=bool(older))
        if older and (same or near or not keys) and step.get('callId'):
            self.notes[(op,step['callId'])]=(
                f'[检索观察] 与本轮此前同工具结果相比，去重后 {len(keys)} 条，原文重复 {same}，'
                f'文字相近 {near}，其余 {fresh}。相关性与是否补足信息由你判断。')
    def annotate(self,messages):
        # Transport view only. Never change the returned object, stored history or old prefix.
        if not self.notes:return
        active={}
        start=max((i for i,m in enumerate(messages) if m.get('role')=='user'),default=0)
        for i,m in enumerate(messages[start:],start):
            if m.get('role')=='user':active.clear()
            if m.get('role')=='assistant':
                for c in m.get('tool_calls') or []:active[c['id']]=c['function']['name']
            if m.get('role')!='tool' or not isinstance(m.get('content'),str):continue
            key=m.get('tool_call_id')
            note=self.notes.get((active.get(key),key))
            if note:messages[i]={**m,'content':m['content']+'\n'+note}
