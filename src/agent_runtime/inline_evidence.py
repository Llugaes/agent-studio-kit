"""Turn-scoped answer references. Only registry-owned full sentences qualify for local rendering."""
import re,json
from functools import lru_cache
from pydantic import Field, create_model
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from agent_runtime import claim_evidence as evidence

GUIDE="""答复引用协议。工具回执中的 citations 是本轮可直接引用的完整句子。在最终答复正文（若有 message 则在 message 内）直接写对应的 [[R编号]]，系统会自动把标记替换为完整句子。多个标记各占一行。能用标记回答的内容只写标记，不要重复抄数值、添加标题或装饰。只选实际需要的句子，答全所有子问题。需要比较、条件说明或无合适引用时，另起一行写简短自然语言，仍须有真实依据。禁止猜编号或引用历史编号，未查证的内容按原要求自行调用工具。不要向用户解释协议。"""
TOKEN=re.compile(r'\[\[R([1-9]\d{0,3})\]\]')
FIELD=re.compile(r'\{(/[^{}:]*)(?::(money|list))?\}')
REGISTRY={}

class Options(evidence.Options):
    parts:bool=Field(False,title='结构化答复按句声明（需宿主支持）')
    brief:bool=Field(False,title='长回执先给摘要，可按需展开')

@lru_cache(maxsize=32)
def segmented_type(schema,field):
    if field not in schema.model_fields or schema.model_fields[field].annotation is not str:
        raise ValueError('Adapter must declare a plain string field')
    return create_model('Cited'+schema.__name__,__base__=schema,**{
        field:(list[str],Field(min_length=1,max_length=40,
            description='按顺序列出正文。每项优先只填一个 citations 中的 [[R编号]]，程序会替换成完整事实。没有引用才写自己的句子。每项只说一次，不另加复述。'))})

def merge_parts(schema,field,output):
    values=output.model_dump()
    values[field]='\n'.join(x.strip() for x in values[field] if x.strip())
    return schema.model_validate(values)

def register_facts(op,templates):
    """Trusted host configuration only. No format-string evaluation or model-authored rules."""
    if not isinstance(templates,list) or not 1<=len(templates)<=16:
        raise ValueError('Expected a bounded list of projections')
    checked=[]
    for entry in templates:
        rule={'text':entry} if isinstance(entry,str) else dict(entry)
        template=rule['text']
        if not isinstance(template,str) or len(template)>360 or not FIELD.search(template) or re.search(r'[{}]|\[\[|\]\]',FIELD.sub('',template)):
            raise ValueError('Expected literal text and {/json/pointer} fields')
        if set(rule)-{'text','when','each','match','review'}:raise ValueError('Unknown projection option')
        checked.append(rule)
    REGISTRY[op]=checked

def pointer(root,path):
    if not path.startswith('/'):raise KeyError(path)
    for part in path[1:].split('/'):
        k=part.replace('~1','/').replace('~0','~')
        if isinstance(root,list) and k.isdigit():root=root[int(k)]
        elif isinstance(root,dict):root=root[k]
        else:raise KeyError(path)
    return root

def safe(v):
    if isinstance(v,bool) or not isinstance(v,(str,int,float)):raise ValueError()
    s=str(v)
    if not s or len(s)>128 or not re.fullmatch(r'[\w.+ %:/@-]+',s) or s.lower() in ('nan','inf','-inf'):raise ValueError()
    return s

def project(e,idx):
    if not evidence.eligible(e) or not e.get('callId'):return
    obj=e['result']
    if isinstance(obj,dict) and (obj.get('truncated') or obj.get('partial')):return
    for rule in REGISTRY.get(e['op'],[]):
        try:
            if not all(pointer(obj,k)==v for k,v in rule.get('when',{}).items()):continue
            seq=pointer(obj,rule['each']) if 'each' in rule else [obj]
            if not isinstance(seq,list):continue
        except (KeyError,IndexError,TypeError):continue
        for pos in range(min(12,len(seq))):
            path=lambda s:s.replace('/*/',f'/{pos}/')
            refs=[]
            def add(p,v):
                refs.append(dict(receipt=idx,callId=e['callId'],round=e.get('round'),op=e['op'],
                                 name=e.get('name',e['op']),path=p,value=v))
            def sub(m):
                p=path(m[1])
                v=pointer(obj,p)
                if m[2]=='list':
                    if not isinstance(v,list) or not 1<=len(v)<=12:raise ValueError()
                    for j,item in enumerate(v):add(p+'/'+str(j),item)
                    return '、'.join(map(safe,v))
                add(p,v)
                if m[2]=='money':
                    if type(v) not in (float,int):raise ValueError()
                    return safe(decimal_text(v))
                if rule.get('review') and isinstance(v,str) and 0<len(v)<300 and '[[' not in v and ']]' not in v:
                    return v.strip()
                return safe(v)
            try:
                if not all(pointer(obj,path(k))==pointer(e.get('resolvedArgs',e.get('args',{})),v)
                           for k,v in rule.get('match',{}).items()):continue
                text=FIELD.sub(sub,rule['text'])
                if len(text)<=460 and 1<=len(refs)<=16:
                    yield dict(text=text,refs=refs,kind='fact',issue='',via='local',review=bool(rule.get('review')))
            except (ValueError,TypeError,IndexError,KeyError,InvalidOperation):continue

def decimal_text(value):
    return str(Decimal(str(value)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))

def directory(value):
    # A bounded hint about omitted information, never used as proof.
    names=[]
    fields=[]
    for path,v in evidence.leaves(value):
        bits=path.split('/')[1:]
        if bits and bits[-1] in ('name','title','label') and len(names)<8:
            if isinstance(v,str) and len(v)<=48 and v not in names:names.append(v)
        if len(fields)<14:
            key=next((k for k in bits if k not in ('data','result','items','rows') and not k.isdigit()),'')
            if key and len(key)<=40 and key not in fields:fields.append(key)
        if len(names)>=8 and len(fields)>=14:break
    return {'sections':fields,'names':names}

class TurnIndex:
    def __init__(self,brief=False):
        self.brief=brief
        self.archive={}
        self.facts={}
        self.count=0
        self.remaining=4800

    def attach(self,event):
        self.count+=1
        additions={}
        for fact in project(event,self.count):
            if len(self.facts)>=96 or self.remaining<len(fact['text']):break
            code='[[R'+str(len(self.facts)+1)+']]'
            self.facts[code]=fact
            additions[code]=fact['text']
            self.remaining-=len(fact['text'])
        if not additions:return event['result']
        if self.brief and not any(self.facts[code]['review'] for code in additions) and len(json.dumps(event['result'],ensure_ascii=False))>1800:
            key='T'+str(self.count)
            self.archive[key]=event['result']
            return {'citations':additions,'receipt':key,'partial':True,'index':directory(event['result']),
                    'notice':'这是局部摘要。问题涉及未展示的细节时，请先调用 read_receipt 读取此编号；不能按摘要断言数据缺失。'}
        return {'citations':additions,'result':event['result']}

    def reader(self,before,step):
        async def read_receipt(receipt:str)->dict:
            before('read_receipt')
            exists=receipt in self.archive
            step(kind='policy',slot='verification',policyId='inline',name='展开本轮长回执',version=1,business=False,
                 status='allow' if exists else 'hold',operation='read_receipt',text=receipt+(' · 已读取原始回执，未重复调用业务工具。' if exists else ' · 不是本轮可展开编号。'))
            return {'result':self.archive[receipt]} if exists else {'success':False,'error':'仅允许读取本轮已返回的 T 编号。'}
        return read_receipt

    def parse(self,raw,events):
        receipts=[x for x in events if x.get('op')]
        # The model may reproduce a whole canonical sentence verbatim. Only a
        # unique, exact line match can act as an implicit reference.
        by_text={}
        for code,fact in self.facts.items():
            by_text.setdefault(fact['text'],[]).append(code)
        def substitute(line):
            keys=by_text.get(line.strip(),[])
            return keys[0] if len(keys)==1 else line
        original=raw
        # Collapse only verbatim expansions adjacent to their own marker.
        # Never infer equivalence from shared numbers or overlapping words.
        for code in dict.fromkeys(match[0] for match in TOKEN.finditer(raw)):
            if code in self.facts:
                rendered=re.escape(self.facts[code]['text'])
                marker=re.escape(code)
                raw=re.sub(f'(?:{marker}\\s*{rendered}|{rendered}\\s*{marker})',lambda m:code,raw)
        raw='\n'.join(substitute(line) for line in raw.split('\n'))
        tokens=TOKEN.findall(raw)
        keys=['[[R'+k+']]' for k in tokens]
        leftover=TOKEN.sub('',raw)
        invalid=bool(re.search(r'\[\[|\]\]|\[R\d+\]',leftover)) or len(keys)>40
        rows=[]
        for key in keys:
            row=self.facts.get(key)
            if not row:
                invalid=True
                continue
            idx=row['refs'][0]['receipt']
            if idx>len(receipts) or row not in project(receipts[idx-1],idx):
                invalid=True
                continue
            rows.append({**row,'declaration':key})
        if invalid:
            return dict(text=original,route='invalid',available=list(self.facts),declarations=keys,rows=[dict(kind='gap',text='引用声明',issue='编号缺失、无效或未绑定本轮成功回执',refs=[],via='local')])
        pure=bool(keys) and not any(r['review'] for r in rows) and re.fullmatch(r'[\s，,、。；;]*',leftover) and len(keys)==len(set(keys))
        text='\n'.join(row['text'] for row in rows) if pure else TOKEN.sub(lambda m:self.facts[m[0]]['text'],raw)
        return dict(text=text,route='local' if pure else 'model',declarations=keys,
                    explicit=['[[R'+x+']]' for x in TOKEN.findall(original)],rows=rows)

async def review(opts,r,calls):
    draft=r.declared
    if draft and draft['text']==r.answer and draft['route'] in ('local','invalid'):
        return dict(rows=draft['rows'],route=draft['route'],declarations=draft['declarations'],explicit=draft.get('explicit',[]),
                    observe=opts.observe,available=len(draft['rows']),clipped=False)
    # Any uncontrolled language can change the meaning of adjacent claims. Check it in context.
    proof=await evidence.review(opts,r,calls)
    proof.update(route='model',declarations=draft['declarations'] if draft and draft['text']==r.answer else [])
    proof['explicit']=draft.get('explicit',[]) if draft and draft['text']==r.answer else []
    for row in proof['rows']:row['via']='model'
    return proof


def deduplicate(text,declared,proof):
    """Remove only standalone expansions already proved by the same tool fields in preceding prose."""
    if not declared or not proof or proof.get('route')!='model' or proof.get('error') or proof.get('observe'):
        return text,proof
    rows=proof['rows']
    if any(r.get('issue') for r in rows) or [r['text'] for r in rows]!=evidence.lines(text):
        return text,proof
    candidates={r['text'] for r in declared['rows'] if not r.get('review')}
    before=set()
    remaining=[]
    output=[]
    removed=[]
    offset=0
    for line in text.splitlines():
        n=len(evidence.lines(line))
        subset=rows[offset:offset+n]
        offset+=n
        if not subset or any(r['kind']!='fact' or not r['refs'] for r in subset):
            output.append(line)
            remaining.extend(subset)
            before.clear()
            continue
        keys={(ref['receipt'],ref['callId'],ref['path']) for row in subset for ref in row['refs']}
        values=set(evidence.numbers(line))
        if line.strip() in candidates and keys<=before and values<=set(evidence.numbers(' '.join(output))):
            removed.append(line.strip())
            continue
        output.append(line)
        remaining.extend(subset)
        before.update(keys)
    if not removed or offset!=len(rows):return text,proof
    candidate='\n'.join(output).strip()
    if [r['text'] for r in remaining]!=evidence.lines(candidate):return text,proof
    return candidate,dict(proof,rows=remaining,removed=removed)
