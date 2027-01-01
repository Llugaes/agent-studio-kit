"""Server-owned plug-in registry. Definitions carry IDs and typed configuration, never code."""
from dataclasses import dataclass
from typing import Literal
from pydantic import Field,ValidationError
from agent_runtime.graph import Strict, clean
from agent_runtime.providers import ModelBlocked, Problem, completion
import json,inspect,asyncio,copy
from agent_runtime import claim_evidence as evidence
from agent_runtime import inline_evidence as inline

class Empty(Strict):pass
class Binding(Strict):
    id:str=Field(pattern='^[a-z][a-z0-9_]{0,59}$')
    params:dict=Field(default_factory=dict,max_length=15)
class Verdict(Strict):
    status:Literal['allow','revise','hold']='allow'
    reason:str=Field(min_length=1,max_length=800)
    proof:dict|None=None
    replacement:str|None=Field(default=None,min_length=1,max_length=1200)

@dataclass(frozen=True)
class Reply:
    question:str
    answer:str
    receipts:tuple
    model:str
    classify:object
    meter:list|None=None
    declared:dict|None=None
    @property
    def used(self):return {x['op'] for x in self.receipts}

SLOTS={'session':'会话归属','memory':'用户记忆','compression':'异步压缩','context':'工作上下文','discovery':'MCP 发现',
       'evidence':'检索结果','tools':'调用限制','receipts':'工具回执','reply':'回复检查','verification':'结论与回执'}
REG={k:{} for k in SLOTS}
def register(slot,key,name,description,params=Empty,*,requires=(),version=1):
    def attach(fn):
        if key in REG[slot]:raise ValueError('Duplicate registration')
        REG[slot][key]=(fn,params,dict(id=key,name=name,description=description,version=version,
            requires=list(requires),business=fn.__module__.startswith('business.'),slot=slot))
        return fn
    return attach

def catalog():
    result=[]
    for slot,items in REG.items():
        options=[]
        for key,(fn,model,info) in items.items():
            meta=model.model_json_schema()['properties']
            try:src=inspect.getsource(fn) if info['business'] else ''
            except (OSError,TypeError):src=''
            options.append(dict(**info,params=meta,source=src,lines=len([s for s in src.splitlines() if s.strip()])))
        result.append(dict(slot=slot,title=SLOTS[slot],options=options))
    return result

def resolve(bindings,slot):
    b=bindings.get(slot,Binding(id='default'))
    if slot not in REG or b.id not in REG[slot]:raise Problem(f'未登记的策略 {slot}/{b.id}')
    fn,params,info=REG[slot][b.id]
    try:settings=params.model_validate(b.params,strict=True)
    except ValidationError as e:
        issue=e.errors()[0]
        raise Problem(info['name']+' 参数不符合要求 '+'.'.join(map(str,issue['loc']))+' '+issue['msg']) from e
    return fn,settings,info

def validate(d):
    available={a.op for a in d.abilities if not a.pinned}
    if available & {'context_edit','discover_mcp','load_groups','read_receipt','read_fields'}:raise Problem('与运行时保留工具重名。')
    if d.policies.get('receipts',Binding(id='default')).id=='adaptive':
        inline_check=d.policies.get('verification')
        if inline_check and inline_check.id=='inline' and inline_check.params.get('brief'):
            raise Problem('请先关闭生成时引用的旧版长回执摘要，避免二次折叠。')
    for slot in d.policies:
        fn,p,info=resolve(d.policies,slot)
        if slot=='tools' and info['id']=='progress':
            from agent_runtime import read_progress
            if (p.catalog or p.reuse or p.novelty) and p.catalogHash!=read_progress.identity(d.abilities):
                raise Problem('环境工具目录已经改变或未绑定。请重新核对候选。')
        if slot=='compression' and info['id']=='budget' and p.keep>=d.memoryTurns:
            raise Problem('保留轮数必须小于历史窗口。')
        if slot=='compression' and hasattr(p,'after') and (p.keep>=p.after or p.after>d.memoryTurns):
            raise Problem('压缩触发轮数必须大于保留轮数，且不超过 Agent 的历史窗口。')
        if info['id']=='managed' and d.memoryTurns<2:raise Problem('模型整理上下文至少需要 2 轮历史窗口。')
        if info['id'] in ('lazy','service','domain') and not any(a.kind=='mcp' for a in d.abilities):
            raise Problem('请先在能力页绑定可供发现的 MCP 工具。')
        if info['id'] in ('managed','lazy','service','domain') and (d.maxTools<1 or d.maxCalls<2):raise Problem('自主工具至少需要 2 次模型请求和 1 次工具预算。')
        lost=set(info['requires'])-available
        if lost:raise Problem('请先在能力页绑定 '+', '.join(sorted(lost))+'，再启用'+info['name']+'。')
        if (info['requires'] and d.maxTools==0):raise Problem('业务策略需要可用的工具预算。')
        if slot=='session' and info['id']!='default' and d.memoryTurns<4:raise Problem('持久会话至少保留四轮历史。')
    return d

def invoke(d,slot,*args):
    fn,params,_=resolve(d.policies,slot)
    return fn(params,*args)

def hook(d,slot,detail,status='allow',**extra):
    _,_,cfg=resolve(d.policies,slot)
    return dict(kind='policy',slot=slot,name=cfg['name'],policyId=cfg['id'],version=cfg['version'],
                business=cfg['business'],text=detail,status=status,**extra)

@register('session','default','打开时选择','由会话页决定长期复用或新建线程。')
def session(p,mode):return mode
@register('session','single','长期会话','同项目、玩家与配置版本复用一个会话。')
def single(p,mode):return 'single'
@register('session','multi','独立线程','每次新开一条线程，符合条件的偏好可共享。')
def multi(p,mode):return 'multi'

@register('memory','default','已确认的记忆','只读取当前用户已确认的偏好和原话摘录。')
def all_memory(p,entries):return entries
@register('memory','none','不注入记忆','保留记录，不向新请求注入跨会话偏好或摘录。')
def no_memory(p,entries):return []
class Memory(Strict):
    style:bool=Field(True,title='回答风格')
    language:bool=Field(True,title='回复语言')
    zone:bool=Field(False,title='常用时区')
    notes:bool=Field(False,title='已确认的原话摘录')
@register('memory','selected','按字段选择','只注入勾选的偏好。',Memory)
def selected(p,entries):return [e for e in entries if getattr(p,e['name'],False)]

@register('compression','default','按上下文用量','本机输入软预算 6000 Token。先精简旧工具结果，仍超预算或达到历史窗口时异步摘要。')
def auto(p,count,window):return window,2,None

class Pressure(Strict):
    inputTokens:int=Field(6000,ge=512,le=1000000,title='输入软预算 Token（预留回复后）')
    keep:int=Field(2,ge=2,le=15,title='至少保留的最近轮数')
@register('compression','budget','自定义输入预算','按可用输入 Token 控制后台摘要。以完整轮次保留近期对话，超出历史窗口时仍会合并。',Pressure)
def by_budget(p,count,window):return window,p.keep,None

def input_budget(d):
    _,p,info=resolve(d.policies,'compression')
    if info['id']=='default':return 6000
    if info['id']=='budget':return p.inputTokens
    return None
class Window(Strict):
    after:int=Field(5,ge=3,le=16,title='触发轮数')
    keep:int=Field(2,ge=2,le=15,title='保留原文轮数')
@register('compression','window','按轮次压缩','达到指定轮数后异步压缩，保留最近完整对话。',Window)
def window(p,count,limit):return p.after,p.keep,None
@register('compression','manual','手动触发','手动压缩较早轮次，超过历史窗口仍会截断。')
def manual(p,count,limit):return None,2,None

@register('context','default','完整历史','带上历史窗口内的对话和工具回执。')
def full(p,batches):return batches
class Recent(Strict):
    turns:int=Field(3,ge=1,le=16,title='最多使用最近几轮')
@register('context','recent','最近几轮','只保留最近 N 个完整轮次，不改后台原文。',Recent)
def recent(p,batches):return batches[-p.turns:]

class Managed(Strict):
    recent:int=Field(1,ge=1,le=8,title='始终保留最近几轮')
    start:int=Field(2,ge=2,le=16,title='开始整理的最少历史轮数')
    capacity:int=Field(3,ge=1,le=8,title='可额外展开的轮数')
    verifyRecall:bool=Field(False,title='核对旧轮引用、遗漏声明和历史百分比')
@register('context','managed','模型自主管理','最近的对话保留原文，较早的只给索引。模型可以展开、固定、替换或折叠整轮历史。',Managed)
def managed(p,batches):return batches

@register('discovery','default','直接提供工具','把已绑定的 MCP 工具和参数说明直接提供给模型。')
def eager(p):return None
class Lazy(Strict):
    threshold:int=Field(1,ge=1,le=32,title='启用发现的最少工具数')
    batch:int=Field(3,ge=1,le=12,title='每次最多展开的工具数')
@register('discovery','lazy','按需发现','仅在模型请求后展开授权工具的定义。少于门槛时直接提供。',Lazy)
def lazy(p):return p

class Grouped(Strict):
    threshold:int=Field(1,ge=1,le=42,title='启用分组的最少工具数')

@register('discovery','service','按 MCP 服务加载','模型按需选择一个或多个服务，一次加载服务内已绑定的全部工具。',Grouped)
def service(p):return p

@register('discovery','domain','按业务域加载','模型根据业务域名称按需加载整组工具。可跨服务分组，未填写业务域的工具归回其服务。',Grouped)
def domain(p):return p

@register('evidence','default','保留原始召回','保留检索服务返回的全部候选。')
def all_evidence(p,result):return result
class Hits(Strict):
    limit:int=Field(2,ge=1,le=10,title='最多保留条数')
@register('evidence','top','限制候选数量','按检索服务原排序保留前 N 条命中，不影响模型选择是否检索。',Hits)
def top(p,result):
    # This optional adapter only applies to tools using the sample search format.
    if not isinstance(result,dict) or not isinstance(result.get('hits'),list):return result
    return {**result,'hits':result['hits'][:p.limit]}

@register('tools','default','使用 Agent 预算','沿用已授权的能力和整轮调用上限。')
def allow(p,op,seen):return True
class Repeat(Strict):
    limit:int=Field(2,ge=1,le=8,title='每项能力最多调用次数')
@register('tools','repeat','限制重复调用','为每项顶层能力单独计数，包括修改重试。',Repeat)
def repeated(p,op,seen):return seen<p.limit

class ProgressOptions(Strict):
    catalog:bool=Field(False,title='使用宿主提供的参数枚举')
    reuse:bool=Field(False,title='对本轮相同的稳定读请求去重')
    finish:bool=Field(False,title='无进展或预算将尽时保留答复机会')
    novelty:bool=Field(False,title='提示本轮结果重合度，不拦截查询')
    catalogHash:str=Field(default='',max_length=64,title='宿主目录指纹')

@register('tools','progress','参数约束与无进展保护','按宿主登记的只读工具生效，允许模型重新决定调用。',ProgressOptions)
def progress(p,op,seen):return True

@register('receipts','default','完整回执','按原样发送业务工具返回的可见数据。')
def complete_result(p):return None

class AdaptiveView(Strict):
    stable:bool=Field(False,title='常驻读取工具，保持工具清单稳定')
    prioritize:bool=Field(True,title='优先保留工具说明中点名的字段')
    threshold:int=Field(1300,ge=500,le=32000,title='超过多少字符尝试折叠')
    preview:int=Field(1150,ge=250,le=8000,title='预览内容字符预算')
    page:int=Field(3500,ge=500,le=12000,title='单次展开内容字符预算')
@register('receipts','adaptive','按需展开字段','短结果直接返回。长结果先给结构和部分内容，由模型按路径读取字段，计入本轮工具预算。',AdaptiveView)
def adaptive_view(p):return p

@register('reply','default','模型自主','不运行额外回复检查。非空答复、工具权限、输出契约和用量边界始终生效。')
async def base(p,r):return Verdict(reason='已生成非空回复。')

class Retries(Strict):
    retries:int=Field(1,ge=0,le=2,title='最多自动修正次数')

@register('reply','grounded','只读查询须有回执','适合只处理事实查询的助手。必须有成功的业务工具回执，缺失时先要求模型修正。开放闲聊请使用其他策略。',Retries)
async def grounded(p,r):
    for item in r.receipts:
        if item.get('kind') not in ('local','workflow','mcp'):continue
        v=item.get('result')
        if v is None or v=='' or v=={} or v==[]:continue
        if isinstance(v,dict) and (v.get('error') or v.get('success') is False or v.get('found') is False or v.get('valid') is False or v.get('simulated') is True):continue
        return Verdict(reason='已收到业务工具回执。具体结论仍需核对。')
    return Verdict(status='revise',reason='没有成功的当轮业务回执，不能据此提供具体事实。请按用户目标自行选择工具查证，证据不足时如实说明。')

@register('verification','default','关闭核证','不核对结论与回执。单独配置的回复检查仍生效。')
async def unchecked(p,r):return Verdict(reason='未启用逐项核对。')

@register('verification','claims','逐项核对回执','用当前模型逐句核对事实和推论，追溯至本轮成功工具的字段。每稿增加一次检查。寒暄和澄清可免引。',evidence.Options)
async def claims(p,r):
    return await check_proof(p,r,evidence.review)

@register('verification','inline','生成时引用，按需核证','使用宿主登记的完整事实。直接引用由程序校验，自由文本和推论再交给模型。未登记的工具回退到逐项核对。',inline.Options)
async def inline_check(p,r):
    verdict=await check_proof(p,r,inline.review)
    if r.declared and r.declared['route']=='invalid':
        verdict.status='revise'
        verdict.reason='引用编号无效。本轮可用编号仅有 '+(' '.join(r.declared['available'][:24]) or '无')+'。只用已有的标记，其他事实根据已有回执写完整原文，不要自创编号。'
    return verdict

async def check_proof(p,r,reviewer):
    try:
        proof=await reviewer(p,r,r.meter)
    except ModelBlocked:
        raise
    except Exception as exc:
        detail=str(exc) if isinstance(exc,Problem) and str(exc) in ('答复超出逐项核查范围','核查未覆盖整份答复','检查预算不足') else '无法完成核查 · '+type(exc).__name__
        return Verdict(status='allow' if p.observe else 'hold',reason=detail,
                       proof=dict(observe=p.observe,rows=[],error=detail))
    gaps=[v for v in proof['rows'] if v['issue']]
    if gaps:
        if not proof['available']:
            return Verdict(status='allow' if p.observe else 'revise',proof=proof,
                reason='当前没有成功的业务回执。现在请先调用符合原问题的只读工具查证，等待真实返回再回答。禁止把指令和用户预设当作结果，无法核实时只说明无法确认。')
        notes=' / '.join(v['text'][:56]+' → '+v['issue'][:64] for v in gaps[:3])
        return Verdict(status='allow' if p.observe else 'revise',proof=proof,
            reason=f'{len(gaps)} 处需要补证。'+notes+'。重新回答最初的问题，直接给一份简短完整的最终答复。仅在缺少所问数据时补查，删除无据推断和多余解释，不讨论草稿、修正过程或检查意见。')
    count=sum(x['kind']!='free' for x in proof['rows'])
    return Verdict(reason=f'{count} 处事实或推论已找到回执依据。' if count else '未识别到需要引用的事实。',proof=proof)

class Review:
    def __init__(self,d,question,usage,slot='reply'):
        self.d,self.question,self.calls=d,question,usage
        self.memo={}
        self.fn,self.params,self.info=resolve(d.policies,slot)
        self.limit=getattr(self.params,'retries',0)
    async def classify(self,instruction,labels):
        key=(instruction,tuple(labels))
        if key not in self.memo:
            if len(self.memo)>=2 or len(self.calls)>=36:raise Problem('额外检查次数已用完。')
            schema={'type':'object','properties':{'quote':{'type':'string'},'label':{'type':'string','enum':list(labels)}},'additionalProperties':False,'required':['quote','label']}
            body=dict(messages=[dict(role='system',content=instruction),dict(role='user',content=self.question)],
                      temperature=0,max_tokens=120,response_format=dict(type='json_schema',json_schema=dict(name='classify',strict=True,schema=schema)))
            resp=await completion(self.d.model,body,self.calls,'策略检查')
            obj=json.loads(resp['choices'][0]['message']['content'])
            label=obj['label'];quote=obj['quote'].strip()
            if quote and quote not in self.question:raise Problem('分类证据不在原始请求中。')
            if label not in labels:raise Problem('检查分类超出范围。')
            self.memo[key]=(label,quote)
        return self.memo[key]
    async def run(self,answer,events,declared=None):
        receipts=tuple(copy.deepcopy(e) for e in events if 'op' in e)
        async with asyncio.timeout(100):
            return Verdict.model_validate(await self.fn(self.params,Reply(self.question,answer,receipts,self.d.model,self.classify,self.calls,declared)))

def guide():
    items=[dict(slot=x['slot'],title=x['title'],options=[{k:v for k,v in o.items() if k in ('id','name','description','params','requires')} for o in x['options']]) for x in catalog()]
    return json.dumps(items,ensure_ascii=False,separators=(',',':'))
async def edit(d,text,calls):
    prompt="""你是策略配置助手。只修改用户明确要求的已注册选项，不改指令或工具权限。返回 JSON 对象 {"changes":{"槽名":{"id":"策略ID","params":{"参数":值}}}}。只写变化的槽和明确要求的参数。没要求的参数不要动。保持同策略时可以只写 params。用户明确要求恢复模型自主、关闭所有回复核验时，将 reply 和 verification 都设为 default，若当前为 managed 同时将 context.params.verifyRecall 设为 false，保留其他设置。仅调整记忆、工具或压缩时禁止附加核验。恢复某项默认就给该槽 {"id":"default"}。没有匹配的现有能力或存在冲突时只返回 {"error":"简明说明缺少什么"}。不得生成代码、路径、新策略。只输出 JSON。以下是可用目录。"""
    payload=dict(current={k:v.model_dump() for k,v in d.policies.items()},abilities=[a.op for a in d.abilities],memoryTurns=d.memoryTurns,request=text)
    resp=await completion(d.model,dict(messages=[dict(role='system',content=prompt+guide()),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],temperature=0,max_tokens=1100),calls,'配置策略')
    try:
        obj=clean(resp['choices'][0]['message']['content'])
        if obj.get('error'):raise Problem(str(obj['error'])[:260])
        changes=obj['changes']
        if not isinstance(changes,dict) or not changes:raise Problem('没有可应用的策略变化。')
        result=d.model_copy(deep=True)
        for slot,v in changes.items():
            if slot not in SLOTS or not isinstance(v,dict) or set(v)-{'id','params'}:raise Problem('策略未注册或包含未知字段。')
            prev=d.policies.get(slot,Binding(id='default'))
            ident=v.get('id',prev.id)
            patch=v.get('params',{})
            if not isinstance(patch,dict):raise Problem('参数格式无效。')
            binding=Binding(id=ident,params={**(prev.params if ident==prev.id else {}),**patch})
            result.policies[slot]=binding
            resolve(result.policies,slot)
            if ident=='default':result.policies.pop(slot)
        return validate(result)
    except (KeyError,ValueError,TypeError,AttributeError) as exc:raise Problem('模型返回的策略格式无效。请指定策略和参数。') from exc
