"""Optional per-turn protections. Only host-declared stable reads can be coalesced."""
import copy, asyncio; from agent_runtime import novelty
from jsonschema import Draft202012Validator
from agent_runtime.providers import Problem
from agent_runtime.checkpoints import digest
from agent_runtime.options import apply_step, stable_tools

_CHOICE_FIELDS={}
_STABLE=set()

def stable_read(op, *, choices=None):
    """Host registration, never sourced from an agent draft. JSON Schema fields only."""
    fields={}
    for field,description_and_values in (choices or {}).items():
        description,values=description_and_values
        values=list(dict.fromkeys(values))
        if not values or len(values)>250 or not all(isinstance(x,str) and 0<len(x)<=128 for x in values):
            raise ValueError('Expected bounded string choices')
        fields[field]={'description':description,'enum':values}
    if op in _CHOICE_FIELDS and _CHOICE_FIELDS[op]!=fields:
        raise ValueError('Stable read already registered')
    _CHOICE_FIELDS[op]=fields
    _STABLE.add(op)

def contract(abilities):
    return {a.op:_CHOICE_FIELDS[a.op] for a in abilities if a.op in _STABLE}

def identity(abilities):
    return digest(contract(abilities))

def schema(op,base):
    if not _CHOICE_FIELDS.get(op):return base
    narrowed=copy.deepcopy(base)
    for key,extra in _CHOICE_FIELDS[op].items():
        prop=narrowed['properties'][key]
        if prop.get('type')!='string' or any(not Draft202012Validator(prop).is_valid(x) for x in extra['enum']):
            raise Problem('宿主的候选值不符合既有工具参数。')
        prop.update(extra)
    return narrowed

class Progress:
    def __init__(self,d,seen,settings):
        self.settings,self.d,self.seen=settings,d,seen
        self.pending={}
        self.done={}
        self.reused = {}
        self.outputs=set()
        self.evidence=novelty.Evidence() if settings.novelty else None
        self.stalled=0

    def project(self,body,n,step):
        if self.evidence:self.evidence.annotate(body['messages'])
        # Similarity is never a stop signal.
        from .execution import current
        run = current.get()
        rules = run.options.tools.rules if run else ()
        limited = n >= self.d.maxCalls or sum(self.seen.values()) >= self.d.maxTools
        stopping = self.stalled >= 2 and (self.settings.finish or "finish_on_no_progress" in rules)
        finish = limited and (self.settings.finish or "reserve_final_answer" in rules)
        if run and "stop" in self.d.options.steps:
            counters = dict(model_request=n, tools=dict(self.seen), stalled=self.stalled, limited=limited)
            requested = apply_step(self.d.options, "stop", counters, lambda _: stopping or finish)
            if type(requested) is not bool:
                raise Problem("停止条件必须返回布尔值。")
            stopping = requested
        if not stopping and not finish:
            return False
        final={'final_result'} if self.d.contract else set()
        kept=[t for t in body.get('tools',[]) if t['function']['name'] in final]
        if kept:
            body['tools']=kept
            body['tool_choice']={'type':'function','function':{'name':'final_result'}}
        else:
            for field in ('tools','tool_choice','parallel_tool_calls'):body.pop(field,None)
        reason = '已到本轮预算边界' if limited else '连续调用未产生新信息' if self.stalled>=2 else '满足业务收尾条件'
        if run:
            run.record("stop", number=n, reason="budget" if limited else "no_progress" if self.stalled >= 2 else "host")
        step(kind='policy',slot='tools',name='保留答复机会',text=reason,status='finish')
        last=body['messages'][-1]
        if not run and last['role']=='tool' and isinstance(last.get('content'),str):
            body['messages'][-1]={**last,'content':last['content']+'\n[运行环境提示] '+reason+'。请用已有事实回答，依据不足时说明局限或追问必要信息，不能猜测数据或声称操作成功。'}
        return True

    async def read(self,op,args,rules,span,call):
        # Rejected requests never reach a business tool. Never rewrite the argument.
        for field,rule in _CHOICE_FIELDS.get(op,{}).items():
            if self.settings.catalog and field in args and args[field] not in rule['enum']:
                span['progress']='invalid'
                self.stalled+=1
                return '未执行。参数 '+field+' 不属于工具声明的枚举。仅在现有依据明确时选用合法值，否则请澄清。'
        async def execute():
            out=await call()
            if self.evidence and op in _STABLE:self.evidence.observe(op,out,span)
            return out
        if op not in _STABLE and not stable_tools.get(op):
            return await execute()
        def result_key(out):
            progress_key = stable_tools.get(op)
            value = progress_key(copy.deepcopy(out)) if callable(progress_key) else out
            return digest([op, value])

        if not self.settings.reuse:
            out = await execute()
            if self.d.options and "finish_on_no_progress" in self.d.options.tools.rules:
                result = result_key(out)
                self.stalled = self.stalled + 1 if result in self.outputs else 0
                self.outputs.add(result)
            return out
        canonical={**{k:p['default'] for k,p in rules.get('properties',{}).items() if 'default' in p},**args}
        key=digest([op,canonical])
        if key in self.pending:
            await self.pending[key].wait()
        if key in self.done:
            self.stalled+=1
            number, call_id = self.done[key]
            self.reused[number, call_id] = (span["round"], span["callId"])
            span.update(progress="duplicate", reusedFrom=number, reusedCallId=call_id)
            return "本轮已读取，复用已授权的结果。"
        self.pending[key]=asyncio.Event()
        signal=self.pending[key]
        try:
            out=await execute()
            result=result_key(out)
            self.done[key] = (span['round'], span['callId'])
            if result in self.outputs:
                span['progress']='unchanged'
                self.stalled+=1
            else:
                self.stalled=0
                self.outputs.add(result)
            return out
        finally:
            self.pending.pop(key,None)
            signal.set()
