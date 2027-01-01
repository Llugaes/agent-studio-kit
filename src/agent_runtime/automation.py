"""Goal-driven Studio. The Agent owns the loop. No execution graph in the agent contract."""
import asyncio,json,hashlib,time,uuid
from contextlib import nullcontext
from datetime import datetime,timezone
from typing import Literal
from pydantic import Field
from pydantic_ai import Agent,Tool,UsageLimits,ModelRetry
from pydantic_ai.messages import ModelRequest,UserPromptPart,ModelResponse,TextPart
import re
from agent_runtime import policy, business, receipt_view
from agent_runtime.autonomy import RuntimeView
from agent_runtime.tool_evidence import present as present_tool_text
from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai._framing import lookalike_note_announcement
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI
import httpx2
from jsonschema import Draft202012Validator, ValidationError as SchemaError
from agent_runtime.providers import ROOT, Problem, models, completion, cache_stats, CUSTOM
from .registry import CatalogMap, notify, check_access, permitted
from . import structured, tracing
from .providers import AccessDenied, MissingEvidence, ModelBlocked
from .history import summary_positions
from agent_runtime.graph import ID, Strict, Graph, Ask, issues, clean
from agent_runtime.resources import tools, servers, skills, session, active_data, mcp_result
from agent_runtime.runtime import execute
from agent_runtime import checkpoints, transport_policy, read_progress, execution
from .options import RuntimeOptions, apply_step, steps

class Block(Strict):
    id:ID
    title:str=Field(min_length=1,max_length=80)
    text:str=Field(min_length=1,max_length=11000)
    enabled:bool=True

class Routine(Strict):
    id:ID
    description:str=Field(min_length=1,max_length=500)
    graph:Graph

class Ability(Strict):
    op:ID
    kind:Literal['skill','mcp','local','workflow']
    name:str=Field(min_length=1,max_length=96)
    description:str=Field(min_length=1,max_length=1300)
    body:str=Field(default="",max_length=12000)
    pinned:bool=False
    returns:str=Field(default='',max_length=600,exclude_if=lambda v:not v)
    avoid:str=Field(default='',max_length=600,exclude_if=lambda v:not v)
    skillVersion:int|None=Field(default=None,ge=1,exclude_if=lambda v:v is None)
    domain:str=Field(default="",max_length=50,exclude_if=lambda v:not v,pattern=r"^[^\r\n]*$")
    graph:Graph|None=None

# Hosts register structured response contracts at startup. Definitions only select a key.
contracts=CatalogMap("contracts")
contract_settings=CatalogMap("contract_settings")
# Only trusted host registrations opt into concurrency. Drafts cannot grant it.
parallel_safe = CatalogMap('parallel')
host_access=CatalogMap('access')
from contextvars import ContextVar
tool_span: ContextVar[dict | None] = ContextVar('tool_span',default=None)
def mark_service(start_ms,end_ms,source):
    span=tool_span.get()
    if span is not None:
        span.update(serviceStartMs=start_ms,serviceEndMs=end_ms,source=source)

def can_parallel(a):
    return (a.kind=='local' and a.op in parallel_safe or
            a.kind=='mcp' and tools.get(a.op,{}).get('parallelSafe') is True or
            a.kind=='skill')

class Definition(Strict):
    options: RuntimeOptions | None = Field(None, exclude_if=lambda value: value is None)
    quoteToolText:bool=Field(default=False,exclude_if=lambda v:not v)
    parallelism:int=Field(default=1,ge=1,le=4,exclude_if=lambda n:n==1)
    contract:ID|None=Field(default=None,exclude_if=lambda v:v is None)
    policies:dict[str,policy.Binding]=Field(default_factory=dict,max_length=10,exclude_if=lambda v:not v)
    version:Literal['agent.v3']='agent.v3'
    model:str="chat"
    name:str=Field(min_length=1,max_length=90)
    purpose:str=Field(min_length=1,max_length=500)
    blocks:list[Block]=Field(min_length=1,max_length=32)
    abilities:list[Ability]=Field(default_factory=list,max_length=42)
    maxCalls:int=Field(default=8,ge=1,le=16)
    maxTools:int=Field(default=7,ge=0,le=24)
    memoryTurns:int=Field(default=6,ge=0,le=16)

class Design(Strict):
    text:str=Field(min_length=1,max_length=5000)
    model:str="chat"
    current:Definition|None=None
    selected:str=""
    disabled:list[str]=Field(default_factory=list,max_length=160)
    grants:list[str]=Field(default_factory=list,max_length=100)
    extra:list[Ability]=Field(default_factory=list,max_length=24)
    required:list[str]=Field(default_factory=list,max_length=42)

class Turn(Strict):
    definition:Definition
    text:str=Field(min_length=1,max_length=5000)
    case:Literal["A","B","C","D","E"]="A"
    history:list[list[dict]]=Field(default_factory=list,max_length=16)
    remoteOK:bool=False

def fingerprint(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]

def assembled(d):
    return "\n\n".join([b.text for b in d.blocks if b.enabled]+[a.body for a in sorted(d.abilities,key=lambda x:x.op) if a.kind=="skill" and a.pinned])

def available():
    result={}
    def add(op,kind,name,description,**kwargs):
        result[op]=Ability(op=op,kind=kind,name=name,description=description,**kwargs)
    for k,(name,desc,fn) in business.TOOLS.items():add(k,'local',name,desc)
    for k,v in tools.items():add(k,'mcp',v['name'],v['description'] or v['name'],domain=v.get('domain',''))
    for k,v in skills.items():add("skill_"+k,"skill",v["name"],"查阅"+v["name"]+"的方法和要求。",body=v["body"])
    return result

def check(d):
    policy.validate(d)
    if d.options:
        cfg = d.options
        names = {item.op for item in d.abilities}
        if cfg.tools.skill_mode == "catalog" and "load_skill" in names:
            raise Problem("Skill 目录模式保留 load_skill 名称。")
        if cfg.context.history.layout == "messages" and cfg.context.history.mode != "segmented":
            raise Problem("按消息追加历史需要 segmented_history。")
        unknown = set(cfg.tools.by_name) - names - execution.HELPERS
        if cfg.context.receipts:
            unknown.update(set(cfg.context.receipts.keep_by_tool) - names)
        if unknown:
            raise Problem("选项引用未绑定的工具 · " + ", ".join(sorted(unknown)))
        if any(pair not in steps for pair in cfg.steps.items()):
            raise Problem("项目没有登记指定的生命周期方法。")
        summary_model = cfg.context.history.compress.model
        if summary_model and summary_model not in models():
            raise Problem("摘要模型未连接。")
        if cfg.context.history.mode == "segmented" and not d.memoryTurns:
            raise Problem("分段历史需要启用会话历史。")
    if d.contract:
        if d.contract not in contracts:raise Problem("本进程未注册此输出协议。")
    if d.model not in models():raise Problem("当前模型未连接。")
    if not assembled(d) or len(assembled(d))>42000:raise Problem("启用的指令为空或超过 42000 字。")
    if len({b.id for b in d.blocks})!=len(d.blocks) or len({a.op for a in d.abilities})!=len(d.abilities):raise Problem("有重复的能力或段落 ID。")
    catalog=available(); external=False
    for a in d.abilities:
        if a.skillVersion and a.kind!='skill':raise Problem('版本引用仅限 Skill。')
        if a.domain and a.kind!='mcp':raise Problem('业务域仅可用于 MCP 工具。')
        if a.op in business.TOOLS and a.kind!='local':raise Problem('业务工具注册类型不符。')
        if a.pinned and a.kind!="skill":raise Problem("只有 Skill 可以常驻。")
        if a.kind=="skill" and not a.body:raise Problem(a.name+" 缺少指令。")
        if a.kind=="workflow" and a.graph:
            problems=issues(a.graph,tools,skills)
            if problems:raise Problem(a.name+" · "+problems[0])
            if any(n.model not in ("inherit",d.model) or n.tools for n in a.graph.nodes):external=True
        elif a.graph is not None:raise Problem("仅 Workflow 允许携带子图。")
        elif a.kind!='skill':
            if a.kind == "workflow":
                raise Problem("缺少工作流内容。")
            if a.op not in catalog or catalog[a.op].kind != a.kind:
                raise Problem(a.name + " 不在已注册的能力目录中。")
        if a.kind == "mcp":
            external = True
    return external
verify=check

def design_policies(obj,current,request,*,retry=False):
    """Treat unrequested checks as suggestions to omit, never as an implicit default.
    Quoted intent is a design aid only. The user still reviews and applies the diff.
    """
    prior=current.policies if current else {}
    updates=obj.pop('policies',{}) or {}
    quotes=obj.pop('reviewRequest',{})
    if not isinstance(updates,dict) or not isinstance(quotes,dict):raise ValueError('策略与原文引句必须为对象。')
    for key in ('reply','verification','context'):
        if key not in updates:continue
        quote=quotes.get(key)
        if isinstance(quote,str) and len(quote.strip())>=2 and quote.strip() in request:continue
        old=prior.get(key,policy.Binding(id='default'))
        new=policy.Binding.model_validate(updates[key])
        changed=(old!=new if key!='context' else
                 bool(old.params.get('verifyRecall'))!=bool(new.params.get('verifyRecall')))
        if retry and changed:
            raise ValueError('缺少 '+key+' 的操作原文。用户确实指定核验策略时，在 JSON 顶层另加 reviewRequest 对象，键为 '+key+'，值为本轮 request 中的连续原文。没有明确要求就撤销这项变更。')
        if key!='context':
            updates.pop(key)
        else:
            old=prior.get(key)
            held=old and old.id=='managed' and old.params.get('verifyRecall')
            if held and updates[key].get('id')!='managed':
                updates.pop(key)
            elif updates[key].get('id')=='managed':
                params=updates[key].setdefault('params',{})
                if held:params['verifyRecall']=True
                else:params.pop('verifyRecall',None)
    return {**prior,**updates}

async def generate(req,calls):
    catalog={k:a for k,a in available().items() if a.kind!='mcp' or k in req.grants}
    catalog={k:a for k,a in catalog.items() if k not in req.disabled}
    catalog.update({a.op:a for a in req.extra if a.kind=="workflow" and a.graph})
    current=req.current
    if current:catalog.update({a.op:a for a in current.abilities})
    if req.selected and current:
        d=current.model_copy(deep=True)
        item=next((b for b in d.blocks if b.id==req.selected),None)
        if req.selected.startswith('ability:'):item=next((a for a in d.abilities if 'ability:'+a.op==req.selected),None)
        if not item:raise Problem('编辑对象已不存在。')
        field='text' if isinstance(item,Block) else ('body' if item.kind=='skill' else 'description')
        if field=='description':
            allowed={'description','returns','avoid'}
            guide='只允许调整当前工具的说明。根据用户要求只输出有变化字段组成的 JSON 对象，键限 description（用途）、returns（返回字段和单位）、avoid（适用边界）。只写用户要求改变的事项，不修改参数合同、权限或实现。无法满足时返回空对象。输出内容用简体中文。'
            current_fields={k:getattr(item,k) for k in sorted(allowed)}
            messages=[dict(role='system',content=guide),dict(role='user',content=json.dumps(dict(request=req.text,tool=item.op,original=current_fields,parameters=parameters(item)),ensure_ascii=False))]
            z=await completion(d.model,dict(messages=messages,temperature=0,max_tokens=1100),calls,'修改工具说明')
            try:
                patch=clean(z['choices'][0]['message']['content'])
                if not isinstance(patch,dict) or set(patch)-allowed or not all(isinstance(v,str) for v in patch.values()):raise ValueError()
                for field,value in patch.items():setattr(item,field,value.strip())
                d=Definition.model_validate(d.model_dump())
            except Exception:raise Problem('工具说明修改无效。可调整用途、返回字段或使用边界。')
            check(d)
            return d
        messages=[dict(role='system',content='只按用户要求改写所选指令。保留其他约束，只返回可直接保存的指令正文，不用标题、解释或代码块。'),dict(role='user',content=json.dumps(dict(original=getattr(item,field),request=req.text),ensure_ascii=False))]
        z=await completion(d.model,dict(messages=messages,max_tokens=1700),calls,"修改指令")
        setattr(item,field,z['choices'][0]['message']['content'].strip())
        if isinstance(item,Ability) and item.kind=='skill':item.skillVersion=None
        d=Definition.model_validate(d.model_dump());check(d);return d
    desc=[dict(id=a.op,kind=a.kind,name=a.name,description=a.description[:160]) for a in catalog.values()]
    old=current.model_dump(exclude={'abilities','version','model'}) if current else None
    if old:old.update(ids=[v.op for v in current.abilities])
    msg=[dict(role="system",content=(ROOT/'designer.md').read_text('utf8')+'\n策略目录'+policy.guide()+"\n能力目录\n"+json.dumps(desc,ensure_ascii=False)),dict(role='user',content=json.dumps(dict(request=req.text,current=old,required=req.required),ensure_ascii=False))]
    for attempt in range(3):
        response=await completion(current.model if current else req.model,dict(messages=msg,temperature=.15,max_tokens=3700),calls,'设计 Agent')
        raw=response["choices"][0]["message"].get('content') or ""
        try:
            obj=clean(raw)
            ids=list(dict.fromkeys(obj.pop("ids",[])+req.required))
            if any(k not in catalog for k in ids):raise ValueError("请只选目录内的 ID")
            obj.pop('contract',None)
            obj['parallelism']=current.parallelism if current else 1
            if current and current.contract:obj['contract']=current.contract
            if current:
                obj['quoteToolText'] = current.quoteToolText
                if current.options:
                    obj["options"] = current.options.model_copy(deep=True)
            obj['policies']=design_policies(obj,current,req.text,retry=attempt==0)
            d=Definition(**obj,model=current.model if current else req.model,abilities=[catalog[k] for k in ids])
            check(d);return d
        except (TypeError,ValueError,KeyError,AttributeError,Problem) as exc:
            error=str(exc)[:360]
            msg.extend([dict(role='assistant',content=raw[:10000]),dict(role='user',content="只修正这些错误，返回完整定义。"+error)])
    raise Problem("模型未能生成合规配置。"+error)


class Meter(httpx2.AsyncBaseTransport):
    def __init__(self,d,calls,wire,step,emit,view,system):
        self.view,self.instructions=view,system
        self.d,self.calls,self.wire,self.step,self.emit=d,calls,wire,step,emit
        self.tool_rounds = []
        self.finalizing = False
        self.stop_reason = None

    async def handle_async_request(self,request):
        raw = await request.aread()
        response = await self.decision(json.loads(raw))
        if response is None:
            # An unconstrained draft is only a stop signal. Never return or replay it as the answer.
            self.finalizing = True
            self.stop_reason = "no_tool_selected"
            response = await self.decision(json.loads(raw))
        self.view.projections.clear()
        return httpx2.Response(200, json=response, request=request)

    async def decision(self, obj):
        msgs=obj['messages']
        self.view.project(msgs)
        if self.d.quoteToolText:
            sources = transport_policy.tool_sources(msgs, self.view.skill_names)
            quoted = present_tool_text(msgs, True)
            for i, (_, skill) in sources.items():
                if skill:
                    quoted[i] = msgs[i]
            obj['messages'] = msgs = quoted
        systems=[m['content'] for m in msgs if m['role'] in ('system','developer')]
        system=systems[0] if systems else ''
        for note in systems[1:]:
            # The pinned SDK adds this exact notice before a native validation retry.
            if note == lookalike_note_announcement(system_role=True):
                continue
            match=re.fullmatch(r'The following tool\(s\) are now available: (`[a-zA-Z0-9_:-]+`(?:, `[a-zA-Z0-9_:-]+`)*)',note)
            if not match or not {s.strip('`') for s in match[1].split(', ')}<=self.view.allowed() & (self.view.loaded|{'read_fields'}):
                raise Problem('工具增量声明与本轮目录不符。')
        schema=obj.get("tools",[])
        names=[t['function']['name'] for t in schema]
        expected=list(self.view.allowed())
        structured.prepare_wire(obj, self.view.output_mode)
        if self.d.contract and self.view.output_mode == "tool":
            expected.append("final_result")
        if system!=self.instructions or sorted(names)!=sorted(expected):
            raise Problem("实际出站的指令或能力与当前授权清单不符，已停止。")
        if names:obj["parallel_tool_calls"]=self.d.parallelism>1
        if n_calls:=sum(c['stage'].startswith('模型 ') for c in self.calls):
            if n_calls>=self.d.maxCalls:raise Problem("本轮决策次数已用完。")
        if len(self.calls)>=36:raise Problem("达到总调用上限。")
        n=len(self.wire['rounds'])+1
        journal = checkpoints.active.get()
        run = execution.current.get()
        limit = journal.limit if journal else run.options.context.input_limit if run else None
        if run and "fit" in run.options.steps:
            requested = apply_step(run.options, "fit", limit, lambda value: value)
            if type(requested) is not int or requested <= 0:
                raise Problem("输入预算必须为正整数。")
            limit = min(requested, limit) if limit else requested
        if n == 1:
            self.window = transport_policy.Window.from_history(msgs, self.view)
        window = self.window.copy()
        if self.view.progress and self.view.progress.reused:
            transport_policy.reuse_results(msgs, window, self.tool_rounds, self.view.progress.reused)
        entry: dict = dict(systemHash=fingerprint(system), announcements=systems[1:],
                     mcp=sorted(self.view.loaded), working=self.view.snapshot() if self.view.managed else None)
        self.wire["rounds"].append(entry)
        self.emit({"pending":"等候第 "+str(n)+" 次模型选择"})
        original = obj.copy()

        def prepare(attempt, retry):
            # The previous attempt may have removed a native constraint or pruned history.
            attempt = attempt or n
            obj.clear()
            obj.update(original, messages=msgs.copy())
            closing = self.view.progress and self.view.progress.project(obj, attempt, self.step)
            choosing = False
            if self.view.constraint_phase == "final":
                last = attempt >= self.d.maxCalls
                if self.finalizing or closing or last or not obj.get("tools"):
                    self.stop_reason = self.stop_reason or ("budget" if last else "tools_exhausted")
                    self.finalizing = True
                    for key in ("tools", "tool_choice", "parallel_tool_calls"):
                        obj.pop(key, None)
                else:
                    choosing = True
                    obj.pop("response_format", None)
                    obj.pop("ebnf", None)
            signature = checkpoints.digest(obj) if journal else None
            previous_size = entry.get("inputBudget", {}).get("after")
            budget = transport_policy.fit_attempt(obj, limit, self.view.projections, window.copy(), retry,
                                                  previous_size=previous_size)
            schema = obj.get("tools", [])
            visible = [tool["function"]["name"] for tool in schema]
            messages = obj["messages"]
            entry.update(toolHash=fingerprint(schema), requestHash=fingerprint([messages, schema]),
                         roles=[m["role"] for m in messages], messageKeys=[fingerprint(m) for m in messages],
                         parallelToolCalls=obj.get("parallel_tool_calls", False), visibleTools=visible,
                         output_mode="choose" if choosing else self.view.output_mode, inputBudget=budget)
            if n == 1:
                self.wire.update(system=system, toolNames=visible, **entry)
            return signature, budget

        def send():
            def request(before_send):
                return completion(self.d.model, obj, self.calls, "模型 "+str(n), prepare=before_send)
            return transport_policy.prepared_step(request, prepare)

        if journal:
            if str(n) in journal.run["models"]:
                entry["replayed"] = True
            resp, budget = await journal.decision(n, obj, self.calls, send, prepare)
        else:
            resp, budget, _ = await send()
        if run:
            run.record('input', number=n, limit=limit, **budget)
        names = entry["visibleTools"]
        batch=resp["choices"][0]["message"].get('tool_calls') or []
        chosen=[t["function"]["name"] for t in batch]
        if set(chosen) - set(names):
            raise AccessDenied("模型请求了本次未授权或不可用的工具。")
        ids=[t.get('id') for t in batch]
        self.step(kind="model",name="模型选择",chosen=chosen,callIds=ids,number=n,usage=self.calls[-1],visibleTools=names)
        if len(batch)>1 and (not all(ids) or len(ids)!=len(set(ids))):
            raise Problem("同一轮的工具请求缺少唯一调用 ID。")
        if self.stop_reason:
            self.view.stop_reason = self.stop_reason
        if batch:
            self.tool_rounds.append(n)
        if entry["output_mode"] == "choose" and not batch:
            return None
        return resp

async def query(op,args):
    info=tools[op]
    if info.get('access','read')!='read' and (not checkpoints.operation_key.get() or not checkpoints.active.get()):
        raise Problem('此 MCP 工具需要通过业务会话的权限检查。')
    server=servers[info['server']]
    if 'invoke' in server:
        Draft202012Validator(info['schema']).validate(args)
        return await server['invoke'](op,args)
    Draft202012Validator(info['schema']).validate(args)
    run = execution.current.get()
    connection = session(server, timeout=run.tool_timeout(op)) if run else session(server)
    async with asyncio.timeout(None if run else 42):
        async with connection as s:
            receipt=await s.call_tool(info['name'],arguments=args)
    return mcp_result(receipt,info['name'])

def schema(properties):
    return dict(type="object",properties=properties,required=list(properties),additionalProperties=False)
def tool_description(a):
    return '\n'.join([a.description,*(['返回字段和含义：'+a.returns] if a.returns else []),*(['使用边界：'+a.avoid] if a.avoid else [])])
def parameters(a):
    if a.op in business.TOOLS:return TypeAdapter(business.TOOLS[a.op][2]).json_schema()
    if a.kind=='mcp':return tools[a.op]["schema"]
    if a.graph:return schema({"task":{"type":"string","description":"子任务和必要参数"}})
    return schema({})

async def act(turn,emit=lambda x:None,*,context_note='',context_applied=False):
    run = execution.Execution(turn.definition) if turn.definition.options else None
    token = execution.current.set(run)
    try:
        result = await _act(turn, emit, context_note=context_note, context_applied=context_applied)
        if run:
            result["runtime"] = run.report()
        return result
    finally:
        execution.current.reset(token)


async def _act(turn, emit, *, context_note='',context_applied=False):
    d=turn.definition
    if check(d) and not turn.remoteOK:raise Problem('请先确认本轮外部调用。')
    active_data.set(turn.case)
    events=[];calls=[];wire={"rounds":[]};start=time.monotonic()
    def step(**kw):
        events.append(kw);emit({"event":kw})
    history=turn.history[-d.memoryTurns:] if d.memoryTurns else []
    if not context_applied:
        if d.options and d.options.context.history.mode != "segmented":
            history = apply_step(d.options, "history", history, lambda rows: policy.invoke(d, "context", rows))
        else:
            history=policy.invoke(d,'context',history)
    # No review object or receipt copies on the ordinary Agent Loop.
    def reviewer(slot):
        binding=d.policies.get(slot)
        if binding and binding.id!='default':
            return policy.Review(d,turn.text,calls,slot)
    proposal=reviewer('reply')
    verification=reviewer('verification')
    index=policy.inline.TurnIndex(verification.params.brief) if verification and verification.info['id']=='inline' else None
    revised={}
    run = execution.current.get()
    seen={}
    history_views={}
    read_previews = {}
    journal = checkpoints.active.get()
    skill_ops = {a.op for a in d.abilities if a.kind == "skill"}
    def can_read_skill(name):
        return (not journal or journal.modes[name] != "deny") and permitted(name)
    for item in d.abilities:
        if item.pinned and (not can_read_skill(item.op) or journal and journal.modes[item.op] != "read"):
            raise AccessDenied("未授权的常驻 Skill。")
    skill_catalog = run and run.options.tools.skill_mode == "catalog"
    loaded_skills = set()
    corrected = False
    def before(op):
        if sum(seen.values())>=d.maxTools:raise Problem('已用完本轮能力调用预算。')
        ok=policy.invoke(d,'tools',op,seen.get(op,0))
        if 'tools' in d.policies:step(**policy.hook(d,'tools',op+' 第 '+str(seen.get(op,0)+1)+' 次'+('，允许调用' if ok else '，已达单项上限'),'allow' if ok else 'hold'))
        if not ok:raise Problem('已达到 '+op+' 的重复调用限制，本轮暂停。')
        if run:
            run.reserve(op, seen)
        seen[op]=seen.get(op,0)+1
        limit=d.policies.get('tools')
        if limit and limit.id=='repeat' and not policy.invoke(d,'tools',op,seen[op]):
            view.exhausted.add(op)
            step(**policy.hook(d,'tools',op+' 已达到本轮上限，后续模型请求隐藏该工具，仍可使用其他能力或答复。'))
    try:
        prior=ModelMessagesTypeAdapter.validate_python([msg for batch in history for msg in batch])
        for msg in prior:
            if any(p.part_kind not in ("text","user-prompt","tool-call","tool-return","retry-prompt") for p in msg.parts):raise ValueError()
            for p in msg.parts:
                if p.part_kind in ("user-prompt","tool-return") and not isinstance(p.content,(str,dict,list,int,float,bool,type(None))):raise ValueError()
                if p.part_kind=="user-prompt" and not isinstance(p.content,str):raise ValueError()
    except Exception:raise Problem('历史消息无效，请用独立问题重试。')
    step(kind="input",name="用户",text=turn.text)
    view=RuntimeView(d,history,step,before)
    view.exhausted = {name for name in skill_ops & view.direct if not can_read_skill(name)}
    options=d.policies.get('tools')
    view.progress=read_progress.Progress(d,seen,policy.resolve(d.policies,'tools')[1]) if options and options.id=='progress' else None
    if run and (run.options.tools.rules or "stop" in d.options.steps):
        settings = view.progress.settings if view.progress else policy.ProgressOptions()
        if "reuse_stable_reads" in run.options.tools.rules:
            settings.reuse = True
        view.progress = read_progress.Progress(d, seen, settings)
    options=policy.invoke(d,'receipts')
    receipt_config = run.options.context.receipts if run else None
    if receipt_config and 'receipts' not in d.policies:
        if not (index and index.brief):
            options = receipt_config
    archive=receipt_view.ReceiptView(options) if options else None
    if archive:
        view.helpers.append(archive.tool(d,before,step))
        if not options.stable:view.exhausted.add('read_fields')
    recall=view.managed and view.params.verifyRecall and bool(view.shelf)
    if index and index.brief:
        view.helpers.append(Tool(index.reader(before,step),name='read_receipt',sequential=True,
            description='用本轮工具返回的 receipt 编号（如 T1）展开完整数据。需要摘要没有的字段或细节时使用，无需重新调用原始工具。'))
    if run:
        available = view.direct | set(view.pool) | {tool.name for tool in view.helpers}
        available = {name for name in available - (view.exhausted & skill_ops) if run.allowed(name, seen)}
        selected = set(apply_step(d.options, "tools", sorted(available), lambda names: names))
        if not selected.issubset(available):
            raise Problem("工具选择超出已授权范围。")
        view.eligible = lambda name: name in selected and run.allowed(name, seen)
    if view.managed:
        prior=ModelMessagesTypeAdapter.validate_python([msg for batch in view.initial_history for msg in batch])
    prefix = []
    if isinstance(context_note, list):
        view.summary_positions = set(journal.run.get("summary_positions", []) if journal
                                     else summary_positions(context_note))
        if history:
            raise Problem("分段消息和原始历史只能提供一份。")
        for entry in context_note:
            content = entry.get("content") if isinstance(entry, dict) else None
            if not isinstance(entry, dict) or not isinstance(content, str):
                raise Problem("历史消息无效。")
            if entry.get("role") == "user":
                prefix.append(ModelRequest(parts=[UserPromptPart(content=content)]))
            elif entry.get("role") == "assistant" and prefix and isinstance(prefix[-1], ModelRequest):
                prefix.append(ModelResponse(parts=[TextPart(content=content)]))
            else:
                raise Problem("历史消息角色无效。")
    elif context_note:
        prefix.append(ModelRequest(parts=[UserPromptPart(content=context_note)]))
    prior = prefix + prior
    view.packed = bool(journal and journal.run.get("packed_history"))
    view.prefix = prefix
    view.skill_names = skill_ops | ({"load_skill"} if skill_catalog else set())
    slots=asyncio.Semaphore(d.parallelism)
    def implementation(a):
        safe=can_parallel(a) and a.kind != "skill"
        shape=parameters(a)
        if view.progress and view.progress.settings.catalog:
            shape=read_progress.schema(a.op,shape)
        journal=checkpoints.active.get()
        if journal and journal.modes[a.op]!='read':safe=False
        validator = Draft202012Validator(shape)
        async def invoke(ctx,/,**args):
            with tracing.step("tool", op=a.op, round=len(wire["rounds"])) as trace:
                trace.capture(arguments=args, call_id=ctx.tool_call_id)
                return await invoke_traced(ctx, args, trace)

        async def invoke_traced(ctx, args, trace):
            nonlocal corrected
            # Reserve repeat and turn budgets before any task can suspend.
            before(a.op)
            queued=time.monotonic()
            decision=len(wire['rounds'])
            per_tool = run.semaphores.get(a.op) if run else None
            async with per_tool or nullcontext(), slots:
                started=time.monotonic()
                span: dict = dict(round=decision,callId=ctx.tool_call_id,parallelSafe=safe,
                          startMs=round((started-start)*1000,3),queueMs=round((started-queued)*1000,3))
                notify("before_tool_call", op=a.op, round=decision, call_id=ctx.tool_call_id)
                token=tool_span.set(span)
                children=[];nested=[]
                failure=None
                try:
                    check_access(a.op)
                    if journal and journal.modes[a.op] == "deny":
                        raise AccessDenied("宿主禁止此工具。")
                    if not journal and (host_access.get(a.op, "read") != "read"
                                        or a.kind == "mcp" and tools[a.op].get("access", "read") != "read"):
                        raise AccessDenied("该操作只允许通过业务会话执行。")
                    if a.kind == "mcp":
                        view.check_target(a.op)
                    if a.kind in ("local", "mcp", "skill"):
                        try:
                            validator.validate(args)
                        except SchemaError as exc:
                            path = ".".join(map(str, exc.absolute_path)) or "$"
                            hint = f"未执行。参数 {path} 不符合 {exc.validator} 约束。"
                            if exc.validator == "enum":
                                hint += "允许值 " + json.dumps(exc.validator_value, ensure_ascii=False)[:320]
                            elif exc.validator == "required" and isinstance(exc.validator_value, list):
                                missing = [k for k in exc.validator_value if k not in exc.instance]
                                hint += "缺少字段 " + ", ".join(missing)[:320]
                            trace.meta["category"] = span["category"] = "retryable_input_error"
                            step(kind="tool_error", name=a.name, op=a.op, category="retryable_input_error",
                                 field=path, constraint=exc.validator, round=decision)
                            if corrected:
                                raise Problem("工具参数修正后仍不合规。") from None
                            corrected = True
                            raise ModelRetry(hint) from None
                    async def execute_once():
                        async def call():
                            return await execute_bound(args,children,nested)
                        return await run.tool(a.op, call) if run else await call()
                    async def dispatch():
                        if journal:
                            return await journal.tool(decision,ctx.tool_call_id,a.op,args,
                                         execute_once,children,nested)
                        return await execute_once()
                    if journal:
                        saved = journal.run["tools"].get(f"{decision}/{ctx.tool_call_id}")
                        trace.meta["replayed"] = bool(saved and saved["state"] == "done")
                    if a.kind == "skill":
                        trace.meta["skill_version"] = a.skillVersion
                        key = (a.op, a.skillVersion)
                        if key in loaded_skills:
                            span["progress"] = "duplicate"
                            out = "本轮已加载该版本，继续使用先前的规则。"
                        else:
                            out = await dispatch()
                            loaded_skills.add(key)
                        span["skillVersion"] = a.skillVersion
                    elif view.progress and (not journal or journal.modes[a.op]=='read'):
                        out=await view.progress.read(a.op,args,shape,span,dispatch)
                    else:
                        out=await dispatch()
                    trace.capture(result=out)
                except BaseException as exc:
                    failure=type(exc).__name__
                    if isinstance(exc, AccessDenied):
                        category = "access_denied"
                    elif journal and journal.paused:
                        category = journal.run["status"]
                    elif isinstance(exc, ModelRetry):
                        category = "retryable_input_error"
                    else:
                        category = "upstream_failure"
                    trace.meta.setdefault("category", category)
                    if not isinstance(exc, (ModelRetry, asyncio.CancelledError)) and "category" not in span:
                        step(kind="tool_error", name=a.name, op=a.op, category=trace.meta["category"], round=decision)
                    if (journal or not safe or d.parallelism == 1 or isinstance(exc, (AccessDenied, ModelBlocked))
                            or not isinstance(exc, (TimeoutError, Problem, ConnectionError))):
                        raise
                    out={'success':False,'error':'本次只读调用未完成，缺失信息不可作为事实。','reason':type(exc).__name__}
                finally:
                    tool_span.reset(token)
                    trace.meta.update(error=failure, queue_ms=span["queueMs"],
                                      ms=round((time.monotonic()-started)*1000, 3),
                                      progress=span.get("progress"))
                    notify("after_tool_call", **trace.meta)
                span['endMs']=round((time.monotonic()-start)*1000,3)
                event=dict(kind=a.kind,name=a.name,op=a.op,args=args,result=out,children=children,ms=round(span['endMs']-span['startMs']),usage=cache_stats(nested) if nested else None,**span)
                if a.kind == "skill":
                    step(**event)
                    return out
                if "reusedFrom" in span:
                    # Reuse the original projection, including its optional compact fallback.
                    preview = read_previews.get((span["reusedFrom"], span["reusedCallId"]))
                    if preview:
                        view.projections[ctx.tool_call_id] = preview
                    step(**event)
                    return out
                visible=index.attach(event) if index else out
                remembered=out
                if visible is not out and 'receipt' in visible:
                    remembered={'summary':list(visible['citations'].values()),'partial':True}
                can_read = sum(seen.values()) < d.maxTools and decision + 1 < d.maxCalls
                keep = receipt_config.keep_by_tool.get(a.op, []) if receipt_config else []
                if run:
                    can_read = can_read and view.eligible("read_fields") and run.attempts + 1 < d.maxCalls
                success = not isinstance(out, dict) or not (out.get("error") or out.get("success") is False or out.get("ok") is False)
                custom_receipt = run and "receipt" in run.options.steps
                if archive and can_read:
                    item = journal.run["tools"].get(f"{decision}/{ctx.tool_call_id}") if journal else None
                    def default_receipt(value, *, extra_keep_fields=()):
                        projection = {**event, "result": value}
                        result = archive.attach(projection, tool_description(a), checkpoint=item,
                                                keep_fields=[*keep, *extra_keep_fields])
                        if "receiptView" in projection:
                            event["receiptView"] = projection["receiptView"]
                        return result
                    projected = apply_step(d.options, "receipt", out, default_receipt, tool=a.op, success=success)
                    if "receiptView" not in event and projected is not out:
                        visible = remembered = projected
                    if 'receiptView' in event:
                        if not seen.get('read_fields'):view.exhausted.discard('read_fields')
                        if index and visible is not out:visible={**visible,'result':projected}
                        else:visible=projected
                        remembered={'partial':True,'preview':projected['preview'],'notice':'历史摘要，详情需重新查询。'}
                elif custom_receipt and visible is out:
                    def project_current(value, *, extra_keep_fields=()):
                        if archive and success and isinstance(value, (dict, list)):
                            return receipt_view.project(value, keep_fields=[*keep, *extra_keep_fields])
                        return value
                    visible = remembered = apply_step(d.options, "receipt", out, project_current,
                                                      tool=a.op, success=success)
                elif archive and success and visible is out and isinstance(out,(dict,list)):
                    def fallback():
                        return receipt_view.pack(receipt_view.project(out, keep_fields=keep))
                    view.projections[ctx.tool_call_id] = fallback
                    if run:
                        run.record("receipt", op=a.op, reason="no_read_budget")
                if view.progress and view.progress.settings.reuse and ctx.tool_call_id in view.projections:
                    read_previews[decision, ctx.tool_call_id] = view.projections[ctx.tool_call_id]
                if visible is not out:
                    history_views[(a.op,ctx.tool_call_id)]=(visible,remembered)
                step(**event)
                return visible
        async def execute_bound(args,children,nested):
            emit(dict(pending="调用 "+a.name))
            if a.kind=='mcp':
                view.check_target(a.op)
                out=await query(a.op,args)
                evidence=d.policies.get('evidence')
                if evidence and evidence.id!='default':
                    raw=out
                    out=policy.invoke(d,'evidence',raw)
                    if out is not raw:step(**policy.hook(d,'evidence','按显式配置筛选工具结果。'))
            elif a.kind=='skill':out=a.body
            elif a.kind=='local':
                import inspect
                fn = business.TOOLS[a.op][2]
                if inspect.iscoroutinefunction(fn):
                    out = await fn(**args)
                else:
                    out = await asyncio.to_thread(fn, **args)
            elif a.graph:
                req=Ask(text=args["task"],graph=a.graph,allowed=list({k for n in a.graph.nodes for k in n.tools}),skills=list(skills),model=d.model,remoteOK=turn.remoteOK)
                try:out=await execute(req,nested,children,budget=36-len(calls))
                finally:calls.extend(nested)
            else:
                raise Problem("缺少工作流内容。")
            if a.kind != "skill" and adapter and hasattr(adapter,'project_tool'):
                out=adapter.project_tool(a.op,args,out)
            return out
        return invoke, shape, safe

    def bind(a):
        invoke, shape, safe = implementation(a)
        return Tool.from_schema(invoke,name=a.op,description=tool_description(a),json_schema=shape,takes_ctx=True,sequential=not safe or d.parallelism==1)
    if 'context' in d.policies and not view.managed:step(**policy.hook(d,'context',f'使用 {len(history)} 轮历史，传入 {len(turn.history)} 轮。'))
    enabled=sorted((a for a in d.abilities if not a.pinned),key=lambda x:x.op)
    bound = [bind(a) for a in enabled if not (a.kind == "skill" and skill_catalog)]
    if skill_catalog:
        catalog = [a for a in enabled if a.kind == "skill" and a.op in view.allowed()]
        view.direct -= skill_ops
        if catalog:
            loaders = {a.op: implementation(a)[0] for a in catalog}
            async def load_skill(ctx, /, **args):
                name = args.get("skill_id")
                if (set(args) != {"skill_id"} or not isinstance(name, str)
                        or name not in loaders or name in view.exhausted or not view.eligible(name)):
                    raise AccessDenied("Skill 不在本轮可用目录。")
                return await loaders[name](ctx)
            entries = [dict(skill_id=a.op, name=a.name, version=a.skillVersion,
                            description=a.description, avoid=a.avoid) for a in catalog]
            view.helpers.append(Tool.from_schema(
                load_skill, name="load_skill", takes_ctx=True, sequential=True,
                description="加载本轮需要的规则。目录 " + json.dumps(entries, ensure_ascii=False),
                json_schema=schema({"skill_id": {"type": "string", "enum": list(loaders)}}),
            ))
            eligible = view.eligible
            def visible(name):
                if name == "load_skill":
                    return any(eligible(op) and op not in view.exhausted for op in loaders)
                return eligible(name)
            view.eligible = visible
    messages=[];error=None;answer="";status='allow';attempts=0
    adapter=contracts.get(d.contract)
    extra={}
    defaults = contract_settings.get(d.contract, adapter.settings) if adapter else {"max_tokens": 2200}
    view.output_mode, view.constraint_phase, settings = structured.settings_for(
        adapter, defaults, CUSTOM.get(d.model, {}).get("settings", {})
    )
    instructions='\n\n'.join([assembled(d),*view.extra]+([policy.inline.GUIDE] if index else []))
    async with httpx2.AsyncClient(transport=Meter(d,calls,wire,step,emit,view,instructions)) as client:
        sdk=AsyncOpenAI(api_key="local-relay",base_url="https://transport.invalid/v1",http_client=client,max_retries=0)
        profile = ModelProfile(supports_json_schema_output=True) if view.output_mode != "tool" else None
        llm=OpenAIChatModel(models()[d.model],provider=OpenAIProvider(openai_client=sdk),profile=profile)
        output_type=adapter.output_type if adapter else str
        field=getattr(adapter,'text_field',None) if index and verification.params.parts else None
        if field:
            output_type=policy.inline.segmented_type(adapter.output_type,field)
        if adapter:
            output_type = structured.output_type_for(output_type, view.output_mode, d.parallelism > 1 or field)
        agent=Agent(llm,instructions=instructions,toolsets=[view.toolset(bound)],output_type=output_type,retries=1)
        if adapter:
            @agent.output_validator
            def check_output(output):
                if field:
                    try:output=policy.inline.merge_parts(adapter.output_type,field,output)
                    except ValueError:raise ModelRetry('请返回一组非空短句，每句只包含一个编号或完整的普通文本。')
                notify("on_output_validate", contract=d.contract)
                return adapter.validate(output,events)
        try:
            next_input=adapter.encode(turn.text,history) if adapter else turn.text
            while True:
                if run:
                    if run.options.model.max_output_tokens is not None:
                        settings["max_tokens"] = run.options.model.max_output_tokens
                    if run.options.model.temperature is not None:
                        settings["temperature"] = run.options.model.temperature
                result = await agent.run(
                    next_input, message_history=prior,
                    usage_limits=UsageLimits(request_limit=d.maxCalls, tool_calls_limit=d.maxTools),
                    model_settings=settings,
                )
                candidate=adapter.text(result.output) if adapter else result.output
                if not candidate.strip():raise Problem("模型返回空内容。")
                declared=index.parse(candidate,events) if index else None
                if declared:candidate=declared['text']
                at=len(calls)
                slot='context' if recall else 'reply'
                replacement=None
                try:
                    issue=view.recall_issue(turn.text,candidate) if recall else ''
                    verdict=None
                    if issue:
                        verdict=policy.Verdict(status='revise',reason=issue)
                    elif proposal:
                        slot='reply'
                        verdict=await proposal.run(candidate,events)
                        replacement=verdict.replacement
                    if verification and (verdict is None or verdict.status=='allow'):
                        if proposal:
                            step(**policy.hook(d,'reply',verdict.reason,attempt=attempts+1,checks=cache_stats(calls[at:]),
                                              draft=candidate if replacement else None))
                        slot='verification'
                        at=len(calls)
                        emit({'pending':'逐项核对答复和工具回执'})
                        verdict=await verification.run(replacement or candidate,events,declared)
                        if index and not replacement and verdict.status=='allow':
                            shorter,report=policy.inline.deduplicate(candidate,declared,verdict.proof)
                            if shorter!=candidate and not (recall and view.recall_issue(turn.text,shorter)):
                                # A transformation must still respect any domain reply contract.
                                checked=await proposal.run(shorter,events) if proposal else None
                                if not checked or (checked.status=='allow' and not checked.replacement):
                                    replacement=shorter
                                    verdict.proof=report
                                    verdict.reason='已核对保留的结论，合并了重复引用。'
                except (execution.Deadline, ModelBlocked):
                    raise
                except Exception as exc:
                    verdict=policy.Verdict(status='hold',reason='策略检查不可用，本轮暂停。'+type(exc).__name__)
                if verdict is None:
                    # No enabled reply hook produced a verdict. Return the model output unchanged.
                    answer=candidate
                    break
                status=verdict.status
                limit=verification.limit if slot=='verification' else proposal.limit if proposal else 1
                if status=='revise' and (revised.get(slot,0)>=limit or len(wire["rounds"])>=d.maxCalls or len(calls)>=36):
                    status='hold'
                step(**policy.hook(d,slot,verdict.reason,status,attempt=attempts+1,checks=cache_stats(calls[at:]),
                        **({'proof':verdict.proof} if verdict.proof else {}),
                        draft=(replacement or candidate) if status!='allow' else candidate if slot=='reply' and replacement else None))
                if status=='allow':
                    answer=replacement or candidate
                    break
                if status=='hold':break
                attempts+=1
                revised[slot]=revised.get(slot,0)+1
                if slot=='verification':
                    # Evidence repair can only access tools explicitly safe for repeat reads.
                    view.exhausted=getattr(view,'exhausted',set())|{a.op for a in d.abilities if not can_parallel(a)}
                prior=result.all_messages()
                next_input='内部校验反馈。上一稿还未发出。请结合本轮原始问题、工具回执和以下要求修正，再决定是否调用能力。'+verdict.reason
            if status=='hold':
                return dict(id=uuid.uuid4().hex[:12],revision=fingerprint(d.model_dump()),definition=d.model_dump(),text=turn.text,case=turn.case,answer='',events=events,wire=wire,usage=cache_stats(calls),history=len(history),messages=[],at=datetime.now(timezone.utc).isoformat(),elapsed=round(time.monotonic()-start,2),error=None,status='hold',attempts=attempts)
            if run and time.monotonic() >= run.deadline:
                raise execution.Deadline("turn")
            if run and "reply" in d.options.steps:
                if apply_step(d.options, "reply", answer, lambda value: bool(value.strip())) is not True:
                    raise Problem("业务回复校验未通过。")
            if adapter:extra["reply"]=adapter.render(result.output,answer)
            messages=json.loads(result.new_messages_json())
            if skill_ops:
                for message in messages:
                    for part in message["parts"]:
                        if part["part_kind"] == "tool-return" and (
                            part["tool_name"] in skill_ops or skill_catalog and part["tool_name"] == "load_skill"
                        ):
                            part["content"] = "历史 Skill 已过期，按本轮授权重新加载。"
            if index or history_views:
                # Only unwrap projections we actually created for this tool call.
                # Business keys such as 'result', 'citations' or 'receipt' are opaque.
                for msg in messages:
                    for part in msg['parts']:
                        if part['part_kind']=='tool-return':
                            edit=history_views.get((part['tool_name'],part.get('tool_call_id')))
                            if edit and part.get('content')==edit[0]:
                                part['content']=edit[1]
                        if part['part_kind']=='tool-call':
                            if archive and part.get('tool_name')=='read_fields':
                                part['args']='{}'
                            if index and part.get('tool_name')=='final_result' and adapter:
                                part['args']=adapter.render(result.output,answer)
                        if index and part['part_kind']=='text' and msg['kind']=='response' and '[[' in str(part.get('content')):
                            part['content']=answer
            if attempts or replacement:
                # Pydantic's internal output-tool placeholder isn't the visible answer.
                messages=json.loads(ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=[UserPromptPart(content=turn.text)]),ModelResponse(parts=[TextPart(content=answer)])]))
            for m in messages:
                m.pop('instructions',None);m.pop('instruction_parts',None)
                m['parts']=[p for p in m['parts'] if p['part_kind']!='tool-availability-delta']
            messages=[m for m in messages if m['parts']]
            view.save(messages)
            step(kind="output",name="最终答复",text=answer)
        except Exception as exc:
            root=exc
            while not isinstance(root,Problem) and root.__cause__ and root.__cause__ is not root:
                root=root.__cause__
            if isinstance(root, (MissingEvidence, ModelBlocked)):
                status = "hold"
                answer = ""
                if isinstance(root, ModelBlocked):
                    extra["stop_reason"] = root.reason
                    name = "模型未提供可用答复"
                else:
                    extra["stop_reason"] = "missing_evidence"
                    name = "缺少答复依据"
                step(kind="policy", name=name, status=status, text=str(root))
            else:
                if isinstance(root, AccessDenied):
                    extra["error_category"] = "access_denied"
                error=str(root) if isinstance(root,Problem) else ("达到调用上限" if 'Limit' in type(exc).__name__ else '执行失败 · '+type(root).__name__)
                step(kind="error",text=error,name="运行结束")
    if error and events[-2]["kind"] == "tool_error":
        extra["error_category"] = events[-2]["category"]
    if error:
        extra["stop_reason"] = extra.get("error_category", "error")
    elif run and status != "hold":
        extra["stop_reason"] = next((e["reason"] for e in reversed(run.events) if e["phase"] == "stop"),
                                    getattr(view, "stop_reason", None))
    elif status != "hold" and getattr(view, "stop_reason", None):
        extra["stop_reason"] = view.stop_reason
    return dict(**extra,status='error' if error else status,attempts=attempts,id=uuid.uuid4().hex[:12],revision=fingerprint(d.model_dump()),definition=d.model_dump(),text=turn.text,case=turn.case,answer=answer,events=events,wire=wire,usage=cache_stats(calls),history=len(history),messages=messages,at=datetime.now(timezone.utc).isoformat(),elapsed=round(time.monotonic()-start,2),error=error)
