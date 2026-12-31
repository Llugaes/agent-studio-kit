"""Python entry point for Agent definitions. No Studio process, browser or SQLite required."""
import json, os, re, inspect, asyncio
from pathlib import Path
from pydantic import TypeAdapter
from agent_runtime import business, resources, automation as a
from opentelemetry import trace
from agent_runtime.providers import CUSTOM, Problem

from agent_runtime.inline_evidence import register_facts as register_facts
from .registry import bind, notify
from . import checkpoints, tracing
from .resources import active_data

def register_tool(op,name,description,fn,*,parallel_safe=False,access=None):
    """Register trusted code at startup. JSON definitions cannot import or execute code."""
    if not re.fullmatch('[a-zA-Z][a-zA-Z0-9_-]{0,59}',op) or op in a.available() or op in ('load_groups','discover_mcp','context_edit','read_receipt','read_fields','final_result'):
        raise ValueError('Tool name is invalid or already used')
    if not inspect.isfunction(fn) or not name.strip() or not description.strip():
        raise ValueError('A typed function, title and description are required')
    TypeAdapter(fn).json_schema()
    if access is not None:
        if access not in ('read','allow','approve','deny') or (parallel_safe and access!='read'):
            raise ValueError('Invalid access or unsafe parallel invocation')
        a.host_access[op]=access
    business.TOOLS[op]=(name,description,fn)
    if parallel_safe:a.parallel_safe[op]=True

def register_model(key,url,model,token=''):
    if key in a.models():raise ValueError('Model key already registered')
    CUSTOM[key]=dict(url=resources.check_url(url),model=model,token=token,gpt=False)

def setup_environment():
    url=os.environ.get('STUDIO_MODEL_URL','').strip()
    if url and 'local_env' not in CUSTOM:
        name=os.environ.get('STUDIO_MODEL_NAME','').strip()
        if not name:raise Problem('请同时设置 STUDIO_MODEL_NAME。')
        register_model('local_env',url,name,os.environ.get('STUDIO_MODEL_KEY',''))

def _grants(access):
    if access is not None:
        if not isinstance(access,dict) or any(not isinstance(k,str) or v not in ('read','allow','approve','deny') for k,v in access.items()):
            raise ValueError('Invalid MCP grants')
        if access.get('*') not in (None,'deny','approve'):
            raise ValueError('Automatic access requires an explicit tool name')
        access=dict(access)
    return access

async def register_stdio(name,params,*,access=None,parallel_safe=False):
    """Accept mcp.StdioServerParameters only from trusted host code, never from agent JSON."""
    import hashlib
    from mcp import StdioServerParameters
    if not isinstance(params,StdioServerParameters):
        raise TypeError('Expected mcp.StdioServerParameters')
    ident='s'+hashlib.sha256(json.dumps([name,params.command,params.args,str(params.cwd)]).encode()).hexdigest()[:10]
    rules={'*':'approve'} if access is None else _grants(access)
    await resources.connect(ident,dict(name=name,url='',stdio=params,parallelSafe=parallel_safe,access=rules))
    return {t['name']:op for op,t in resources.tools.items() if t['server']==ident}

async def register_mcp(name,url,token='',*,parallel_safe=False,access=None):
    """Register once before building runtimes. Tool IDs match Studio registrations."""
    import hashlib
    endpoint=resources.check_url(url.strip())
    ident='r'+hashlib.sha256((name+endpoint).encode()).hexdigest()[:10]
    await resources.connect(ident,dict(name=name,url=endpoint,token=token,parallelSafe=parallel_safe,access=_grants(access)))
    return {t['name']:op for op,t in resources.tools.items() if t['server']==ident}

def parse(value):
    if isinstance(value,(str,Path)):value=json.loads(Path(value).read_text('utf-8-sig'))
    if isinstance(value,dict) and value.get('format')=='studio.bundle.v1':value=value['agent']
    if isinstance(value,a.Definition):return value.model_copy(deep=True)
    return a.Definition.model_validate(value)

class AgentRuntime:
    def __init__(self,definition,*,model=None,allow_remote=False,project=None,options=None):
        from .options import resolve
        self._state = project._state.snapshot() if project else None
        self.definition=parse(definition)
        self._sources = resolve(self.definition, project, options)
        if model:self.definition.model=model
        self.allow_remote=allow_remote
        with bind(self._state):
            if a.verify(self.definition) and not allow_remote:raise Problem('需要显式授权使用外部工具。')
        self.revision=a.fingerprint(self.definition.model_dump())

    def explain(self):
        """Effective settings for this immutable runtime. Never include provider secrets."""
        d = self.definition
        config = d.options
        report: dict = dict(maxCalls=d.maxCalls, maxTools=d.maxTools, parallelism=d.parallelism,
                      memoryTurns=d.memoryTurns, model=d.model, revision=self.revision,
                      policies={k: v.model_dump() for k, v in d.policies.items()},
                      sources=dict(self._sources), options=config.model_dump() if config else None)
        if config:
            report["options"]["tools"].update(skill_calls=config.tools.skill_calls, skill_mode=config.tools.skill_mode)
            report["options"]["context"]["history"]["layout"] = config.context.history.layout
            report["history_mode"] = config.context.history.mode
            report["worker_required"] = bool(d.memoryTurns and report["history_mode"] in ("auto", "segmented"))
            if report["history_mode"] == "auto" and getattr(d.policies.get("compression"), "id", None) == "manual":
                report["history_mode"] = "manual"
                report["worker_required"] = False
            for path in ("turn_timeout_s", "model.timeout_s", "tools.timeout_s", "context.input_limit"):
                report["sources"].setdefault(path, "preset")
            report["stages"] = ["history", "tools", "stop", "fit", "receipt", "reply",
                                "plan", "material", "compress", "merge", "validate"]
            report["rules"] = list(config.tools.rules)
            report["tools"] = {}
            with bind(self._state):
                safe = {item.op for item in d.abilities if a.can_parallel(item) and item.kind != "skill"}
            for ability in d.abilities:
                name = ability.op
                item = config.tools.by_name.get(name)
                timeout = item.timeout_s if item and item.timeout_s else config.tools.timeout_s
                maximum = item.max_calls if item and item.max_calls is not None else d.maxTools
                quota = config.tools.skill_calls if ability.kind == "skill" else config.tools.business_calls
                if quota is not None:
                    maximum = min(maximum, quota)
                if ability.pinned:
                    maximum = 0
                if "tools" in d.policies and d.policies["tools"].id == "repeat":
                    maximum = min(maximum, d.policies["tools"].params.get("limit", 2))
                parallelism = item.parallelism if item and item.parallelism else d.parallelism
                report["tools"][name] = dict(timeout_s=timeout, max_calls=min(maximum, d.maxTools),
                                             parallelism=min(parallelism, d.parallelism) if name in safe else 1)
        return report

    @classmethod
    async def load(cls,value,*,model=None,examples=False,allow_remote=False,options=None):
        setup_environment()
        if examples:
            raise Problem("Use an explicit host to register example tools.")
        return cls(value,model=model,allow_remote=allow_remote,options=options)

    def sessions(self,store,*,namespace,access=None,input_limit=None,scope=None):
        from agent_runtime.business_sessions import BusinessSessions
        with bind(self._state):
            return BusinessSessions(self,store,namespace=namespace,access=access,input_limit=input_limit,scope=scope)

    async def ask(self,text,*,history=None,emit=None,case='A',context_note=''):
        journal = checkpoints.active.get()
        turn_id = journal.run.get("turn_id") if journal else None
        sink = self._state.trace_sink if self._state else None
        with bind(self._state), tracing.turn(sink, turn_id) as turn_id:
            case_token = active_data.set(case)
            notify("on_turn_start", revision=self.revision)
            status = "error"
            stop_reason = None
            try:
                run = await self._ask(text,history=history,emit=emit,case=case,context_note=context_note)
                run["turn_id"] = turn_id
                status = run["status"]
                stop_reason = run.get("stop_reason")
                if self._state is not None:
                    run["projectRevision"] = self._state.revision
                if status == "allow":
                    notify("on_output_ready", revision=self.revision)
                elif status == "error":
                    notify("on_error", error="execution")
                return run
            except asyncio.CancelledError:
                status = "cancelled"
                notify("on_cancel")
                raise
            except Exception as exc:
                notify("on_error", error=type(exc).__name__)
                raise
            finally:
                active_data.reset(case_token)
                reason = stop_reason or status
                notify("on_turn_end", status=status, stop_reason=reason)
                if sink:
                    with tracing.step("finish", status=status, stop_reason=reason):
                        pass

    async def _ask(self,text,*,history,emit,case,context_note):
        definition=self.definition.model_copy(deep=True)
        if a.fingerprint(definition.model_dump())!=self.revision:
            raise Problem('定义已修改，请重新创建运行实例。')
        turn=a.Turn(definition=definition,text=text,history=history or [],remoteOK=self.allow_remote,case=case)
        tracer=trace.get_tracer('studio.agent')
        # Only metadata. Do not attach model text, individual arguments, identities or tool results.
        with tracer.start_as_current_span('agent.turn',record_exception=False,set_status_on_exception=False) as span:
            span.set_attribute('studio.turn_id', tracing.identifiers()['turn_id'])
            span.set_attribute('studio.revision',self.revision)
            span.set_attribute('studio.model',definition.model)
            def event(item):
                ev=item.get('event',{})
                if ev:
                    attrs={k:ev[k] for k in ('op','operation','kind','slot','status','ms','number') if isinstance(ev.get(k),(str,int,float))}
                    span.add_event('agent.'+ev['kind'],attrs)
                if emit:emit(item)
            run=await a.act(turn,event,context_note=context_note)
            span.set_attribute('studio.status',run['status'])
            for k in ('input','output','read','count','measured'):
                if run['usage'].get(k) is not None:span.set_attribute('studio.usage.'+k,run['usage'][k])
            return run
