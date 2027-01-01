"""Optional, host-owned session runtime. IDs are opaque. No user model or Studio database."""
import asyncio
import inspect
import time
from uuid import uuid4
from agent_runtime.registry import bind, notify
from agent_runtime import checkpoints, tracing
from agent_runtime import automation
from agent_runtime import history_budget as budget
from agent_runtime import policy
from .history import Segments, summary_positions
from .options import apply_step
from agent_runtime import resources
from agent_runtime.providers import Problem, cache_stats, models

class Conflict(Problem):
    pass

def _key(value):
    if not isinstance(value,str) or not value.strip() or len(value)>512:
        raise ValueError('Host must supply a nonempty opaque key')
    return value

def _actions(tools):
    actions = []
    for item in tools.values():
        if item.get("mode") not in ("allow", "approve"):
            continue
        state = item["state"]
        if state == "running":
            state = "unknown"
        elif state in ("ready", "pending", "rejected"):
            state = "not_executed"
        actions.append(dict(tool=item["op"], action=item["action"], state=state))
    return actions


def _archived(record):
    result = record["result"]
    if "actions" not in result:
        return {**result, "actions": _actions(record.get("audit", {}))}
    return result


def _archive(run, result, **details):
    record = dict(text=run["text"], result=result, audit=run["tools"], **details)
    if "input_digest" in run:
        record["input_digest"] = run["input_digest"]
    return record


def _check_input(record, text, identity):
    if text is None:
        return
    if record["text"] != text or record.get("input_digest", identity) != identity:
        raise Conflict("同一请求标识不能更换问题、引用或业务输入。")


def _public(run):
    result = dict(status=run['status'], request=run['request'], actions=_actions(run['tools']),
                  usage=cache_stats(checkpoints.model_usage(run)))
    for field in ("turn_id", "error", "error_category", "stop_reason"):
        if run.get(field):
            result[field] = run[field]
    if 'runtime' in run:result['runtime']=run['runtime']
    if run.get('waiting'):
        item = run['tools'][run['waiting']]
        result.update(action=item['action'], tool=item['op'], arguments=item['args'])
    return result

def _modes(runtime, access):
    modes = {}
    catalog = {}
    for ability in runtime.definition.abilities:
        op = ability.op
        if ability.kind == 'mcp':
            tool = resources.tools[op]
            ceiling = tool.get('access', 'read')
            catalog[op] = [tool['name'],tool['server'],tool['schema'],ceiling]
        else:
            ceiling = automation.host_access.get(op, 'read' if ability.kind == 'skill' or automation.can_parallel(ability) else 'allow')
        mode = access.get(op, ceiling)
        if mode not in ('deny','read','approve','allow'):
            raise ValueError('Invalid tool policy')
        if ceiling=='deny' and mode!='deny':
            raise ValueError('Cannot enable a denied tool')
        if (ability.kind=='mcp' or op in automation.host_access) and mode not in (ceiling, 'deny', 'approve'):
            raise ValueError('Policy cannot elevate a host grant')
        modes[op] = mode
    if set(access)-modes.keys():
        raise ValueError('Policy refers to an unbound tool')
    return modes,catalog

def _pair(turn):
    return dict(seq=turn["seq"], user=turn["text"], reply=turn["answer"][:550])


def _next_source(state):
    return max(state.get("through", 0), state.get("summaryFloor", 0)) + 1


class BusinessSessions:
    def __init__(self,runtime,store,*,namespace,access=None,input_limit=None,scope=None):
        self.runtime, self.store = runtime, store
        self.ns = checkpoints.digest(_key(namespace))
        self.access = dict(access or {})
        self.modes,self.catalog = _modes(runtime,self.access)
        if input_limit is not None and (type(input_limit)!=int or input_limit<128):
            raise ValueError('input_limit is the usable input budget after output reservation')
        options = runtime.definition.options
        if options and options.context.input_limit:
            bound = options.context.input_limit
            input_limit = min(input_limit, bound) if input_limit else bound
        self.limit = input_limit
        self.revision = checkpoints.digest([runtime.definition.model_dump(),models()[runtime.definition.model],
                                            self.modes,self.catalog,input_limit] + ([runtime._state.revision] if runtime._state else []))

        self.history_options = options.context.history if options else None
        self.mode = self.history_options.mode if options else "auto"
        self.summary = self.history_options.compress if options else None
        self.lease = max(300, options.turn_timeout_s + 10) if options else 300
        self._slots = asyncio.Semaphore(self.summary.parallelism if options else 1)
        if scope is not None:
            self.ns = checkpoints.digest([self.ns, _key(scope)])
        self.segments = None
        if self.mode == "segmented":
            model = self.summary.model or runtime.definition.model
            self.revision = checkpoints.digest([self.revision, models()[model]])
            self.segments = Segments(runtime.definition, self.revision)

    def _id(self, session):
        return self.ns+'.'+checkpoints.digest(_key(session))

    async def _edit(self,session,request,change):
        return await self.store.edit(self._id(session),checkpoints.digest(_key(request)),change)

    async def inspect(self,session,request):
        def read(state,old):
            run=state.get('active')
            if old:return _archived(old),None
            return (_public(run) if run and run['request']==request else None),None
        return await self._edit(session,request,read)

    def _external_id(self, session):
        return self.ns + ".external." + checkpoints.digest([self.revision, _key(session)])

    async def prepare_history(self, session, rows, *, reference=None):
        """Project authorized host rows, enqueue the first uncached block and return immediately."""
        if not self.segments:
            raise ValueError("prepare_history requires segmented_history")
        def prepare(state, old):
            return self.segments.prepare(state, rows, reference), None
        with bind(self.runtime._state):
            return await self.store.edit(self._external_id(session), None, prepare)

    async def compression_status(self, session, *, external=False):
        key = self._external_id(session) if external else self._id(session)
        def read(state, old):
            last = state.get("compression")
            through = state.get("through", 0)
            if self.segments and state.get("blocks"):
                through = max(int(key) for key in state["blocks"][-1]["summaries"])
            return dict(pending=bool(state.get("job")), blocks=len(state.get("blocks", [])),
                        through=through, last=last), None
        return await self.store.edit(key, None, read)

    def _history(self,state,reference=None):
        current = state.get("job")
        if current and (current.get("revision") != self.revision or self.mode == "off"):
            # Invalidate the owner's lease before a new turn can observe a late result.
            state.pop("job")
        if self.segments:
            return [], self.segments.prepare(state, state.get("timeline", []), reference)
        d=self.runtime.definition
        if not d.memoryTurns:return [],''
        runs=state.get('recent',[])[-d.memoryTurns:]
        note=state.get('summary','') if self.mode != 'off' else ''
        note='较早会话的摘要（可能过时，请以用户的新消息为准）\n'+note if note else ''
        if not runs:return [],note
        _,keep,_=policy.invoke(d,'compression',len(runs),d.memoryTurns)
        projected,_=budget.plan(d,runs[::-1],state['seq'],set(),note,65536,keep,policy.input_budget(d))
        return projected[::-1],note

    def _committed(self, result):
        """Notify after the transaction. Inspections and duplicate requests are silent."""
        state = self.runtime._state
        if state and result.get("turn_id"):
            fields = dict(status=result["status"], stop_reason=result.get("stop_reason") or result["status"])
            with bind(state), tracing.turn(state.trace_sink, result["turn_id"]):
                notify("on_session_status", **fields)
                if state.trace_sink:
                    with tracing.step("session_status", **fields):
                        pass
        return result

    async def ask(self,session,request,text,*,context='',reference=None,input_key=None):
        """Trusted host resolves session and optional context. A duplicate never grants approval."""
        if not isinstance(text,str) or not text.strip() or len(text)>5000 or not isinstance(context,str) or len(context)>8000:
            raise ValueError('Invalid message or host context')
        if reference is not None and (not self.segments or type(reference) is not int):
            raise ValueError("reference requires segmented history and an integer sequence")
        if input_key is not None:
            _key(input_key)
        return await self._drive(session,request,text,context,None,reference,input_key)

    async def resume(self,session,request):
        """Recover an interrupted run after its lease expires. No implicit approval."""
        return await self._drive(session,request,None,'',None)

    async def decide(self,session,request,action,*,approve,actor):
        """Host authorizes the actor. The action binds an exact tool call on one revision."""
        if type(approve) is not bool:raise ValueError('Expected a boolean approval')
        return await self._drive(session,request,None,'',(_key(action),'approve' if approve else 'reject',_key(actor),None))

    async def reconcile(self,session,request,action,*,actor,result):
        """Trusted host supplies an independently verified outcome. Never repeat the write."""
        return await self._drive(session,request,None,'',(_key(action),'resolve',_key(actor),result))

    async def cancel(self,session,request,*,actor):
        """Release a paused/error turn only if no write outcome is outstanding."""
        def close(state,old):
            run=state.get('active')
            if old or not run or run['request']!=request or run['until']>time.time():
                raise Conflict('没有可以取消的暂停任务。')
            if any(t['state'] in ('running','unknown') and t['mode']!='read' for t in run['tools'].values()):
                raise Conflict('写入结果待核对，不能取消。')
            state.pop('active')
            run.pop('waiting',None)
            run.update(status='cancelled', stop_reason='cancelled')
            result=_public(run)
            return result, _archive(run, result, cancelledBy=_key(actor))
        return self._committed(await self._edit(session,request,close))

    async def _drive(self,session,request,text,context,decision,reference=None,input_key=None):
        with bind(self.runtime._state):
            return await self._bound_drive(session,request,text,context,decision,reference,input_key)

    async def _bound_drive(self,session,request,text,context,decision,reference,input_key):
        identity = checkpoints.digest([reference, input_key])
        token=uuid4().hex
        d=self.runtime.definition
        if _modes(self.runtime,self.access)!=(self.modes,self.catalog):
            raise Conflict('工具登记已变化，请重新加载。')
        def acquire(state,old):
            if old:
                if decision:raise Conflict('该请求已经结束。')
                _check_input(old, text, identity)
                return (None,_archived(old)),None
            run=state.get('active')
            if run:
                _check_input(run, text, identity)
                if run['request']!=request:
                    raise Conflict('该会话已有未完成的请求。')
                if run['revision']!=self.revision:raise Conflict('请使用原运行版本恢复任务。')
                if run['until']>time.time():raise Conflict('其他实例正在执行此请求。')
                if decision:
                    item=run['tools'].get(run.get('waiting'))
                    action,kind,actor,value=decision
                    target='unknown' if kind=='resolve' else 'pending'
                    if not item or item['action']!=action or item['state']!=target:
                        raise Conflict('该操作不在等待此次决定。')
                    item.update(actor=actor,decision=kind,decided=time.time())
                    if kind=='reject':
                        run.update(status='rejected', stop_reason='rejected')
                        item['state']='rejected'
                        state.pop('active')
                        run.pop('waiting')
                        result=_public(run)
                        return (None,result), _archive(run, result)
                    if kind=='resolve':item.update(state='done',value=value)
                    else:item['state']='ready'
                    run.pop('waiting')
                elif run.get('waiting'):
                    return (None,_public(run)),None
            else:
                if text is None:raise Conflict('没有可恢复的请求。')
                history,note=self._history(state,reference)
                if isinstance(note, list):
                    if context:
                        note = [*note, dict(role="user", content=context)]
                else:
                    note = "\n\n".join(filter(None, [note, context]))
                run: dict = dict(request=request,text=text,revision=self.revision,history=history,input_digest=identity,
                         note=note,turn_id=uuid4().hex,tools={},models={})
                if isinstance(note, list):
                    run["summary_positions"] = summary_positions(note)
                if (self.segments and self.history_options and self.history_options.layout == "packed" and note
                        and "history" not in d.options.steps):
                    run["packed_history"] = True
            run.pop('error',None)
            run.pop('error_category', None)
            run.pop('stop_reason', None)
            run.update(owner=token,until=time.time()+self.lease,status='running')
            state['active']=run
            return (run,None),None
        run,finished=await self._edit(session,request,acquire)
        if not run:
            return self._committed(finished) if decision else finished

        def guarded(action):
            def change(state,old):
                if state.get('active',{}).get('owner')!=token:
                    raise Conflict('当前实例已失去执行权。')
                return action(state)
            return change
        began = time.monotonic()
        spent = run.get("elapsedActive", 0)
        async def save():
            def persist(state):
                if d.options:
                    run["elapsedActive"] = spent + time.monotonic() - began
                run['until']=time.time()+self.lease
                state['active']=run
                return None,None
            await self._edit(session,request,guarded(persist))
        journal=checkpoints.Journal(run,save,self.modes,self.limit)
        ctx=checkpoints.active.set(journal)
        try:
            result=await self.runtime.ask(run['text'],history=run['history'],context_note=run['note'])
        except Exception as exc:
            # A failing host hook must not leave the request leased for another five minutes.
            reason = type(exc).__name__
            def interrupted(state):
                run.update(status="interrupted", error=reason, until=0, owner=None)
                state["active"] = run
                return None, None
            await self._edit(session, request, guarded(interrupted))
            self._committed(_public(run))
            raise
        finally:
            checkpoints.active.reset(ctx)
        def complete(state):
            if "runtime" in result:
                run["runtime"] = result["runtime"]
                run["elapsedActive"] = spent + time.monotonic() - began
            for field in ("error_category", "stop_reason"):
                if result.get(field):
                    run[field] = result[field]
            if journal.paused or result['error']:
                run.update(until=0,owner=None)
                if not journal.paused:run.update(status='interrupted',error=result['error'])
                state['active']=run
                return _public(run),None
            state.pop('active')
            public={k:result[k] for k in ('answer','status','revision')}
            public["usage"] = cache_stats(journal.usage)
            public.update(request=request, actions=_actions(run["tools"]))
            for key in ('reply','projectRevision','runtime','turn_id','stop_reason'):
                if key in result:public[key]=result[key]
            if result['status']=='allow':
                seq=state.get('seq',0)+1
                state['seq']=seq
                public['seq']=seq
                if self.mode == "off" or not d.memoryTurns:
                    state["summaryFloor"] = seq
                    state.pop("uncovered", None)
                if self.segments:
                    timeline = state.setdefault("timeline", [])
                    skill_ops = {a.op for a in d.abilities if a.kind == "skill"}
                    facts = [dict(tool=item["op"], args=item["args"], then=item["value"])
                             for item in run["tools"].values()
                             if item["state"] == "done" and item["op"] not in skill_ops]
                    timeline.append(dict(seq=seq, user=run["text"], answer=result["answer"], past_only=facts))
                    self._plan_next(state)
                elif d.memoryTurns:
                    recent=state.setdefault('recent',[])
                    recent.append(dict(seq=seq,text=run['text'],answer=result['answer'],messages=result['messages']))
                    if self.mode != "off" and not hasattr(self.store, "history_range") and len(recent) > d.memoryTurns:
                        for old in recent[:-d.memoryTurns]:
                            if old["seq"] >= _next_source(state):
                                state.setdefault("uncovered", []).append(_pair(old))
                    del recent[:-d.memoryTurns]
                    self._plan_next(state)
            if state.get("job"):
                state["job"].setdefault("turn_id", run.get("turn_id"))
            return public, _archive(run, public, messages=result["messages"],
                                    wire=result["wire"], reply=result.get("reply"))
        return self._committed(await self._edit(session,request,guarded(complete)))

    def _plan_next(self, state):
        try:
            if self.segments:
                self.segments.prepare(state, state["timeline"], render=False)
            else:
                self._queue(state)
        except Exception as exc:
            # The turn and any completed side effects still need to be committed.
            state.pop("job", None)
            state["compression"] = dict(applied=False, error=type(exc).__name__)

    def _queue(self,state,*,manual=False):
        if self.mode == 'off' or self.segments or state.get('job'):return
        d=self.runtime.definition
        recent=state.get('recent',[])
        if not recent or not d.memoryTurns:
            return
        after,keep,_=policy.invoke(d,'compression',len(recent),d.memoryTurns)
        limit=policy.input_budget(d)
        if len(recent)<=keep:return
        if not manual:
            if self.mode == 'manual' or after is None:return
            def triggered(rows):
                return len(rows) >= after or bool(limit and sum(budget.turn_tokens(t["messages"]) for t in rows) >= limit)
            if not apply_step(d.options, "plan", recent, triggered):
                return
        # The rolling input window is not an acknowledgement of summary coverage.
        pairs = state.get("uncovered", []) + [_pair(t) for t in recent[:-keep]]
        start = _next_source(state)
        target = min(pairs[-1]["seq"], start + d.memoryTurns - 1)
        if target < start:
            return
        state["job"] = dict(id=uuid4().hex, until=0, revision=self.revision,
                            previous=state.get("summary", ""), start=start, target=target,
                            pairs=[p for p in pairs if start <= p["seq"] <= target])

    async def compress(self,session,*,external=False):
        binding = self.runtime.definition.policies.get("compression")
        manual = self.mode == "manual" or bool(binding and binding.id == "manual")
        key = self._external_id(session) if external else self._id(session)
        return await self._compress(key, manual=manual)

    async def _cumulative(self, key, job, calls):
        pairs = job["pairs"]
        expected = list(range(job["start"], job["target"] + 1))
        if [p["seq"] for p in pairs] != expected:
            pairs = await self.store.history_range(key, job["start"], job["target"])
            if [p["seq"] for p in pairs] != expected:
                raise ValueError("Incomplete summary source")
        d = self.runtime.definition
        model = self.summary.model if self.summary and self.summary.model else d.model
        async def generate(material):
            if self.summary:
                return await budget.summarize(job["previous"], material, calls, model, self.summary)
            return await budget.summarize(job["previous"], material, calls, model)
        source = apply_step(d.options, "material", pairs, lambda value: value)
        note = apply_step(d.options, "compress", source, generate)
        if inspect.isawaitable(note):
            note = await note
        note = apply_step(d.options, "merge", note, lambda value: value)
        if not isinstance(note, str) or not note.strip():
            raise ValueError("Empty summary")
        if budget.estimate(note)+24 >= budget.estimate(job['previous'])+sum(
                budget.estimate(t['user'])+budget.estimate(t['reply']) for t in pairs):
            raise ValueError("Summary is not smaller")
        if apply_step(d.options, "validate", note, lambda value: True) is False:
            raise ValueError("Summary rejected by host")
        return note

    async def _compress(self,key,*,manual=False):
        async with self._slots:
            with bind(self.runtime._state):
                owner = uuid4().hex
                try:
                    return await self._consume(key, manual, owner)
                except asyncio.CancelledError:
                    def release(state, old):
                        job = state.get("job")
                        if job and job.get("owner") == owner:
                            job.update(until=0, owner=None)
                        return None, None
                    await self.store.edit(key, None, release)
                    raise

    async def _consume(self, key, manual, owner):
        if self.mode == "off":
            return False
        def claim(state,old):
            if manual and not state.get("job"):
                self._queue(state, manual=True)
            job=state.get('job')
            if not job or job['until']>time.time() or job['revision']!=self.revision:
                return None,None
            job.setdefault("start", _next_source(state))
            lease = max(180, self.summary.timeout_s + 10) if self.summary else 180
            job.update(owner=owner,until=time.time()+lease)
            return job,None
        job=await self.store.edit(key,None,claim)
        if not job:return False
        with tracing.turn(self.runtime._state.trace_sink if self.runtime._state else None, job.get("turn_id")):
            with tracing.step("compression", job_id=job["id"]) as trace:
                return await self._summarize_job(key, owner, job, trace)

    async def _summarize_job(self, key, owner, job, trace):
        calls=[]
        segment = job.get("kind") == "segment"
        error = None
        note = None
        try:
            async with asyncio.timeout(self.summary.timeout_s if self.summary else None):
                if segment:
                    note = await self.segments.summarize(job, calls)
                else:
                    note = await self._cumulative(key, job, calls)
        except Exception as exc:
            error = type(exc).__name__
        def install(state,old):
            current = state.get("job", {})
            if (current.get("owner") != owner or current.get("revision") != self.revision
                    or current.get("id") != job["id"] or current.get("source") != job.get("source")):
                return False,None
            state["compression"] = dict(applied=False, error=error, usage=cache_stats(calls))
            if error and self.summary and current.get("retries", 0) < self.summary.retries:
                current.update(until=time.time()+self.summary.retry_s, owner=None,
                               retries=current.get("retries", 0) + 1)
                return False, None
            state.pop("job")
            if error:
                return False, None
            if segment:
                self.segments.install(state, job, note)
                state["compression"].update(applied=True, through=job["rows"][-1]["seq"])
                if "timeline" in state:
                    self._plan_next(state)
                return True, None
            if state.get('summary','')==job['previous'] and _next_source(state) == job["start"]:
                state["compression"].update(applied=True, through=job["target"])
                if "uncovered" in state:
                    state["uncovered"] = [p for p in state["uncovered"] if p["seq"] > job["target"]]
                state.update(summary=note,through=job['target'])
                state['recent']=[t for t in state['recent'] if t['seq']>job['target']]
                self._plan_next(state)
                return True,None
            return False,None
        applied = await self.store.edit(key,None,install)
        usage = cache_stats(calls)
        trace.meta.update(applied=applied, error=error, input=usage["input"], output=usage["output"])
        trace.capture(summary=note if not error else None)
        return applied

    async def worker(self,interval=1):
        if self.mode == "off":
            return
        while True:
            if hasattr(self.store, "pending_ready"):
                keys = await self.store.pending_ready(self.ns + ".", self.revision, time.time())
            else:
                keys = await self.store.pending(self.ns+'.')
            await asyncio.gather(*(self._compress(key) for key in keys if key.startswith(self.ns+'.')))
            await asyncio.sleep(interval)
