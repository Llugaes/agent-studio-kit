import asyncio,json
from contextlib import AsyncExitStack
import httpx2
from openai import AsyncOpenAI
from pydantic_ai import Agent,Tool,UsageLimits
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from jsonschema import Draft202012Validator
from agent_runtime.providers import ROOT, Problem, completion, models
from agent_runtime.graph import issues, clean
from .registry import check_access
from agent_runtime.resources import tools, skills, servers, session, mcp_result

class ProviderTransport(httpx2.AsyncBaseTransport):
    def __init__(self,key,calls,stage):
        self.key,self.calls,self.stage=key,calls,stage
    async def handle_async_request(self,request):
        body=json.loads(await request.aread())
        item=await completion(self.key,body,self.calls,self.stage)
        return httpx2.Response(200,json=item,request=request)

async def execute(req,calls,trace,budget=36):
    templates=json.loads((ROOT/"workflow_prompts.json").read_text("utf8"))
    d=req.graph
    invalid=issues(d, set(req.allowed)&set(tools),set(req.skills)&set(skills))
    if invalid:raise Problem("；".join(invalid))
    used={t for n in d.nodes for t in n.tools}
    if used and not req.remoteOK:raise Problem('请先明确允许本轮访问选中的外部 MCP。')
    if any(tools[t].get('access','read')!='read' for t in used):
        raise Problem('工作流内不开放受审批工具，请直接绑定给 Agent。')
    registry={t:dict(tools[t]) for t in used}
    library={k:v.copy() for k,v in skills.items()}
    nodes={n.id:n for n in d.nodes}
    links={(e.source,e.port):e.target for e in d.edges}
    nid=next(n.id for n in d.nodes if n.kind=='input')
    outputs=[]
    answer=req.text
    history=[m.model_dump() for m in req.history[-8:]]
    async with AsyncExitStack() as stack:
        from .execution import current
        run = current.get()
        sessions={}
        for server_id in sorted({m['server'] for m in registry.values()}):
            if "invoke" in servers[server_id]:continue
            server = servers[server_id]
            connection = session(server, timeout=run.options.tools.timeout_s) if run else session(server)
            sessions[server_id] = await stack.enter_async_context(connection)
        async def invoke(t,arguments):
            check_access(t)
            info=registry[t]
            server=info["server"]
            try:
                Draft202012Validator(info['schema']).validate(arguments)
            except Exception as exc:raise Problem("参数与工具 "+info['name']+" 的 Schema 不符。") from exc
            async def call():
                if "invoke" in servers[server]:
                    return await servers[server]["invoke"](t,arguments)
                resp = await sessions[server].call_tool(info["name"],arguments=arguments)
                return mcp_result(resp,info["name"])
            data = await run.tool(t, call) if run else await asyncio.wait_for(call(), timeout=30)
            trace.append({"id":nid,"kind":"mcp","name":info['name'],"args":arguments,"result":data,"source":servers[server]["name"]})
            return data
        for n_step in range(len(nodes)+1):
            if len(calls)>=budget:raise Problem("已达到单轮全图 36 次模型预算。")
            n=nodes[nid]
            key=n.model if n.model!="inherit" else req.model
            port="next"
            row={"id":n.id,"kind":n.kind,"name":n.name,"skills":n.skills}
            trace.append(row)
            prompt="\n\n".join([n.prompt]+["Skill · "+library[s]["name"]+"\n"+library[s]["body"] for s in n.skills])
            context=json.dumps({"history":history,"question":req.text,"upstream":outputs[-9:],"last":answer},ensure_ascii=False)
            if len(context)>56000:raise Problem("上下文过长，请缩短输入或另开一轮。")
            if n.kind in ("agent","transform","tool","branch"):row["model"]=models()[key]
            if n.kind in ("agent","transform"):
                def make_tool(tid):
                    info=registry[tid]
                    async def fn(**kwargs):
                        return await invoke(tid,kwargs)
                    return Tool.from_schema(fn,name=tid,description=info["description"],json_schema=info["schema"],sequential=True)
                instructions=templates["agent"]+prompt
                row["system"]=instructions
                async with httpx2.AsyncClient(transport=ProviderTransport(key,calls,n.name)) as client:
                    sdk=AsyncOpenAI(api_key="local-relay",base_url="https://transport.invalid/v1",http_client=client,max_retries=0)
                    model=OpenAIChatModel(models()[key],provider=OpenAIProvider(openai_client=sdk))
                    agent=Agent(model,instructions=instructions,tools=[make_tool(t) for t in n.tools],retries=1)
                    try:
                        result=await agent.run(context,usage_limits=UsageLimits(request_limit=min(n.limit,budget-len(calls)),tool_calls_limit=n.limit),model_settings={"max_tokens":2400})
                    except Exception as exc:
                        root=exc
                        while root.__cause__ is not None and root.__cause__ is not root:root=root.__cause__
                        if isinstance(root,Problem):raise root
                        if type(exc).__name__=="UsageLimitExceeded":raise Problem(n.name+" 已达预算，请检查模型或增加调用上限。") from exc
                        raise Problem("节点 “"+n.name+"” 未完成："+type(exc).__name__+"。请核对工具和模型。") from exc
                    answer=result.output
                evidence=[{"operation":t["name"],"observation":t["result"]} for t in trace if t["id"]==nid and t["kind"]=="mcp"]
                outputs.append({"id":nid,"name":n.name,"result":answer,**({"evidence":evidence} if evidence else {})})
            elif n.kind in ("branch","tool"):
                if n.kind=="branch":
                    inst=templates["branch"]+prompt
                else:
                    meta=registry[n.tools[0]]
                    inst=templates["tool"]+prompt+templates["schema"]+json.dumps(meta["schema"],ensure_ascii=False)
                row["system"]=inst
                r=await completion(key,dict(messages=[dict(role="system",content=inst),dict(role="user",content=context)],max_tokens=700,temperature=0),calls,n.name)
                try:data=clean(r["choices"][0]["message"]["content"])
                except Exception as e:raise Problem(n.name+" 没有得到可解析的 JSON，已停止。") from e
                if n.kind=="branch":
                    if not isinstance(data,dict) or type(data.get("yes"))!=bool:raise Problem("条件节点没有返回明确的是或否")
                    port="yes" if data["yes"] else "no"
                    row["port"]=port
                    outputs.append(dict(name=n.name,condition=n.prompt,matched=data["yes"]))
                else:
                    answer=json.dumps(await invoke(n.tools[0],data),ensure_ascii=False)
                    outputs.append(dict(name=n.name,result=answer))
            elif n.kind=="output":
                row["result"]=answer
                return answer
            row["result"]=answer if n.kind!="branch" else ("是" if port=="yes" else "否")
            row["next"]=links[n.id,port]
            nid=row["next"]
    raise Problem("没有抵达输出节点")
