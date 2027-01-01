"""Turn-scoped projection. The transcript is append-only. The available MCP set can only shrink."""
import hashlib,json,re
from collections.abc import Callable
from pydantic_ai import Tool, FunctionToolset, ModelRetry
from agent_runtime.providers import Problem
from agent_runtime.read_progress import Progress
from agent_runtime.resources import tools, servers
from agent_runtime import policy

def pack(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'))

def brief(batch):
    # Do not carry old internal checks, rejected drafts or model metadata as evidence.
    parts=[p for m in batch for p in m['parts']]
    user=next((p['content'] for p in parts if p['part_kind']=='user-prompt'),'')
    replies=[p['content'] for p in parts if p['part_kind']=='text']
    receipts=[dict(tool=p['tool_name'],value=p['content']) for p in parts if p['part_kind']=='tool-return' and p['tool_name'] not in ('context_edit','discover_mcp')]
    return {'question':user,'reply':replies[-1] if replies else '', 'receipts':receipts}

def token_key(batch):
    return hashlib.sha256(pack(batch).encode()).hexdigest()[:16]

class RuntimeView:
    def __init__(self,d,history,step,before):
        self.d,self.step,self.before=d,step,before
        self.history=history
        self.focus=set()
        self.shelf={}
        self.keys={}
        self.helpers=[]
        self.eligible: Callable[[str], bool] = lambda name: True
        self.exhausted: set[str] = set()
        self.progress: Progress | None = None
        self.projections: dict[str, Callable] = {}
        self.summary_positions: set[int] = set()
        self.prefix = []
        self.packed = False
        self.skill_names: set[str] = set()
        self.output_mode = "tool"
        self.constraint_phase = "always"
        self.stop_reason: str | None = None
        self.extra=[]
        self.params=policy.resolve(d.policies,'context')[1]
        self.managed=d.policies.get('context',policy.Binding(id='default')).id=='managed'
        self.pool={a.op:a for a in d.abilities if a.kind=='mcp'}
        self.loaded=set(self.pool)
        self.servers={k:servers[tools[k]['server']] for k in self.pool}
        self.defs={k:tools[k] for k in self.pool}
        self.mode=policy.invoke(d,'discovery')
        self.lazy=bool(self.mode and len(self.pool)>=self.mode.threshold)
        self.direct={a.op for a in d.abilities if not a.pinned and a.kind!='mcp'}
        self.edits=0
        if self.managed:
            n=max(0,len(history)-self.params.recent) if len(history)>=self.params.start else 0
            self.shelf={i+1:brief(b) for i,b in enumerate(history[:n])}
            self.keys={i+1:token_key(b) for i,b in enumerate(history[:n])}
            info=history[-1][-1].get('metadata') if history and history[-1] else None
            previous=info.get('workingSet',[]) if isinstance(info,dict) else []
            if isinstance(previous,list):
                self.focus=set([i for i,k in self.keys.items() if k in previous][:self.params.capacity])
            if self.shelf:
                # Freeze the front of this turn. Additional history goes into tool replies.
                self.initial_focus=frozenset(self.focus)
                self.delivered=set(self.focus)
                self.helpers.append(Tool(self.context_edit,name='context_edit',description='读取旧对话的完整问答和工具结果。keep 填旧轮索引中的整数 id 列表，例如 [2] 读取第 2 轮。只返回本次新增的内容，传 [] 取消后续保留。',sequential=True))
                self.extra.append('旧轮索引只显示标题，未展开的原文可以用 context_edit 读取。keep 是希望保留的全部编号，已读内容仍在本次对话中。历史记录不代表本轮授权或最新状态。')
            self.step(**policy.hook(d,'context',f'{len(history)} 轮可用，保留最近 {len(history)-n} 轮原文，较早 {n} 轮由模型选择。',view=self.snapshot()))
        self.groups={}
        mode=d.policies.get('discovery',policy.Binding(id='default')).id
        if self.lazy and mode in ('service','domain'):
            self.loaded.clear()
            indexes={}
            for op,a in sorted(self.pool.items()):
                label=a.domain.strip() if mode=='domain' else ''
                group=('domain',label) if label else ('server',self.defs[op]['server'])
                indexes.setdefault(group,[]).append(op)
            labels={}
            for i,((kind,key),ops) in enumerate(sorted(indexes.items()),1):
                code='g'+str(i)
                self.groups[code]=ops
                labels[code]=key if kind=='domain' else self.servers[ops[0]]['name']
            self.labels=labels
            if self.direct:
                # With always-visible local tools, a hidden peer can otherwise look unavailable.
                # Send only registered operation IDs already bound to this Agent, never extra grants.
                names={k:v for k,v in self.groups.items()}
                self.extra.append('常驻工具与分组工具都可用。分组内工具索引 '+pack(names)+'。指令中提到的工具若在索引中，先用 load_groups 展开对应组再调用。不要因为暂时看不到参数就断定没有能力或改用兜底工具。')
            self.helpers.append(Tool(self.load_groups,name='load_groups',description='加载所需的工具组。groups 传组编号数组，可一次给多个编号。加载后可调用其中工具；不执行查询。',sequential=True))
            self.extra.append('已授权工具组（编号和名称）'+pack(labels)+'。需要工具时调用 load_groups 加载对应组，可同时选多组。加载只提供工具定义，不代表拿到了业务结果。用实际工具回执回答。')
        elif self.lazy:
            self.loaded.clear()
            self.helpers.append(Tool(self.discover_mcp,name='discover_mcp',description='按需查找并加载本次可用的 MCP 工具。query 填目标、工具名或多个关键词。空字符串列出前一批。返回后直接调用已加载的工具。',sequential=True))
            service_names=sorted({srv['name'] for srv in self.servers.values()})
            self.extra.append('MCP 服务 '+pack(service_names)+' 已连接。查询工具初始隐藏，需要时调用 discover_mcp 搜索并加载，下一次决策可直接调用返回的工具。尚未展开不代表无能力，不应因此交接或猜测。目录和旧记录均不能代替本轮查询回执。')
        if self.mode:
            self.step(**policy.hook(d,'discovery',f'{len(self.pool)} 项 MCP 工具已授权，'+('暂不发送工具定义。' if self.lazy else '数量低于门槛，直接提供。'),loaded=sorted(self.loaded),authorized=sorted(self.pool)))

    @property
    def initial_history(self):
        return self.history[len(self.shelf):]

    def snapshot(self):
        return dict(index=[dict(id=i,title=x['question'][:24],tools=[t['tool'] for t in x['receipts']]) for i,x in self.shelf.items()],
                    keep=sorted(self.focus),folded=sorted(set(self.shelf)-self.focus),protected=list(range(len(self.shelf)+1,len(self.history)+1)))

    def project(self,msgs):
        if not self.shelf:return
        state=self.snapshot()
        view=dict(旧轮索引=state['index'],初始展开={str(i):self.shelf[i] for i in sorted(self.initial_focus)},最多展开=self.params.capacity)
        # This copy only reaches the provider. Archived turns never enter the tool dispatcher.
        where=next((j for j,m in enumerate(msgs) if m['role'] not in ('system','developer')),len(msgs))
        msgs.insert(where,{'role':'user','content':'以下仅为旧记录和工作集，编号按本轮窗口计算，不含当前问题。\n'+pack(view)})

    def recall_issue(self,question,answer):
        if not self.shelf or not self.params.verifyRecall:return ''
        # Check explicit citations and only the narrow case of retrieving an old percentage.
        hidden=set(self.shelf)-self.focus
        cites={int(x) for x in re.findall(r'第\s*([0-9]{1,3})\s*轮',answer)}
        if cites & hidden or any(i<1 or i>len(self.history) for i in cites):
            return '答复引用了未展开或不存在的轮次。请按索引使用 context_edit，读取相关原文后再回答，不要猜测。'
        if hidden and not self.focus and re.search('最开始|之前|最初|上次|先前|最早|原先|前面',question) and re.search('没(?:有)?(?:提供|记录|找到|说过|提到)|未(?:提供|找到|记录|说过|提及)|不存在|请.{0,5}提供',answer):
            return '仍有未核对的旧记录，索引不含完整内容。请用 context_edit 选择相关轮次，核对原文后再判断用户是否提供过信息。'
        if re.search('找回|之前算过|原先约定|最初约定|原定',question) and re.search('百分比|占比|比例|阈值|预警线',question):
            def rates(s):return set(re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)\s*[%％]',s))
            visible=pack([brief(b) for i,b in enumerate(self.history,1) if i not in hidden])
            if rates(answer) and not rates(answer)&rates(visible):
                return '可见历史中找不到答复所引的百分比。请用 context_edit 查阅相关原文和回执，证据不足时说明限制。'
        return ''

    def save(self,messages):
        if self.managed and messages:
            # The next turn resolves retained keys against its own permitted history.
            # Do not replay a second copy of old bodies through tool-return history.
            for msg in messages:
                for p in msg.get('parts',[]):
                    if p.get('part_kind')=='tool-return' and p.get('tool_name')=='context_edit':
                        p['content']='上轮历史选择已结束，当前以本轮可用索引为准。'
            last=messages[-1]
            last['metadata']={**(last.get('metadata') or {}),'workingSet':[self.keys[i] for i in sorted(self.focus)]}

    async def context_edit(self,keep:list[int])->dict:
        self.before('context_edit')
        if (len(keep)>self.params.capacity or len(set(keep))!=len(keep) or
            any(type(i)!=int or i not in self.shelf for i in keep)):
            self.step(**policy.hook(self.d,'context','展开范围无效，原工作集保持不变。','revise',view=self.snapshot()))
            raise ModelRetry(f'只能选旧轮索引的编号，最多 {self.params.capacity} 个。')
        previous=sorted(self.focus)
        self.focus=set(keep)
        self.edits+=1
        self.step(**policy.hook(self.d,'context','模型更新工作集，展开 '+('、'.join(map(str,sorted(self.focus))) or '无')+'。最近对话和原始记录保持不变。',view=self.snapshot(),previous=previous,operation='context_edit'))
        added={str(i):self.shelf[i] for i in sorted(self.focus-self.delivered)}
        self.delivered.update(self.focus)
        return {'已保留':sorted(self.focus),'本次取回':added}

    async def load_groups(self,groups:list[str])->dict:
        self.before('load_groups')
        if not groups or len(groups)>len(self.groups) or not set(groups)<=self.groups.keys():
            raise ModelRetry('请选择目录中存在的工具组编号。')
        keys=sorted(set(groups))
        added=sorted({op for k in keys for op in self.groups[k]}-self.loaded)
        self.loaded.update(added)
        labels=[self.labels[k] for k in keys]
        self.step(**policy.hook(self.d,'discovery','模型加载了 '+ '、'.join(labels)+f'，新增 {len(added)} 项。',operation='load_groups',groups=labels,added=added,loaded=sorted(self.loaded),authorized=sorted(self.pool)))
        return {'已加载':labels,'新增工具':added}

    async def discover_mcp(self,query:str)->dict:
        self.before('discover_mcp')
        if len(query)>300:raise ModelRetry('请缩短工具检索词。')
        def terms(s):
            s=s.casefold()
            return set(re.findall('[a-z0-9]+',s))|{s[i:i+2] for i in range(len(s)-1) if '\u4e00'<=s[i]<='\u9fff'}
        tokens=terms(query)
        def score(op):
            a=self.pool[op]
            return (100 if op.casefold() in query.casefold() else 0)+len(tokens & terms(op+' '+a.name+' '+a.description))
        rest=sorted(set(self.pool)-self.loaded,key=lambda k:(-score(k),k))
        found=rest[:self.mode.batch]
        self.loaded.update(found)
        self.step(**policy.hook(self.d,'discovery','模型请求「'+(query or '列出工具')+'」，本次新增 '+('、'.join(found) or '无')+'。',operation='discover_mcp',query=query,added=found,loaded=sorted(self.loaded),authorized=sorted(self.pool)))
        return {'本次新增':found,'已加载':sorted(self.loaded),'尚未加载':len(rest)-len(found)}

    def allowed(self):
        names = (self.direct | self.loaded | {x.name for x in self.helpers}) - getattr(self, 'exhausted', set())
        return set(filter(self.eligible, names))

    def toolset(self,bound):
        return FunctionToolset(tools=[*bound,*self.helpers]).filtered(lambda ctx,t:t.name in self.allowed())

    def check_target(self,op):
        if op not in self.loaded or tools.get(op) is not self.defs[op] or servers.get(self.defs[op]['server']) is not self.servers[op]:
            raise Problem('MCP 工具未获准、未加载或连接已变化，已停止。')
