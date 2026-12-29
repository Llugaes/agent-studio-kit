"""Question-local views over already authorised business output. No filesystem locators."""
import json,re,secrets
from pydantic_ai import Tool
from agent_runtime import policy

def pack(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def at(root,pointer):
    if not pointer:return root
    if len(pointer)>512 or not pointer.startswith('/') or re.search('~(?![01])',pointer):raise KeyError
    for token in pointer[1:].split('/'):
        k=token.replace('~1','/').replace('~0','~')
        if isinstance(root,dict):root=root[k]
        elif isinstance(root,list) and re.fullmatch('0|[1-9][0-9]{0,7}',k):root=root[int(k)]
        else:raise KeyError
    return root

def read_path(root,path):
    # Some clients copy the preview wrapper. Give exact source keys precedence.
    try:return at(root,path)
    except (KeyError,IndexError):pass
    if not path.startswith('/') or len(path)>512:raise KeyError
    parts=path.split('/')[1:]
    if parts and parts[0]=='preview' and not (isinstance(root,dict) and 'preview' in root):parts=parts[1:]
    for i,k in enumerate(parts):
        if isinstance(root,list) and k=='items' and i+1<len(parts) and parts[i+1].isdigit():continue
        root=at(root,'/'+k)
    return root

def preview(value,budget,preferred=()):
    """Preserve small subtrees and scalar values. Collapsed nodes are explicit, never guessed."""
    def tree(v,depth):
        if isinstance(v,str) and len(v)>110:
            return {'_more':'text','chars':len(v),'start':v[:42]}
        if not isinstance(v,(list,dict)):return v
        if len(pack(v))<=180:return v
        if depth>=5:return {'_more':len(v)}
        if isinstance(v,list):
            if len(v)==1:return [tree(v[0],depth+1)]
            out={'_more':'list','count':len(v)}
            if v and isinstance(v[0],dict):
                out['keys']=list(v[0])[:9]
                labels=[x.get('name',x.get('title',x.get('id'))) for x in v[:6] if isinstance(x,dict)]
                if labels and len(labels)==min(len(v),6) and all(isinstance(x,(int,str)) and len(str(x))<=60 for x in labels):out['items']=labels
                elif len(v)>=8:
                    for key in v[0]:
                        if not key.lower().endswith(('_name','_id','_code','_key')):continue
                        labels=[x.get(key) for x in v[:80] if isinstance(x,dict)]
                        if len(labels)!=min(len(v),80) or any(not isinstance(x,(int,str)) or len(str(x))>80 for x in labels):continue
                        if len(set(labels))!=len(labels):continue
                        out['indexBy']=key
                        out['items']=labels
                        while out['items'] and len(pack(out))>budget-150:out['items'].pop()
                        indexed={str(i):label for i,label in enumerate(out['items'])}
                        if len(pack(indexed))<budget-320:out['items']=indexed
                        break
            return out
        if depth>=2 and len(pack(v))>800 and not any(isinstance(x,list) and x and isinstance(x[0],dict) for x in v.values()):
            return {'_more':list(v)[:12]}
        out={}
        for key,x in list(v.items())[:32]:
            if key in preferred and len(pack(x))<=budget*.65:
                out[key]=x
            elif isinstance(x,dict) and len(pack(x))>340 and depth>=2 and not any(isinstance(t,list) for t in x.values()):
                out[key]={'_more':list(x)[:10]}
            else:out[key]=tree(x,depth+1)
        if len(v)>32:out['_more']=len(v)-32
        return out
    doc=tree(value,0)
    # Remove largest branches first, keeping their keys for navigation.
    for _ in range(48):
        if len(pack(doc))<=budget:return doc
        candidates=[]
        def scan(node):
            if isinstance(node,dict) and '_more' not in node or isinstance(node,list):
                for k,x in (node.items() if isinstance(node,dict) else enumerate(node)):
                    if k in preferred and len(pack(x))<=budget*.65:continue
                    if isinstance(x,(dict,list)):
                        cost=len(pack(x))
                        if cost>70 and not (node is doc and len(doc)<=3):candidates.append((cost,node,k,x))
                        scan(x)
        scan(doc)
        if not candidates:break
        def rank(t):
            cost,_,_,x=t
            if isinstance(x,list):return -1
            if preferred and any(field in x for field in preferred):return -2
            if '_more' in x:return 2 if x['_more']=='list' else cost+500
            if sum(isinstance(item,dict) and item.get('_more')=='list' for item in x.values())>=2:return 0
            if all(isinstance(item,(float,int,type(None))) for item in x.values()):return 1
            return cost
        cost,parent,k,x=max(candidates,key=rank)
        parent[k]={'_more':True} if isinstance(x,dict) and '_more' in x else {'_more':list(x)[:6] if isinstance(x,dict) else len(x)}
    if len(pack(doc))<=budget:return doc
    if isinstance(value,dict):
        keys=[]
        for key in value:
            if len(pack(keys+[key]))>budget-80:break
            keys.append(key)
        return {'_more':keys,'count':len(value)}
    return {'_more':len(value)}

def project(value, *, keep_fields=(), max_text=110):
    """Keep rows, paths and scalars. Mark omitted strings instead of guessing their value."""
    if isinstance(value, dict):
        return {
            key: item if key in keep_fields else project(item, keep_fields=keep_fields, max_text=max_text)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [project(item, keep_fields=keep_fields, max_text=max_text) for item in value]
    if isinstance(value, str) and len(value) > max_text:
        return {"_more": "text", "chars": len(value), "notice": "正文已省略，不可据此推断"}
    return value


class ReceiptView:
    def __init__(self,options):
        self.options=options
        self.archive={}
        self.reads=0

    def attach(self,event,description='', *, checkpoint=None, keep_fields=()):
        out=event['result']
        if event['kind']=='skill' or not isinstance(out,(str,dict,list)):return out
        if isinstance(out,dict) and (out.get('ok') is False or out.get('success') is False or out.get('error')):return out
        try:
            raw=pack(out)
            if len(raw)<=self.options.threshold:return out
            obj=json.loads(raw)
            saved = checkpoint.get("receiptView") if checkpoint is not None else None
            if saved:
                self.archive[saved["receipt"]] = obj
                event["receiptView"] = dict(id=saved["receipt"], preview=saved["preview"],
                                            rawChars=len(raw), sentChars=len(pack(saved)))
                return saved
            # A view must not expose non-JSON Python attributes.
            preferred=set(re.findall(r'[A-Za-z_][A-Za-z0-9_]{2,}',description)) if self.options.prioritize else set()
            head = project(obj, keep_fields=keep_fields) if keep_fields else preview(obj,self.options.preview,preferred)
        except (ValueError,TypeError,RecursionError):return out
        key='V'+secrets.token_hex(3)
        while key in self.archive:key='V'+secrets.token_hex(3)
        payload=dict(partial=True,preview=head,
            notice='这是局部预览。_more 折叠了原始值。需要未展示的细节时调用 read_fields 读取原路径，不要猜测或重复查询。')
        paths=[]
        def anchors(node,base=''):
            if isinstance(node,dict) and '_more' in node:
                if node['_more']=='list' and node.get('count'):
                    paths.append(base+'/0')
                elif node['_more']=='text':paths.append(base)
            elif isinstance(node,(dict,list)):
                for k,x in (node.items() if isinstance(node,dict) else enumerate(node)):
                    anchors(x,base+'/'+str(k).replace('~','~0').replace('/','~1'))
        anchors(head)
        if paths:payload['examplePaths']=[s for s in paths if len(s)<=120][:4]
        payload['receipt']=key
        size=len(pack(payload))
        if size>=len(raw)*.88:return out
        if checkpoint is not None:
            checkpoint["receiptView"] = payload
        self.archive[key]=obj
        event['receiptView']=dict(id=key,preview=head,rawChars=len(raw),sentChars=size)
        return payload

    def read(self,receipt,paths,offset=0):
        if receipt not in self.archive:return dict(success=False,error='编号无效，只能读取本轮已折叠的结果。')
        if not 1<=len(paths)<=6 or offset<0 or (offset and len(paths)>1):
            return dict(success=False,error='每次选 1 到 6 个路径。分页时只选一个路径。')
        results={}
        remaining=self.options.page
        root=self.archive[receipt]
        for path in dict.fromkeys(paths):
            try:v=read_path(root,path)
            except (IndexError,KeyError):
                return dict(success=False,error='路径不存在。使用从根开始的 JSON Pointer，数组从 0 开始。不含 preview、_more。',rootKeys=list(root)[:16] if isinstance(root,dict) else [])
            raw=v if isinstance(v,str) else pack(v)
            if offset>len(raw):return dict(success=False,error='起点超出范围。')
            if not offset and len(raw)<=remaining:
                results[path]=v
                remaining-=len(raw)
            else:
                if len(paths)>1:return dict(success=False,error='字段合计超出单页，请单独读取或缩小范围。')
                end=min(len(raw),offset+remaining)
                return dict(success=True,path=path,fragment=raw[offset:end],partial=end<len(raw),nextOffset=end if end<len(raw) else None)
        return dict(success=True,fields=results)

    def tool(self,d,before,step):
        async def read_fields(receipt:str,paths:list[str],offset:int=0)->dict:
            before('read_fields')
            data=self.read(receipt,paths,offset)
            self.reads+=1
            labels='、'.join(str(k)[:96] or '根' for k in paths[:6])
            step(**policy.hook(d,'receipts',receipt[:18]+' · '+(labels if data['success'] else data['error']),
                    operation='read_fields',receipt=receipt[:18],paths=[k[:512] for k in paths[:6]],offset=offset,success=data['success'],
                    returnedChars=len(pack(data)),result=data))
            return data
        return Tool(read_fields,name='read_fields',sequential=True,
              description='从本轮局部预览读取原始字段，无需再次查询。paths 为 JSON Pointer 数组，例如 ["/data/items/0/price"]，[""] 读根，不含 preview。长字段按 nextOffset 续读。')
