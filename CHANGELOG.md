# 更新日志

## 3.3.2 · 2027-01-01

- **模型中断**　上游明确中断生成时，运行库会丢弃该次答复、工具指令和摘要，保留已知用量。托管会话可查询先前已执行的动作并恢复。若升级前已将中断指令存为待审批，批准或恢复时会拦截该指令，业务方可核对动作后取消请求。
- **接入**　更新到 `leap-agent-studio-runtime==3.3.2` 并刷新依赖锁。自定义适配器请在解析正文前保留[四种中断标志和用量](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.2/docs/configuration.md#排查一次请求)。发版流程用安装后的 Wheel 验证中断前后的工具执行、审批、恢复、历史和用量。

## 3.3.1 · 2027-01-01

- **模型过滤和拒答**　模型明确过滤或拒答时，运行库丢弃本次内容和工具指令，返回 `hold` 和对应的 `stop_reason`。升级前已等待审批的决策也会在执行前复查。先前已执行的写入可从 `actions` 核对。分段摘要和累积摘要遇到这些回包时继续使用原文。
- **中断用量**　托管会话会保留截断前模型已返回的用量。恢复、取消、重启后查询和同号重放按实际请求计量。升级前已丢失的用量无法从旧记录补回。
- **接入**　更新到 `leap-agent-studio-runtime==3.3.1` 并刷新依赖锁。自定义适配器在转码前保留 `finish_reason`、拒答标志和用量，按[运行配置](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.1/docs/configuration.md)处理暂停。发版流程在安装后的 Wheel 上验证结构化输出、工具执行、审批恢复、计量与摘要组合。

## 3.3.0 · 2027-01-01

- **重试与写工具**　启用预留答复时，连接重试、超时和溢出重发按实际剩余请求数重新选择工具和输出约束。最后一次请求只保留答复通道，审批恢复在写入前复查预算。
- **托管请求**　通过 `actions` 查询写工具已返回、结果待核对或尚未执行，取消后仍可核对已完成的操作。新增持久化后的状态通知。新请求绑定问题、显式引用及可选的 `input_key`。旧记录按原问题重放。[接入与恢复](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.0/docs/integration.md)
- **上下文**　稳定读复用保留原投影，避免裁剪后丢失唯一依据。消息布局按时间滑出旧摘要与问答，保护显式引用和业务附注。
- **结构化答复**　用 `tool_results` 按工具和参数筛选本轮回执。校验抛出 `MissingEvidence` 或窗口放不下当前工具依据时，以 `hold` 和 `missing_evidence` 结束，交给应用追问或处理。
- **升级与验证**　更新到 `leap-agent-studio-runtime==3.3.0` 并刷新依赖锁。已有会话库可直接读取。发版流程在安装后的 Wheel 上运行组合回归和[库存接入验收](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.0/examples/check_integration.py)。可替换模型传输以实测产品出口。

## 3.2.1 · 2027-01-01

- **自管分段历史的应用**　修复 3.2.0 后台任务传入额外关键字导致旧版 `SegmentQueue.compress` 覆写方法失效的问题。命中这个问题时，应用会继续使用原答，摘要任务回执为 `unavailable`。现在后台任务通过独立上下文关联追踪，按原有位置参数调用宿主方法。
- 将依赖更新为 `leap-agent-studio-runtime==3.2.1` 并刷新锁文件。已有的分块缓存可继续使用。下次读取符合分块条件的历史时，队列会重新调度缺失的摘要。

## 3.2.0 · 2027-01-01

- **Skill**　按需加载与业务查询分开计数。支持授权目录、同轮版本去重和常驻规则。小窗口优先精简旧回执与旧轮次，保护本轮问题、规则和最新依据。
- **工具纠错**　本地与 MCP 的参数校验失败可在预算内纠正一次，区分错参、权限拒绝、上游故障和写入结果未知。
- **结构化答复**　支持原生 JSON Schema 和 EBNF。工具与约束无法同发的模型可选分阶段收尾。已有协议继续使用 `final_result`。[协议与示例](https://github.com/Llugaes/agent-studio-kit/blob/v3.2.0/docs/integration.md)
- **诊断**　模型、工具、输入裁剪与后台压缩可以按轮次和步骤关联。通过观察回调读取供应商响应 ID，按需启用可过滤和脱敏的快照。
- **上下文**　分块摘要可搭配原生问答消息追加。原来的 JSON 布局仍是默认值。[上下文说明](https://github.com/Llugaes/agent-studio-kit/blob/v3.2.0/docs/context.md)
- **停止条件**　稳定只读工具可指定判断新进展的字段，减少重复检索。通过 `stop_reason` 查看收尾原因。

将依赖锁定到 `leap-agent-studio-runtime==3.2.0` 并刷新锁文件。启用 `agentic()` 且动态规则较多的应用请核对 `skill_calls`，默认每轮 4 次，所有工具仍共享 `maxTools`。原先自行给输出工具叠加文法的应用应在协议中选择原生模式。多步操作先按原版本处理完在途请求，再切换配置。[运行参数](https://github.com/Llugaes/agent-studio-kit/blob/v3.2.0/docs/configuration.md)

## 3.1.0 · 2026-12-30

### 新功能

- **对话历史**　已有会话数据库的应用可以用 `SegmentQueue` 在后台生成摘要。请求直接读取通过校验的摘要，尚未完成的部分继续用原答。应用可以沿用自己的缓存键和任务认领逻辑。
- **用量统计**　每次摘要尝试都会记录覆盖轮次、耗时、用量和采纳结果，方便把后台压缩成本与前台对话分开核算。

### 改进

- **长对话**　某段摘要因输出过长而截断时，队列会先处理其他段。等待期结束后，队列把截断段拆小重试，已经完成的段可继续复用。

### 升级方式

将依赖更新到 `leap-agent-studio-runtime==3.1.0` 并刷新锁文件。原有分段接口可继续使用。要接入自有缓存，从 `agent_runtime.segment_cache` 导入 `CachedBlock` 和 `SegmentQueue`，提供认领、保存和计量回调。[接入示例](https://github.com/Llugaes/agent-studio-kit/blob/v3.1.0/docs/context.md)

## 3.0.0

- **首次公开发布**　可通过 PyPI 安装 `leap-agent-studio-runtime`，在 Python 应用中注册模型和工具，配置调用预算、会话存储与异步摘要。
- **迁移**　旧发行包 `agent-studio-runtime` 使用相同的 `agent_runtime` 导入目录。升级时请替换依赖、更新锁文件，并在干净环境中安装。[3.0.0 版本页](https://pypi.org/project/leap-agent-studio-runtime/3.0.0/)
