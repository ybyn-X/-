# Agent 组装 MVP

参考 DeerFlow 的基本组织方式：每个 Agent 独立目录，共享工具与中间件实现，由一个工厂调用 LangChain `create_agent` 完成组装。配置使用 Python 原生支持的 TOML。

## 文件结构

```text
main.py                         命令行入口
config/
  agents/
    general/
      config.toml               模型、工具、中间件选择
      SOUL.md                   这个 Agent 的系统提示词
    shipping/                   第二个 Agent，保留为简单示例
      config.toml
      SOUL.md
agent_factory/
  configuration.py             读取一个 Agent 目录并校验
  contracts.py                 AgentDefinition 与调用契约
  factory.py                   加载组件并调用 create_agent
  agent.py                     对外 invoke 接口
  tool.py                      从 Python 引用构造工具
  skill.py                     读取配置中选择的 Skill
  _loading.py                  解析 Python 引用并实例化组件
tools/                        文件操作等共享工具实现
middleware/                   延迟发现、工具错误处理等实现
skills/                       可选技能文本
tests/                        脚本模型与临时目录测试
```

## 定义 Agent

`config/agents/general/config.toml`：

```toml
[model]
ref = "langchain_openai:ChatOpenAI"
model = "gpt-4.1-mini"
temperature = 0.2

[tools]
list_directory = "tools.filesystem:list_directory"
read_file = "tools.filesystem:read_file"
write_file = "tools.filesystem:write_file"
str_replace = "tools.filesystem:str_replace"
tool_research = "tools.tool_research:tool_research"

[[middleware]]
ref = "middleware.tool_errors:ToolErrorMiddleware"

[[middleware]]
ref = "middleware.deferred_middleware:DeferredMiddleware"
deferred_names = ["write_file", "str_replace"]

[[middleware]]
ref = "langchain.agents.middleware:TodoListMiddleware"
```

Agent 名称取自目录名。同目录的 `SOUL.md` 提供系统提示词。`[model]` 必填，`ref` 指向模型构造器，其余字段作为关键字参数传入。`[tools]` 声明工具名称及其 Python 引用。每个 `[[middleware]]` 声明一个中间件及其构造参数，工厂按声明顺序创建实例并传给 LangChain。

可选的顶层 `skills` 数组放在第一个 TOML 表之前。路径相对于当前 Agent 的 `config.toml` 所在目录。例如 shipping 使用 `skills = ["../../../skills/shipping/SKILL.md"]`，组装时将正文附加到系统提示词。

新增 Agent 时，在 `config/agents/` 下新建目录，写入这两个文件，再调用 `AgentFactory.create_by_name("目录名")`。

## 扩展配置

工具工厂可以显式声明，即使不传构造参数也会调用。已有的工具字符串和带参工具表仍可使用：

```toml
[tools.shipping_fee]
ref = "my_package.tools:make_shipping_fee"
kind = "factory"
```

`AgentFactory.describe(name)` 只读取声明，不导入组件。实际工具重名或 `DeferredMiddleware` 引用了不存在的工具，会在创建 Agent 时报告。

配置根目录下的 `defaults.toml` 可通过 `[[middleware]]` 提供全局中间件。给默认项设置 `id` 后，Agent 可以用相同 `id` 和新的 `ref` 原位替换，或用 `id` 加 `disabled = true` 禁用。未覆盖的默认项继续生效，Agent 新增项排在最后。`id` 和 `disabled` 不会传给构造器。

两级配置的 `[metadata]` 会进入运行元数据：Agent 配置覆盖全局默认值，调用方的 `config["metadata"]` 再覆盖同名键。

## 组装路径

```mermaid
flowchart LR
    A[Agent 名称] --> B[读取 config.toml + SOUL.md]
    B --> C[加载模型和完整工具]
    C --> D[构造中间件及附加工具]
    D --> E[LangChain create_agent]
    E --> F[模型 → 工具 → 模型]
```

LangChain 执行模型和工具循环。工具加载器按 `[tools]` 中的引用加载实现。`ToolErrorMiddleware` 把可恢复的文件和输入错误返回给模型，`TodoListMiddleware` 提供 `write_todos`。

需要延迟发现时，在 `[tools]` 中声明 `tool_research`，并给 `DeferredMiddleware` 配置 `deferred_names`。`tool_research` 是普通工具，LangGraph 在执行时通过 `ToolRuntime.tools` 提供当前工具列表。加载器用 `agent:configured` 标记 Agent 显式选择的工具，搜索只匹配其中的其他可执行工具。发现结果写入本次对话的 `promoted_tools`。下一轮模型请求会带上已发现工具的 schema。

## 运行

```powershell
python -m pip install -e ".[chat]"
python main.py --workspace C:/work/my-task "读取 notes.txt，整理为 summary.md 并回读验证"
```

使用内置 Agent 调用 OpenAI 前，在运行环境设置 `OPENAI_API_KEY`。工作目录必须已存在。

```python
from agent_factory import AgentFactory

agent = AgentFactory.create_by_name("general")
result = agent.invoke(
    {"messages": [("user", "读取 notes.txt，整理摘要到 summary.md")]},
    config={
        "configurable": {"workspace_root": "C:/work/my-task"},
        "recursion_limit": 50,
    },
)
print(result["messages"][-1].content)
```

用 `config_dir` 指定另一个包含 `agents/` 的配置根目录。离线测试可通过 `model_name` 传入聊天模型实例。

### 会话续接

默认不保存会话。需要会话续接时，在应用启动层注入 checkpointer（也可以通过 `LangChainBuilder(store=...)` 注入运行时 store）：

```python
from agent_factory import AgentFactory, LangChainBuilder
from langgraph.checkpoint.memory import InMemorySaver

agent = AgentFactory(builder=LangChainBuilder(checkpointer=InMemorySaver())).create("shipping")
config = {"configurable": {"thread_id": "order-42"}}
agent.invoke({"messages": [("user", "商品小计 120 元")]}, config=config)
agent.invoke({"messages": [("user", "再解释一下规则")]}, config=config)
```

同一 `thread_id` 续接会话，不同 ID 使用独立状态。若多个 Agent 共用同一个 checkpointer，由调用方分配互不冲突的 ID。`InMemorySaver` 只保留进程内状态，跨进程恢复要注入持久化实现。

## 当前边界与验证

- 文件工具只接受指定 workspace_root 下的相对路径；拒绝父目录跳转、链接、junction 和 ADS。workspace_root 由调用方注入，模型不能指定。
- 文本限 1,000,000 字节；目录最多返回 200 项。写入默认不覆盖，精确替换必须唯一匹配，目录不自动创建。
- 本地文件工具不等于隔离沙箱；不提供恶意进程并发换路径防护或跨进程编辑冲突控制。
- SOUL.md 在 MVP 中直接作为系统提示词；尚未引入 DeerFlow 的基础提示词与 SOUL 分层模板。
- 当前不内置数据库、多用户、插件发现、工具分组或子 Agent。未注入 checkpointer 时，新调用不自动恢复上次状态。

运行 `python -m pytest -q`。测试验证多 Agent 加载、缺失配置诊断、规划→发现→写入→替换→回读，以及越界、覆盖保护和错误恢复。

参考：[DeerFlow Agent 配置](https://github.com/bytedance/deer-flow/blob/main/backend/packages/harness/deerflow/config/agents_config.py)、[Lead Agent 组装](https://github.com/bytedance/deer-flow/blob/main/backend/packages/harness/deerflow/agents/lead_agent/agent.py)。参考的是目录与职责组织；这里不复制其大型运行体系。

## 从 Python 提交单节点任务

在项目根目录运行 `python -m examples.single_node_workflow`。示例使用真实的 Agent 和外层 LangGraph，只有聊天模型由本地脚本替代，不需要模型密钥。模型阻塞时，独立读取器已能查到 `task_id` 的 `running` 状态；放行后，再打开读取器可查到同一 `succeeded` 记录和 `{'answer': 'offline result'}`。

- 用 `WorkflowDefinition` 声明输入字段（键和 JSON 值类型须完全匹配）、一个 `NodeSpec` 和最终产物选择器。两个适配器分别构造 Agent 输入、提取可持久化的 JSON 对象，不会默认保存会话历史。
- `async with open_runtime(definitions, data_dir, limits=None, policies=RuntimePolicies(...)) as runtime:` 打开宿主。`await runtime.submit(topic, inputs, workspace_root=...)` 返回 `TaskHandle`；`get` 查已提交状态，`wait` 等执行收尾。内置文件、shell 工具要求显式提供已存在的工作目录；自定义工作区工具在主题上声明 `requires_workspace=True`。
- `async with open_reader(data_dir) as reader:` 仅提供 `get` 和 `events`。用 `page = await reader.events(task_id, view="program", after_seq=0, limit=100)` 读取程序事件，下一页传 `page.next_after_seq`。预期调用错误可检查 `WorkflowError.code`。
- 同一本地数据目录只允许一个写宿主；竞争者收到 `STORE_IN_USE`。只读查询不抢锁、不触发恢复。正常退出会先排空已受理的工作；崩溃后，下一个取得锁的宿主将旧的 `accepted`、`running` 任务记为 `interrupted`，保留已有步骤和终态，不重跑节点。锁文件在关闭后保留，不要手工删除。
- 在同一任务内按 `(node_run_id, call_ref)` 对照两个视图：`program` 中的 `tool.result` 描述工具返回的性质或规模，`model` 中的 `model.feedback` 记录每个 `round_id` 实际进入聊天客户端的文本工具反馈。反馈事件在两种视图中有相同的 `seq`；程序专属的 `tool.error` 不等于模型收到错误。
- 命中模型缓存的请求不会产生投递证据。实际生成结束或报错后，同一轮的文本反馈在一个事务中落库；读取器不会看到只提交一半的输入。
- `model.plan`（显式 `Plan:` / `计划：` 或 `write_todos`）和 `model.tool_choice` 是该轮输出。采集器不查询隐藏推理、工具附件或完整状态，不二次裁剪已投递反馈。凭据键值和 Bearer 标记会脱敏；对没有标签的敏感字符串，宿主可在 `RuntimePolicies(sensitive_values=(... ,))` 指定需要从证据中遮盖的字面值。
- 工作流支持单节点、顺序链和按拓扑层并行的静态条件图。不支持的库版本返回 `UNSUPPORTED_STORE_VERSION`，不会自动降级或重建。

### 离线验证条件分叉与汇合

运行 `python -m examples.selected_branches`。同一张图分别选左、右、双分支或空分支；空分支由 `route → join` 直达出口。双选时两个模型都进入屏障后才放行；示例等第一个节点的成功记录已能从 SQLite 读到，再验证汇合调用数仍为零，随后反转完成顺序重跑。

`EdgeSpec(source, target, condition)` 的可选条件是受信函数，只接收源节点声明产物的副本，返回 `RouteDecision(selected, basis)`。`basis` 是简短的选择依据，不应包含私有产物。在程序视图用 `workflow.edge` 的 `source`、`target`、`selected`、`basis` 查选路，用 `node.started` 的 `is_join` 和 `parent_run_ids` 查实际依赖；不要按 `seq` 推断父子关系。节点只接收本次路径上的绑定：未参与的源不交付字段，已参与的源缺字段仍报 `BINDING_ERROR`。

### 有界 I/O

`open_runtime(..., limits=RuntimeLimits(io_active_limit=1, io_queue_limit=1))` 为同一宿主的模型和工具调用合用一个执行位和一个 FIFO 等待位。等待位为零时不等待；未传 `limits` 保留原调用行为。已受理的任务遇到满载时，按原 `task_id` 可读到 `failed` 和 `failure.code == "RESOURCE_BUSY"`，其中 `stage`、`resource`、`work_id` 可定位具体的被拒工作。

程序视图中按 `work_id` 对照 `work.queued`（若曾等待）、`work.admitted`、`work.finished` 或 `work.rejected`。`queue_ns` 是入队至取得名额，`dispatch_ns` 是取得名额至宿主收回结果，`execution_ns` 在实际调用客户端或工具入口测量，不是服务商端的推理时间。原生异步调用在事件循环上执行，标准同步回退走共享线程池。SQLite 的写线程不参与这组名额。

对于 LangChain 的 `RunnableBinding`、`RunnableSequence` 和 `RunnableParallel` 标准委托路径，容器本身不占名额。每个实际执行的子步骤独立准入、计时；一个模型绑定调用因此可能对应多个 `work_id`。`client_step` 是组合中的子步骤位置（从零开始；并行分支按声明顺序），不保存绑定参数。区分仍在执行的工作时，按 `work_id` 对照准入和完成事件。

运行 `python -m examples.io_overload`，在不使用 API 密钥的情况下分别观察异步模型和阻塞读工具的 A 执行、B 等待、C 原任务繁忙；释放 A 后 B 才进入。

### 受信 CPU 工具

在 Agent 的 `config.toml` 注册核函数，然后用 `RuntimeLimits(io_active_limit=1, io_queue_limit=1, cpu_active_limit=1, cpu_queue_limit=1)` 打开宿主。CPU 的默认容量为一个执行位、零个等待位；未启用 `RuntimeLimits` 时不能运行 CPU 工具。Windows 的 `ProcessPoolExecutor` 最多支持 61 个工作进程，因此 `cpu_active_limit` 超过 61 时，构造 `RuntimeLimits` 就会报错。

```toml
[tools.calculate]
kind = "factory"
ref = "workflow_runtime.cpu_tools:cpu_tool"
kernel = "examples.cpu_isolation:sum_squares"
```

核函数必须是可导入的同步顶层函数，使用具名、有类型注解的参数，接受并返回 JSON 值。核函数不能声明名为 `runtime` 的参数：LangGraph 保留该名称，用于注入宿主的 `ToolRuntime`。调用方只能选择已绑定的工具并满足其参数约束，不能传入新的导入路径。工具外壳留在宿主；准入成功后才把受信目标和 JSON 参数送入 `spawn` 进程池。进程池不是安全沙箱。启动宿主的脚本请使用 `if __name__ == '__main__':` 保护入口。

运行 `python -m examples.cpu_isolation`：离线模型先选择 `calculate`，另一次调用占住 I/O 位时核函数仍进入子进程。反过来，核尚未放行时独立的模型调用已完成。示例对照宿主与子进程 PID，再从原任务读回平方和 55。程序视图中 `resource="cpu"` 的 `execution_ns` 只覆盖核函数入口至返回；`dispatch_ns` 还包含进程启动、传输和收回结果。进程失联时任务失败，工作记录保留 `failure_phase` 和 `execution_missing_reason`，实际执行时间为 `null`。不重放失联工作；关闭并重新打开宿主才能使用新的进程池。

### 工具错误与节点失败

运行 `python -m examples.contain_node_failures`。先看单节点 Agent 如何在真实的 `write` 工具拒绝无效路径后，收到错误、改用工作区内的路径并成功；原始错误仍可从 `program` 视图查到。随后，同主题的 T1 在完成一次有效写入后遇到未处理异常。T1 的汇合节点没有启动，之前的文件没有回滚或重写。另一个会话 T2 在 T1 的阻塞模型调用返回前已独立汇合成功。

用 `(await reader.get(task_id)).status` 查看终态，不要按最后一条日志判断成功。普通节点异常的 `failure` 和对应的 `task.failed` 程序事件给出 `node_run_id`、`stage`（`input`、`agent` 或 `output`）及公开的异常类别 `reason`；不保存原始异常文本。迟到的 `work.finished` 只说明该工作已结束，不会改变 T1 的失败终态。

### 可选终点评估

主题可在 `WorkflowDefinition(evaluator=...)` 注册 `async def evaluate(record: TaskRecord) -> str`。插件收到已提交的执行终态快照，可读取 `record.result`、`record.failure` 和 `record.nodes` 中已有的声明产物。返回值是一条可公开的文本回执；写入 `evaluation_receipt` 前会按凭据标签和 `RuntimePolicies.sensitive_values` 脱敏。独立的 JSON 和夹在文字中的 JSON 使用同一规则：凭据字段的整个值被遮盖，邻近的公开字段仍可读。遇到凭据标签但无法确定值的结束位置时，从该值起遮盖不明确的后文。

未配置时 `evaluation_status` 是 `not_configured`。配置后，执行期间为 `waiting`；赢得终态事务的收尾方提交 `pending` 后才调用插件。`get` 此时已能读到执行结果，`wait` 等到回执（`succeeded`）或错误（`error`）。抛错或返回非字符串只写程序事件 `evaluation.error`（`code=EVALUATION_FAILED`），不泄露原异常、不重跑节点。新宿主把旧的未完成评估标为 `interrupted`，不补调、不虚构回执。运行 `python -m examples.terminal_evaluation` 可离线观察正常收尾、错误和崩溃接管。

### 完整离线发布检查

在仓库根目录运行 `python -m examples.verify_workflows_end_to_end`，无需模型密钥。一个宿主依次接收两对同主题任务。每对任务在根节点会合，每个任务的写文件和计算摘要分支也必须同时到达各自的屏障。输出列出四个任务号、汇合产物（含 `spawn` 子进程 PID）或结构化失败，以及每个任务自己的一次评估回执。

`fault-report` 先收到工具的安全反馈、更正标签，再在写入节点失败；其同伴仍然完成，迟到的兄弟分支不能重写终态。宿主打开期间独立进程尝试抢锁须得到 `STORE_IN_USE`。宿主关闭后，另一个只读进程按原任务号回查产物、实际父节点和两种事件视图。退出时删除临时数据库和各自的工作区。

发布门禁：`python -m pytest -q tests/workflows/test_11_verify_workflows_end_to_end.py`。同一进程连续运行两轮，并故意错配任务号和工具调用证据，确认不会误判为成功。Ubuntu / Windows 的 CI 均要求实际收集并执行此门禁。
