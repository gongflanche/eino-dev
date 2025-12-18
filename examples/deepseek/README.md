# DeepSeek + Eino 最小示例（Chain & Graph + BMI Tool）

> 如果 `replace` 路径与你本地目录不同，请先改 `go.mod`。默认假设本仓库平级存在 `eino` 与 `eino-ext`（或手动指向已下载路径）。

## 1. 环境
- Go ≥ 1.20
- 复制 `env.example` 为 `.env`，填好：
  - `DEEPSEEK_API_KEY`
  - `DEEPSEEK_BASE_URL`（默认 `https://api.deepseek.com`）
  - `DEEPSEEK_MODEL=deepseek-reasoner`（思考模式；若用 chat 也可加 `thinking.enabled`）
  - 温度：0.0（在思考模式下会被忽略，但可传入兼容）

## 2. 运行
```bash
cd agent-dev/examples/deepseek
go run ./chain   # 最小问答
go run ./graph   # BMI tool_call
```

## 3. 目录
- `chain/main.go`：系统提示 + ChatModel（思考模式、温度 0.0）
- `graph/main.go`：模板 → 模型 → BMI Tool → 回传模型（tool_call）
- `env.example`：环境变量模板
- `go.mod`：示例模块（记得调整 replace）

## 4. 提示词与安全
- 健康助手需声明“非医疗诊断，若有不适请咨询专业医生”。
- 可在模板中加兜底：“如遇超出能力或缺少数据，需明确说明并给出下一步建议”。

## 5. Tool vs 普通函数调用的区别

### 普通函数调用
```go
// 程序直接决定何时调用
result := calculateBMI(1.70, 70)
fmt.Println(result)
```
- 程序直接控制调用时机
- 直接获取结果
- 没有 LLM 参与决策

### Tool 调用（LLM Agent 模式）
```go
// 1. 定义 Tool（带描述信息）
tool := newBMITool()  // 包含 ToolInfo：名称、描述、参数定义

// 2. 绑定到 LLM（让 LLM 知道有这个工具）
chatModel.BindTools([]*schema.ToolInfo{toolInfo})

// 3. LLM 自主决策
// 用户问："我身高1.70米，体重70公斤，帮我算BMI"
// -> LLM 思考：需要计算 BMI，应该调用 calc_bmi 工具
// -> LLM 生成 tool_call：{"name": "calc_bmi", "arguments": {"height_m": 1.70, "weight_kg": 70}}
// -> 工具执行：返回 BMI=24.22
// -> 结果回传 LLM：LLM 基于结果生成最终回答："您的 BMI 是 24.22，属于正常范围..."
```

**关键区别：**
1. **LLM 自主决策**：LLM 根据 ToolInfo 的描述，自主决定是否需要调用工具
2. **结构化描述**：ToolInfo 包含名称、描述、参数定义，LLM 可以理解工具用途
3. **结果回传**：工具执行结果会作为消息回传给 LLM，LLM 基于结果生成最终回答
4. **ReAct 模式**：Reasoning（LLM思考） + Acting（调用工具） + Observing（观察结果）

### 运行示例查看完整流程
运行 `go run ./graph` 会看到：
```
[工具绑定] LLM 已知道可用的工具：calc_bmi, get_today_steps
[Tool Call 触发] LLM 自主决定调用 1 个工具:
  Tool[0]: calc_bmi, 参数: {"height_m":1.70,"weight_kg":70}
[工具结果回传] 工具执行完成，结果将回传给 LLM 生成最终回答
answer: 您的 BMI 是 24.22，属于正常范围...
```

## 6. DeepSeek 文档
- 思考模式：https://api-docs.deepseek.com/zh-cn/guides/thinking_mode
- 参数设置：https://api-docs.deepseek.com/zh-cn/quick_start/parameter_settings

