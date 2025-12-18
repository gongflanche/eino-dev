package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"strings"

	openai "github.com/cloudwego/eino-ext/components/model/openai"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/components/prompt"
	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/components/tool/utils"
	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"
)

func main() {
	// 尝试从 .env 文件加载环境变量
	loadEnvFile(".env")

	ctx := context.Background()

	/*
	 * Tool vs 普通函数调用的本质区别：
	 *
	 * 普通函数调用：
	 *   program -> function() -> result
	 *   程序直接决定何时调用，直接获取结果
	 *
	 * Tool 调用（LLM Agent 模式）：
	 *   user query -> LLM 思考 -> LLM 自主决定调用 Tool -> Tool 执行 -> 结果回传 LLM -> LLM 生成最终回答
	 *   LLM 根据 ToolInfo 的描述，自主决定是否需要调用工具
	 *   这是 ReAct 模式：Reasoning + Acting + Observing
	 */

	chatModel := newDeepSeekModel(ctx)
	bmiTool := newBMITool()
	stepsTool := newStepsTool()

	// 获取所有工具的 ToolInfo（这是关键：LLM 需要这些描述来决定是否调用）
	bmiInfo, err := bmiTool.Info(ctx)
	if err != nil {
		log.Fatalf("get bmi tool info failed: %v", err)
	}
	stepsInfo, err := stepsTool.Info(ctx)
	if err != nil {
		log.Fatalf("get steps tool info failed: %v", err)
	}

	// 绑定所有工具到模型（关键步骤：让 LLM 知道有哪些工具可用）
	// LLM 会根据 ToolInfo 的描述，自主决定在什么情况下调用哪个工具
	// 这不是程序直接调用，而是 LLM 的自主决策！
	// 注意：ToolCallingChatModel 使用 WithTools 方法，返回新实例（避免并发问题）
	chatModelWithTools, err := chatModel.WithTools([]*schema.ToolInfo{bmiInfo, stepsInfo})
	if err != nil {
		log.Fatalf("bind tools failed: %v", err)
	}
	log.Println("[工具绑定] LLM 已知道可用的工具：calc_bmi, get_today_steps")

	toolsNode, err := compose.NewToolNode(ctx, &compose.ToolsNodeConfig{
		Tools: []tool.BaseTool{bmiTool, stepsTool},
	})
	if err != nil {
		log.Fatalf("new tools node failed: %v", err)
	}

	chatTpl := prompt.FromMessages(schema.FString,
		schema.SystemMessage("你是健康助手，可以：1) 使用 calc_bmi 工具计算 BMI；2) 使用 get_today_steps 工具查询今日步数。根据用户问题选择合适的工具，再给出生活方式建议。请声明非医疗诊断。"),
		schema.UserMessage("{query}"),
	)

	const (
		nodeTemplate  = "template"
		nodeModel     = "model"
		nodeTools     = "tools"
		nodeConverter = "converter"
	)

	branch := compose.NewStreamGraphBranch(func(ctx context.Context, input *schema.StreamReader[*schema.Message]) (string, error) {
		defer input.Close()
		msg, err := input.Recv()
		if err != nil {
			return "", err
		}
		// 关键区别：LLM 模型自主决定是否调用工具
		if len(msg.ToolCalls) > 0 {
			log.Printf("\n[Tool Call 触发] LLM 自主决定调用 %d 个工具:", len(msg.ToolCalls))
			for i, tc := range msg.ToolCalls {
				log.Printf("  Tool[%d]: %s, 参数: %s", i, tc.Function.Name, tc.Function.Arguments)
			}
			return nodeTools, nil
		}
		log.Println("\n[直接回答] LLM 决定不调用工具，直接回答")
		return compose.END, nil
	}, map[string]bool{compose.END: true, nodeTools: true})

	graph := compose.NewGraph[map[string]any, *schema.Message]()
	_ = graph.AddChatTemplateNode(nodeTemplate, chatTpl)
	_ = graph.AddChatModelNode(nodeModel, chatModelWithTools)
	_ = graph.AddToolsNode(nodeTools, toolsNode)
	_ = graph.AddLambdaNode(nodeConverter, compose.InvokableLambda(func(ctx context.Context, input []*schema.Message) (*schema.Message, error) {
		if len(input) == 0 {
			return nil, errors.New("empty messages")
		}
		// 工具执行结果会回传给 LLM，让 LLM 基于结果生成最终回答
		if len(input) > 0 && input[0].Role == schema.Tool {
			log.Printf("\n[工具结果回传] 工具执行完成，结果将回传给 LLM 生成最终回答")
		}
		return input[0], nil
	}))

	_ = graph.AddEdge(compose.START, nodeTemplate)
	_ = graph.AddEdge(nodeTemplate, nodeModel)
	_ = graph.AddBranch(nodeModel, branch)
	_ = graph.AddEdge(nodeTools, nodeConverter)
	_ = graph.AddEdge(nodeConverter, compose.END)

	runnable, err := graph.Compile(ctx)
	if err != nil {
		log.Fatalf("compile graph failed: %v", err)
	}

	// 示例1: 非流式调用（Invoke）
	log.Println("=== 示例1: 非流式调用 ===")
	out, err := runnable.Invoke(ctx, map[string]any{
		"query": "我身高1.70米，体重70公斤，帮我算BMI并给健康建议",
	})
	if err != nil {
		log.Fatalf("invoke failed: %v", err)
	}
	log.Printf("answer: %s\n", out.Content)

	// 示例2: 流式调用（Stream）- 打印流片段
	log.Println("\n=== 示例2: 流式调用（打印流片段）===")
	stream, err := runnable.Stream(ctx, map[string]any{
		"query": "我今天走了8000步，这个步数够吗？",
	})
	if err != nil {
		log.Fatalf("stream failed: %v", err)
	}
	defer stream.Close()

	log.Print("流式输出: ")
	for {
		chunk, err := stream.Recv()
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			log.Fatalf("recv stream failed: %v", err)
		}
		// 打印每个流片段
		if chunk.Content != "" {
			fmt.Print(chunk.Content)
		}
	}
	fmt.Println() // 换行
}

func newDeepSeekModel(ctx context.Context) model.ToolCallingChatModel {
	apiKey := os.Getenv("DEEPSEEK_API_KEY")
	baseURL := os.Getenv("DEEPSEEK_BASE_URL")
	modelName := os.Getenv("DEEPSEEK_MODEL")

	if baseURL == "" {
		baseURL = "https://api.deepseek.com"
	}
	if modelName == "" {
		modelName = "deepseek-reasoner"
	}
	if apiKey == "" {
		log.Fatalf("missing DEEPSEEK_API_KEY")
	}
	log.Printf("using deepseek base=%s model=%s", baseURL, modelName)

	temp := float32(0.0)
	m, err := openai.NewChatModel(ctx, &openai.ChatModelConfig{
		APIKey:      apiKey,
		BaseURL:     baseURL,
		Model:       modelName,
		Temperature: &temp, // 固定温度 0.0
		// 如需显式开启思考模式，可在支持的版本中通过 ExtraBody/Options 传入:
		// ExtraBody: map[string]any{"thinking": map[string]any{"type": "enabled"}},
	})
	if err != nil {
		log.Fatalf("create deepseek chat model failed: %v", err)
	}
	return m
}

type bmiInput struct {
	HeightM  float64 `json:"height_m"`
	WeightKG float64 `json:"weight_kg"`
}

type bmiOutput struct {
	BMI float64 `json:"bmi"`
	Msg string  `json:"msg"`
}

// newBMITool 创建一个 Tool（不是普通函数）
//
// Tool vs 普通函数的区别：
// 1. Tool 有结构化描述（ToolInfo），LLM 可以根据描述自主决定是否调用
// 2. Tool 的调用由 LLM 模型自主决策，不是程序直接调用
// 3. Tool 的调用结果会作为消息回传给 LLM，让 LLM 基于结果生成最终回答
// 4. 这是 ReAct 模式：Reasoning（LLM思考） + Acting（调用工具） + Observing（观察结果）
func newBMITool() tool.InvokableTool {
	return utils.NewTool(&schema.ToolInfo{
		Name: "calc_bmi",
		Desc: "计算 BMI 并给出分类，参数 {height_m, weight_kg}",
		ParamsOneOf: schema.NewParamsOneOfByParams(map[string]*schema.ParameterInfo{
			"height_m": {
				Type: "number",
				Desc: "身高（米）",
			},
			"weight_kg": {
				Type: "number",
				Desc: "体重（千克）",
			},
		}),
	}, func(ctx context.Context, in *bmiInput) (*bmiOutput, error) {
		if in.HeightM <= 0 || in.WeightKG <= 0 {
			return nil, fmt.Errorf("height_m and weight_kg must be > 0")
		}
		bmi := in.WeightKG / (in.HeightM * in.HeightM)
		var cat string
		switch {
		case bmi < 18.5:
			cat = "偏低"
		case bmi < 24.0:
			cat = "正常"
		case bmi < 28.0:
			cat = "超重"
		default:
			cat = "肥胖"
		}
		return &bmiOutput{
			BMI: bmi,
			Msg: fmt.Sprintf("BMI=%.2f，分类=%s", bmi, cat),
		}, nil
	})
}

type stepsInput struct {
	Date string `json:"date,omitempty"` // 可选：日期，格式 YYYY-MM-DD，默认为今天
}

type stepsOutput struct {
	Steps    int    `json:"steps"`
	Date     string `json:"date"`
	Msg      string `json:"msg"`
	Goal     int    `json:"goal"`     // 目标步数
	Progress string `json:"progress"` // 完成进度
}

func newStepsTool() tool.InvokableTool {
	return utils.NewTool(&schema.ToolInfo{
		Name: "get_today_steps",
		Desc: "获取今日步数（mock 数据），可选参数 {date} 格式 YYYY-MM-DD，默认为今天",
		ParamsOneOf: schema.NewParamsOneOfByParams(map[string]*schema.ParameterInfo{
			"date": {
				Type: "string",
				Desc: "日期，格式 YYYY-MM-DD，默认为今天",
			},
		}),
	}, func(ctx context.Context, in *stepsInput) (*stepsOutput, error) {
		// Mock 数据：模拟返回今日步数
		// 实际应用中，这里应该从数据库或 API 获取真实数据
		steps := 8500 // mock 数据
		goal := 10000
		progress := float64(steps) / float64(goal) * 100

		date := in.Date
		if date == "" {
			// 如果没有指定日期，使用今天（简化处理，实际应该获取当前日期）
			date = "今天"
		}

		return &stepsOutput{
			Steps:    steps,
			Date:     date,
			Goal:     goal,
			Progress: fmt.Sprintf("%.1f%%", progress),
			Msg:      fmt.Sprintf("%s步数: %d步，目标: %d步，完成度: %.1f%%", date, steps, goal, progress),
		}, nil
	})
}

// loadEnvFile 从 .env 文件加载环境变量（如果文件存在）
func loadEnvFile(filename string) {
	file, err := os.Open(filename)
	if err != nil {
		// .env 文件不存在时忽略错误
		return
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		// 跳过空行和注释
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		// 解析 KEY=VALUE 格式
		parts := strings.SplitN(line, "=", 2)
		if len(parts) == 2 {
			key := strings.TrimSpace(parts[0])
			value := strings.TrimSpace(parts[1])
			// 如果环境变量未设置，则从 .env 文件读取
			if os.Getenv(key) == "" {
				os.Setenv(key, value)
			}
		}
	}
}
