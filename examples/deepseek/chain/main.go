package main

import (
	"bufio"
	"context"
	"log"
	"os"
	"strings"

	openai "github.com/cloudwego/eino-ext/components/model/openai"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/components/prompt"
	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"
)

func main() {
	// 尝试从 .env 文件加载环境变量
	loadEnvFile(".env")

	ctx := context.Background()

	chatModel := newDeepSeekModel(ctx)
	chatTpl := prompt.FromMessages(schema.FString,
		schema.SystemMessage("你是健康助手，提供生活方式建议，并声明非医疗诊断。用户输入：{query}"),
	)

	chain := compose.NewChain[map[string]any, *schema.Message]().
		AppendChatTemplate(chatTpl).
		AppendChatModel(chatModel)

	runnable, err := chain.Compile(ctx)
	if err != nil {
		log.Fatalf("compile chain failed: %v", err)
	}

	out, err := runnable.Invoke(ctx, map[string]any{
		"query": "每天走多少步有助于心血管健康？",
	})
	if err != nil {
		log.Fatalf("invoke failed: %v", err)
	}
	log.Printf("answer: %s", out.Content)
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
		Model:       modelName, // e.g. deepseek-reasoner
		Temperature: &temp,     // 固定温度 0.0
		// 如需显式开启思考模式，可在支持的版本中通过 ExtraBody/Options 传入:
		// ExtraBody: map[string]any{"thinking": map[string]any{"type": "enabled"}},
		// 部分版本温度字段可能不可用；若可用建议设为 0.0。
	})
	if err != nil {
		log.Fatalf("create deepseek chat model failed: %v", err)
	}
	return m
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
