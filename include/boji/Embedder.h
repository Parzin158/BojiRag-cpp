// 向量化：把文本转换为向量，调用 Embedding 能力（本地模型，纯 CPU）。
//
// 线程模型：一个 Embedder 实例会被多个 worker 线程同时调用，因此实现必须
// 保证 Embed()/EmbedQuery() 可并发（ONNX Session 的 Run 可并发，但内部会竞争
// 内存/线程池；SentencePiece 的 Encode 也只建议在加载完成后并发只读使用）。
//
// 约定：所有输出向量都已 L2 归一化，向量检索直接用内积 = 余弦相似度。
//
// 嵌入器是整个系统里最重要的可插拔接缝：运行时从不直接和具体模型打交道，
// 只通过 Embedder 交互。
//   * hash：确定性的词袋嵌入（零依赖，仅用于流程验证）。
//   * onnx：ONNX Runtime + bge-m3（首选）/ multilingual-e5（兜底），
//     需启用 BOJI_WITH_ONNX。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "boji/Tokenizer.h"

namespace boji {

struct EmbedConfig {
    int dim = 256;               // hash 嵌入维度；onnx 时从模型输出自动推断，忽略此项
    // "hash"（默认）或 "onnx:<模型路径>"（如 "onnx:./models/bge-m3.onnx"）。
    std::string model = "hash";
    // SentencePiece 模型路径；缺省为模型同目录下的 sentencepiece.bpe.model。
    std::string tokenizer;
    int batch = 32;
    int max_length = 512;        // 最大序列长度（token），超出截断
    int intra_op_threads = 0;    // ONNX Runtime 内部线程数；0 表示默认
    int inter_op_threads = 0;    // ONNX Runtime inter-op 线程数；0 表示默认
    // 池化方式（仅当模型输出 [batch, seq, dim] 时生效）：
    //   "cls" 取首 token（bge-m3 / XLM-R 用此）；"mean" 按 mask 平均。
    std::string pooling = "cls";
    // bge/e5 等模型通常只需在查询侧加指令前缀（bge-m3 无需，e5 需 "query:"）。
    std::string query_prefix;
    std::string passage_prefix;
};

// 分词器见 Tokenizer.h（嵌入器与重排器共用）。
class Embedder {
public:
    virtual ~Embedder() = default;
    virtual int dim() const = 0;
    virtual std::string_view name() const = 0;

    // 批量嵌入一段文本。`out` 会被调整大小为 texts.size() * dim()，
    // 按行主序排列，且每一行都做了 L2 归一化（使点积 == 余弦）。
    // 视为纯函数：不修改嵌入器逻辑状态（性能缓冲可用 mutable）。
    virtual void Embed(const std::vector<std::string_view>& texts,
                       std::vector<float>& out) const = 0;

    // 查询侧嵌入（可能会加指令前缀）。
    virtual void EmbedQuery(std::string_view text, std::vector<float>& out) const = 0;
};

// 按 cfg.model 选择实现：onnx: 前缀路由到 ONNX 实现，否则回退 hash。
// 失败时（如模型加载失败、未启用 ONNX）返回 nullptr 并写 error。
std::unique_ptr<Embedder> MakeEmbedder(const EmbedConfig& cfg, std::string* error = nullptr);

// ONNX 实现工厂（定义于 EmbedderOnnx.cpp，仅 BOJI_WITH_ONNX 时真正实现）。
std::unique_ptr<Embedder> MakeOnnxEmbedder(const EmbedConfig& cfg, std::string* error);

}  // namespace boji
