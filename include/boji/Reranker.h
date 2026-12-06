// ===========================================================================
// Reranker — 召回后的精排接口
// ===========================================================================
//
// 重排是可选阶段：Retriever 先做向量 + BM25 混合召回，Reranker 再对候选做
// cross-encoder 打分。实现可以是 ONNX（bge-reranker），也可以是空实现。
// Rerank 不改变 Hit 的正文/元数据，只更新排序与 Hit::score。
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "boji/Types.h"

namespace boji {

// 重排器：对召回候选做精排（cross-encoder 等），用于提升最终排序质量。
class Reranker {
public:
    virtual ~Reranker() = default;
    virtual std::string_view name() const = 0;
    // 对候选重排，返回按相关度降序的前 top_k 个；命中的 Hit::score 更新为重排分。
    virtual std::vector<Hit> Rerank(std::string_view query,
                                    const std::vector<Hit>& candidates,
                                    int top_k) const = 0;
};

struct RerankConfig {
    std::string model;         // "onnx:<模型路径>"（如 bge-reranker-v2-m3）
    std::string tokenizer;     // SentencePiece 路径；缺省为模型同目录 sentencepiece.bpe.model
    int max_length = 512;      // 句对最大长度（token）
    int batch = 32;
    int intra_op_threads = 0;
    int inter_op_threads = 0;
};

// 创建重排器；model 非 "onnx:" 前缀或加载失败时返回 nullptr 并写 error（需 BOJI_WITH_ONNX）。
std::unique_ptr<Reranker> MakeReranker(const RerankConfig& cfg, std::string* error);

}  // namespace boji
