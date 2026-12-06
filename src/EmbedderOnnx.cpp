// ONNX Runtime 嵌入实现（bge-m3 首选，multilingual-e5 兜底）。
//
// 依赖（仅 BOJI_WITH_ONNX 时编译与链接）：
//   * onnxruntime（vcpkg）
//   * sentencepiece（vcpkg，bge-m3/e5 均为 XLM-R 的 SentencePiece 分词器）
//
// 模型导出建议：用 optimum-cli 或 sentence-transformers 导出为 ONNX，
// 输出为 [batch, dim]（已池化）；也兼容 [batch, seq, dim]（此处做 mask 平均池化）。
//
// 实现要点：
//   * 一个 EmbedderOnnx 实例被多个 worker 共享；Ort::Session::Run 允许并发，
//     但每次 Run 会各自分配激活内存，4 worker 的峰值内存约为单次的数倍；
//   * 分词/批处理在调用线程内完成，没有全局批处理队列（测试阶段不做动态批）；
//   * 所有输出统一做 L2 归一化，保证下游点积=余弦；
//   * 输入按 tokenizer 的 max_length 截断，截断是“从右往左丢”，可能丢掉 </s>。
//   * 已知缺口：输入文本不做语言/编码校验；空串会得到 <s></s> 的嵌入。
#include "boji/Embedder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(BOJI_WITH_ONNX)
#include <onnxruntime_cxx_api.h>
#endif

namespace boji {
namespace fs = std::filesystem;

#if defined(BOJI_WITH_ONNX)
namespace {

// ---- ONNX 嵌入实现 ----
class EmbedderOnnx final : public Embedder {
public:
    EmbedderOnnx(const EmbedConfig& cfg, const std::string& model_path,
                 const std::string& tokenizer_path)
        : max_length_(cfg.max_length > 0 ? cfg.max_length : 512),
          batch_size_(cfg.batch > 0 ? std::min(cfg.batch, 256) : 32),
          query_prefix_(cfg.query_prefix),
          passage_prefix_(cfg.passage_prefix),
          pooling_(cfg.pooling.empty() ? "cls" : cfg.pooling),
          env_(ORT_LOGGING_LEVEL_WARNING, "boji") {
        tokenizer_ = MakeSentencePieceTokenizer(tokenizer_path, nullptr);
        if (!tokenizer_) throw std::runtime_error("加载分词器失败: " + tokenizer_path);
        // 部分 SentencePiece 模型未定义 pad_id；回退到 0（<unk>/<s>），避免越界。
        pad_id_ = tokenizer_->pad_id();
        if (pad_id_ < 0) pad_id_ = 0;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(cfg.intra_op_threads > 0 ? cfg.intra_op_threads : 1);
        opts.SetInterOpNumThreads(cfg.inter_op_threads > 0 ? cfg.inter_op_threads : 1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);

        // 记录输入名（input_ids / attention_mask / token_type_ids）。
        Ort::AllocatorWithDefaultOptions allocator;
        const std::size_t n_in = session_->GetInputCount();
        for (std::size_t i = 0; i < n_in; ++i) {
            input_names_.push_back(session_->GetInputNameAllocated(i, allocator).get());
            const std::string& nm = input_names_.back();
            if (nm != "input_ids" && nm != "attention_mask" && nm != "token_type_ids" &&
                nm != "token_type_id") {
                throw std::runtime_error("不支持的模型输入: " + nm);
            }
        }
        // 记录输出名，并按名称选择「句向量」输出（bge-m3-onnx 的 dense_vecs）。
        const std::size_t n_out = session_->GetOutputCount();
        for (std::size_t i = 0; i < n_out; ++i) {
            output_names_.push_back(session_->GetOutputNameAllocated(i, allocator).get());
        }
        out_idx_ = 0;
        for (std::size_t i = 0; i < output_names_.size(); ++i) {
            const std::string& n = output_names_[i];
            if (n == "dense_vecs" || n == "sentence_embedding" || n == "embeddings" ||
                n == "last_hidden_state") {
                out_idx_ = i;
                break;
            }
        }
        // 从输出形状推断维度：[batch, dim] 或 [batch, seq, dim]。
        const auto shape =
            session_->GetOutputTypeInfo(out_idx_).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.empty()) throw std::runtime_error("无法推断模型输出维度");
        dim_ = static_cast<int>(shape.back());
        output_rank_ = static_cast<int>(shape.size());

        name_ = "onnx:" + model_path;
    }

    int dim() const override { return dim_; }
    std::string_view name() const override { return name_; }

    // 注意：Embed 使用 passage_prefix，EmbedQuery 使用 query_prefix。
    // 建库与查询必须使用同一套前缀/池化参数，否则向量空间不一致（kb_version 会变）。

    void Embed(const std::vector<std::string_view>& texts, std::vector<float>& out) const override {
        EmbedInternal(texts, passage_prefix_, out);
    }

    void EmbedQuery(std::string_view text, std::vector<float>& out) const override {
        const std::vector<std::string_view> one{text};
        EmbedInternal(one, query_prefix_, out);
    }

private:
    void EmbedInternal(const std::vector<std::string_view>& texts, const std::string& prefix,
                       std::vector<float>& out) const {
        const std::size_t n = texts.size();
        if (n == 0) {
            out.clear();
            return;
        }
        out.assign(n * static_cast<std::size_t>(dim_), 0.0f);
        // 固定批处理：避免一次把整个语料塞进一个 ONNX 张量。
        for (std::size_t start = 0; start < n; start += static_cast<std::size_t>(batch_size_)) {
            const std::size_t b = std::min(static_cast<std::size_t>(batch_size_), n - start);
            EmbedRange(texts, start, b, prefix, out);
        }
    }

    // 处理 texts[start, start+batch) 这一批，结果写到 out 的对应行。
    void EmbedRange(const std::vector<std::string_view>& texts, std::size_t start,
                    std::size_t batch, const std::string& prefix,
                    std::vector<float>& out) const {
        // 1) 分词，求最大长度（截断到 max_length）。
        //    这里对整批取 max_len，而不是逐条 padding 到各自长度：
        //    同一批内所有文本共享一个 [batch, max_len] 张量，实现简单，
        //    但一条长文本会把整批的序列长度拉长（浪费算力）。
        std::vector<std::vector<int32_t>> ids(batch);
        std::size_t max_len = 0;
        for (std::size_t i = 0; i < batch; ++i) {
            const std::string t = prefix.empty() ? std::string(texts[start + i])
                                                 : prefix + std::string(texts[start + i]);
            ids[i] = tokenizer_->Encode(t);
            max_len = std::max(max_len, ids[i].size());
        }
        max_len = std::min<std::size_t>(max_len, static_cast<std::size_t>(max_length_));
        if (max_len == 0) max_len = 1;

        // 2) 构造 input_ids 与 attention_mask（batch * max_len，pad_id 填充）。
        const int32_t pad = pad_id_;
        std::vector<int64_t> input_ids(batch * max_len, pad);
        std::vector<int64_t> attention_mask(batch * max_len, 0);
        for (std::size_t i = 0; i < batch; ++i) {
            const std::size_t len = std::min(ids[i].size(), max_len);
            for (std::size_t j = 0; j < len; ++j) {
                input_ids[i * max_len + j] = ids[i][j];
                attention_mask[i * max_len + j] = 1;
            }
        }

        // 3) 按输入名顺序构造输入张量（兼容 token_type_ids）。
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::vector<int64_t> shape = {static_cast<int64_t>(batch),
                                            static_cast<int64_t>(max_len)};
        std::vector<int64_t> token_type_ids(batch * max_len, 0);
        std::vector<Ort::Value> inputs;
        std::vector<const char*> input_name_ptrs;
        inputs.reserve(input_names_.size());
        for (const std::string& nm : input_names_) {
            if (nm == "attention_mask") {
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    mem, attention_mask.data(), attention_mask.size(), shape.data(), shape.size()));
            } else if (nm == "token_type_ids" || nm == "token_type_id") {
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    mem, token_type_ids.data(), token_type_ids.size(), shape.data(), shape.size()));
            } else {
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                    mem, input_ids.data(), input_ids.size(), shape.data(), shape.size()));
            }
            input_name_ptrs.push_back(nm.c_str());
        }

        // 4) 推理（只取句向量输出）。
        const char* output_name_ptr = output_names_[out_idx_].c_str();
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_name_ptrs.data(),
                                     inputs.data(), inputs.size(), &output_name_ptr, 1);
        auto& out_val = outputs[0];
        const float* data = out_val.GetTensorMutableData<float>();
        const auto out_shape = out_val.GetTensorTypeAndShapeInfo().GetShape();
        float* dst = out.data() + start * static_cast<std::size_t>(dim_);

        // 5) 取输出（按池化方式处理 [batch, seq, dim]）。
        if (out_shape.size() == 1) {
            // 单条 [dim] 输出。
            if (batch != 1) throw std::runtime_error("rank-1 输出只支持 batch=1");
            std::memcpy(dst, data, static_cast<std::size_t>(dim_) * sizeof(float));
        } else if (out_shape.size() == 2) {
            if (static_cast<std::size_t>(out_shape[0]) != batch ||
                static_cast<std::size_t>(out_shape[1]) != static_cast<std::size_t>(dim_)) {
                throw std::runtime_error("模型输出形状与 batch/dim 不一致");
            }
            std::memcpy(dst, data, batch * static_cast<std::size_t>(dim_) * sizeof(float));
        } else if (out_shape.size() == 3) {
            if (static_cast<std::size_t>(out_shape[0]) != batch) {
                throw std::runtime_error("模型输出 batch 维度不一致");
            }
            const std::size_t seq = static_cast<std::size_t>(out_shape[1]);
            const std::size_t d = static_cast<std::size_t>(out_shape[2]);
            // 防御：模型导出维度必须与构造时推断的 dim_ 一致，否则下面的
            // memcpy 会越界写 out（dst 每行只有 dim_ 个 float）。
            if (d != static_cast<std::size_t>(dim_)) {
                throw std::runtime_error("模型输出最后一维与推断 dim 不一致");
            }
            if (pooling_ == "mean") {
                // 按 mask 平均池化。
                for (std::size_t i = 0; i < batch; ++i) {
                    float* row = dst + i * static_cast<std::size_t>(dim_);
                    std::size_t cnt = 0;
                    for (std::size_t j = 0; j < seq; ++j) {
                        if (attention_mask[i * max_len + j]) {
                            for (std::size_t k = 0; k < d; ++k) {
                                row[k] += data[(i * seq + j) * d + k];
                            }
                            ++cnt;
                        }
                    }
                    if (cnt == 0) cnt = 1;
                    for (std::size_t k = 0; k < d; ++k) row[k] /= static_cast<float>(cnt);
                }
            } else {
                // CLS pooling：取首 token（<s> / [CLS]）的隐状态（bge-m3 用此）。
                for (std::size_t i = 0; i < batch; ++i) {
                    const float* src = data + (i * seq) * d;
                    std::memcpy(dst + i * static_cast<std::size_t>(dim_), src, d * sizeof(float));
                }
            }
        } else {
            throw std::runtime_error("不支持的模型输出维度");
        }

        // 6) L2 归一化（使点积 == 余弦）。
        //    如果模型输出已经是归一化的（如 aapot/bge-m3-onnx 的 dense_vecs），
        //    这里再归一化一次是幂等的，不会改变方向。
        for (std::size_t i = 0; i < batch; ++i) {
            float* row = dst + i * static_cast<std::size_t>(dim_);
            float norm = 0.0f;
            for (int k = 0; k < dim_; ++k) norm += row[k] * row[k];
            norm = std::sqrt(norm);
            if (norm > 0.0f) {
                for (int k = 0; k < dim_; ++k) row[k] /= norm;
            }
        }
    }

    std::string name_;
    int dim_ = 0;
    int output_rank_ = 0;
    int max_length_ = 512;
    int batch_size_ = 32;
    int pad_id_ = 0;
    std::string query_prefix_;
    std::string passage_prefix_;
    std::string pooling_;

    mutable Ort::Env env_;
    mutable std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::size_t out_idx_ = 0;
};

}  // namespace

std::unique_ptr<Embedder> MakeOnnxEmbedder(const EmbedConfig& cfg, std::string* error) {
    try {
        const std::string model_path = cfg.model.substr(5);  // 去掉 "onnx:" 前缀
        std::string tokenizer_path = cfg.tokenizer;
        if (tokenizer_path.empty()) {
            tokenizer_path =
                (fs::path(model_path).parent_path() / "sentencepiece.bpe.model").string();
        }
        return std::make_unique<EmbedderOnnx>(cfg, model_path, tokenizer_path);
    } catch (const std::exception& e) {
        if (error) *error = std::string("加载 ONNX 模型失败: ") + e.what();
        return nullptr;
    }
}

#else  // BOJI_WITH_ONNX

std::unique_ptr<Embedder> MakeOnnxEmbedder(const EmbedConfig& cfg, std::string* error) {
    (void)cfg;
    if (error) *error = "未启用 ONNX Runtime（编译时需开启 BOJI_WITH_ONNX）";
    return nullptr;
}

#endif  // BOJI_WITH_ONNX

}  // namespace boji
