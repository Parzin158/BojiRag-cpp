// ONNX cross-encoder 重排实现（如 bge-reranker-v2-m3）。
//
// 输入 query + 候选文本的句对，输出单个相关性 logit；按 logit 降序重排。
// 依赖 onnxruntime + sentencepiece（BOJI_WITH_ONNX）。
//
// 测试阶段默认关闭重排；启用后注意：
//   * 每个候选都要跑一次 cross-encoder，延迟是 embedding 的数倍；
//   * 输出假设为 [batch] / [batch,1] / [batch,2+]（取第一个 logit）；
//     如果换成二分类 softmax 模型，需要改成取正类概率/差值；
//   * 句对会被截断到 max_length：截断可能丢掉分隔符 </s></s> 或答案尾部。
#include "boji/Reranker.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "boji/Tokenizer.h"

#if defined(BOJI_WITH_ONNX)
#include <onnxruntime_cxx_api.h>
#endif

namespace boji {
namespace fs = std::filesystem;

#if defined(BOJI_WITH_ONNX)
namespace {

class RerankerOnnx final : public Reranker {
public:
    RerankerOnnx(const RerankConfig& cfg, const std::string& model_path,
                 const std::string& tokenizer_path)
        : max_length_(cfg.max_length > 0 ? cfg.max_length : 512),
          batch_(cfg.batch > 0 ? cfg.batch : 32),
          env_(ORT_LOGGING_LEVEL_WARNING, "boji-rerank") {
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

        Ort::AllocatorWithDefaultOptions allocator;
        const std::size_t n_in = session_->GetInputCount();
        for (std::size_t i = 0; i < n_in; ++i) {
            input_names_.push_back(session_->GetInputNameAllocated(i, allocator).get());
            const std::string& nm = input_names_.back();
            if (nm != "input_ids" && nm != "attention_mask" && nm != "token_type_ids" &&
                nm != "token_type_id") {
                throw std::runtime_error("不支持的重排模型输入: " + nm);
            }
        }
        output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
        name_ = "onnx:" + model_path;
    }

    std::string_view name() const override { return name_; }

    std::vector<Hit> Rerank(std::string_view query, const std::vector<Hit>& candidates,
                            int top_k) const override {
        if (candidates.empty() || top_k <= 0) return {};

        // 1) 构造句对 id（1022 版不做父块回填，直接使用命中块文本）。
        //    EncodePair 输出 "<s> query </s></s> passage </s>"（XLM-R 格式）。
        std::vector<std::vector<int32_t>> seqs(candidates.size());
        std::size_t max_len = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const std::string_view passage = candidates[i].text;
            seqs[i] = tokenizer_->EncodePair(query, passage);
            max_len = std::max(max_len, seqs[i].size());
        }
        max_len = std::min<std::size_t>(max_len, static_cast<std::size_t>(max_length_));
        if (max_len == 0) max_len = 1;
        const int32_t pad = pad_id_;

        // 2) 分批推理。
        std::vector<float> scores(candidates.size(), 0.0f);
        for (std::size_t start = 0; start < candidates.size(); start += batch_) {
            const std::size_t b = std::min<std::size_t>(batch_, candidates.size() - start);
            std::vector<int64_t> input_ids(b * max_len, pad);
            std::vector<int64_t> attention_mask(b * max_len, 0);
            std::vector<int64_t> token_type_ids(b * max_len, 0);
            for (std::size_t i = 0; i < b; ++i) {
                const std::size_t len = std::min(seqs[start + i].size(), max_len);
                for (std::size_t j = 0; j < len; ++j) {
                    input_ids[i * max_len + j] = seqs[start + i][j];
                    attention_mask[i * max_len + j] = 1;
                }
            }

            Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            const std::vector<int64_t> shape = {static_cast<int64_t>(b),
                                                static_cast<int64_t>(max_len)};
            std::vector<Ort::Value> inputs;
            std::vector<const char*> in_names;
            for (const std::string& nm : input_names_) {
                if (nm == "attention_mask") {
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                        mem, attention_mask.data(), attention_mask.size(), shape.data(),
                        shape.size()));
                } else if (nm == "token_type_ids" || nm == "token_type_id") {
                    // cross-encoder 的 token_type_ids 全 0（与 embedding 不同，
                    // 这里不能把 input_ids 当成 token_type_ids 传进去）。
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                        mem, token_type_ids.data(), token_type_ids.size(), shape.data(),
                        shape.size()));
                } else {
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                        mem, input_ids.data(), input_ids.size(), shape.data(), shape.size()));
                }
                in_names.push_back(nm.c_str());
            }
            const char* out_name = output_name_.c_str();
            auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(),
                                         inputs.size(), &out_name, 1);
            const float* data = outputs[0].GetTensorMutableData<float>();
            const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
            if (out_shape.empty() || static_cast<std::size_t>(out_shape[0]) != b) {
                throw std::runtime_error("重排模型输出 batch 维度不一致");
            }
            // 输出可能是 [b]、[b,1]、[b,2] 等；这里统一取每行第一个 logit。
            // 对 [b,2] 的二分类模型，第一个 logit 不一定是“相关”分数，
            // 换模型时需要按模型契约调整（见文件头说明）。
            const std::size_t labels =
                out_shape.size() >= 2 ? static_cast<std::size_t>(out_shape.back()) : 1;
            if (labels == 0) throw std::runtime_error("重排模型输出维度为 0");
            for (std::size_t i = 0; i < b; ++i) scores[start + i] = data[i * labels];
        }

        // 3) 按重排分降序返回 top_k。
        //    注意：重排只改变 Hit::score，不改变 vector_score/bm25_score；
        //    调用方如果要做“重排前后对比”，需要自己保存原始融合分。
        std::vector<Hit> reranked = candidates;
        for (std::size_t i = 0; i < reranked.size(); ++i) reranked[i].score = scores[i];
        std::sort(reranked.begin(), reranked.end(),
                  [](const Hit& a, const Hit& b) { return a.score > b.score; });
        if (static_cast<int>(reranked.size()) > top_k) reranked.resize(static_cast<std::size_t>(top_k));
        return reranked;
    }

private:
    std::string name_;
    int max_length_ = 512;
    int batch_ = 32;
    int pad_id_ = 0;
    mutable Ort::Env env_;
    mutable std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<std::string> input_names_;
    std::string output_name_;
};

}  // namespace
#endif  // BOJI_WITH_ONNX

std::unique_ptr<Reranker> MakeReranker(const RerankConfig& cfg, std::string* error) {
    if (cfg.model.rfind("onnx:", 0) != 0) {
        if (error) *error = "不支持的重排模型（需 onnx: 前缀）: " + cfg.model;
        return nullptr;
    }
#if defined(BOJI_WITH_ONNX)
    try {
        const std::string model_path = cfg.model.substr(5);  // 去掉 "onnx:"
        std::string tokenizer_path = cfg.tokenizer;
        if (tokenizer_path.empty()) {
            tokenizer_path =
                (fs::path(model_path).parent_path() / "sentencepiece.bpe.model").string();
        }
        return std::make_unique<RerankerOnnx>(cfg, model_path, tokenizer_path);
    } catch (const std::exception& e) {
        if (error) *error = std::string("加载重排模型失败: ") + e.what();
        return nullptr;
    }
#else
    if (error) *error = "未启用 ONNX Runtime（编译时需开启 BOJI_WITH_ONNX）";
    return nullptr;
#endif
}

}  // namespace boji
