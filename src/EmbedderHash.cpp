// ===========================================================================
// EmbedderHash.cpp — 零依赖的确定性词袋嵌入
// ===========================================================================
//
// 用于在没有 ONNX/模型的环境里跑通完整流水线（CLI、测试、CI）。它不是语义
// 模型：只按 token 哈希投影，检索质量仅用于验证流程与做基准对照。
// 输出契约与真实 Embedder 一致：行主序、每行 L2 归一化。
#include "boji/Embedder.h"

#include <cmath>
#include <string>
#include <vector>

#include "boji/Tokenize.h"

namespace boji {
namespace {

// 确定性的词袋（bag-of-tokens）嵌入。语义上并不强，但它让整条流水线
// 在零模型依赖下即可运行与测试，并且走的是与真实实现完全相同的 Embedder
// 契约。每个 token 用两个哈希函数投影，以降低碰撞噪声；每一行都做 L2
// 归一化，使点积等于余弦相似度。
//
// 它只会被用来做流程验证与基准对照，正式检索质量依赖真实嵌入模型。
class HashEmbedder final : public Embedder {
public:
    explicit HashEmbedder(EmbedConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.dim <= 0) cfg_.dim = 256;
    }

    int dim() const override { return cfg_.dim; }
    std::string_view name() const override { return "hash"; }

    void Embed(const std::vector<std::string_view>& texts, std::vector<float>& out) const override {
        const int d = cfg_.dim;
        out.assign(texts.size() * static_cast<std::size_t>(d), 0.0f);
        std::vector<std::string_view> tokens;
        for (std::size_t i = 0; i < texts.size(); ++i) {
            float* row = out.data() + i * static_cast<std::size_t>(d);
            tokens.clear();
            Tokenize(texts[i], tokens);
            for (const std::string_view tok : tokens) {
                // 两个独立哈希 → 两个桶，各带正负号累加，近似特征散列。
                const uint64_t h1 = HashToken(tok);
                const uint64_t h2 = h1 * 0x9E3779B97F4A7C15ull + 0x1234567u;
                const int i1 = static_cast<int>(h1 % static_cast<uint64_t>(d));
                const int i2 = static_cast<int>(h2 % static_cast<uint64_t>(d));
                row[i1] += (h1 >> 63) ? -1.0f : 1.0f;
                row[i2] += (h2 >> 63) ? -1.0f : 1.0f;
            }
            // L2 归一化。
            float norm = 0.0f;
            for (int k = 0; k < d; ++k) norm += row[k] * row[k];
            norm = std::sqrt(norm);
            if (norm > 0.0f) {
                for (int k = 0; k < d; ++k) row[k] /= norm;
            }
        }
    }

    void EmbedQuery(std::string_view text, std::vector<float>& out) const override {
        const std::vector<std::string_view> one{text};
        Embed(one, out);
    }

private:
    EmbedConfig cfg_;
};

}  // namespace

std::unique_ptr<Embedder> MakeEmbedder(const EmbedConfig& cfg, std::string* error) {
    // "onnx:<路径>" 路由到 ONNX 实现；"hash" 为零依赖占位。
    if (cfg.model.rfind("onnx:", 0) == 0) {
        return MakeOnnxEmbedder(cfg, error);
    }
    if (cfg.model != "hash") {
        if (error) *error = "不支持的嵌入模型（应为 hash 或 onnx:<路径>）: " + cfg.model;
        return nullptr;
    }
    return std::make_unique<HashEmbedder>(cfg);
}

}  // namespace boji
