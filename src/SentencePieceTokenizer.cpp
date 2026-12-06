// SentencePiece 分词器实现（BOJI_WITH_ONNX）。嵌入器与重排器共用。
//
// 设计假设与风险：
//   * 一个 tokenizer 实例在构造后只做 Encode/EncodePair，理论上是只读并发；
//     但 SentencePieceProcessor 并非官方承诺线程安全，若出现并发异常，
//     需要在 Encode/EncodePair 外层加锁（会降低吞吐）。
//   * Encode 手动补 <s>/</s>，假设模型本身没有 add_bos/add_eos；
//     若换成自动加特殊 token 的模型，会出现重复 <s>。
//   * 本层不做截断：调用方负责按 max_length 截断（目前是直接截掉尾部）。
//   * pad_id 可能为 -1（模型没有 pad）；调用方应拒绝这种模型，否则
//     ONNX embedding lookup 会越界。
#include "boji/Tokenizer.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(BOJI_WITH_ONNX)
#include <sentencepiece_processor.h>
#endif

namespace boji {

#if defined(BOJI_WITH_ONNX)
namespace {

class SentencePieceTokenizer final : public Tokenizer {
public:
    explicit SentencePieceTokenizer(const std::string& path) {
        if (!sp_.Load(path).ok()) throw std::runtime_error("加载 SentencePiece 模型失败: " + path);
    }

    std::string_view name() const override { return "sentencepiece"; }

    // XLM-R/bge 的 pad_id 通常是 1；返回 -1 表示模型没有定义 pad。
    int32_t pad_id() const override { return static_cast<int32_t>(sp_.pad_id()); }

    std::vector<int32_t> Encode(std::string_view text) const override {
        std::vector<int> ids;
        if (!sp_.Encode(std::string(text), &ids).ok()) throw std::runtime_error("分词失败");
        const int bos = sp_.bos_id();
        const int eos = sp_.eos_id();
        // 精确复现 XLM-R 的 "<s> ... </s>"：确保首尾各一次（不重复添加）。
        // 注意：如果 ids 已经以 bos 开头/以 eos 结尾（模型 autoconfig 已加），
        // 这里不会重复；反之会补齐。截断发生在本函数之后，因此可能丢掉末尾 </s>。
        std::vector<int32_t> out;
        out.reserve(ids.size() + 2);
        if (bos >= 0 && (ids.empty() || ids.front() != bos)) out.push_back(bos);
        for (int x : ids) out.push_back(x);
        if (eos >= 0 && (out.empty() || out.back() != eos)) out.push_back(eos);
        return out;
    }

    // XLM-R 句对格式：<s> a </s></s> b </s>（bge 系列 cross-encoder 适用）。
    // 先剥掉两段各自可能带的 bos/eos，再按模板重新拼，避免出现
    // "<s> <s> ..." 或 "... </s> </s> </s>" 这类重复特殊 token。
    std::vector<int32_t> EncodePair(std::string_view a, std::string_view b) const override {
        std::vector<int> ia, ib;
        if (!sp_.Encode(std::string(a), &ia).ok() || !sp_.Encode(std::string(b), &ib).ok()) {
            throw std::runtime_error("句对分词失败");
        }
        const int bos = sp_.bos_id();
        const int eos = sp_.eos_id();
        const auto strip = [](std::vector<int>& v, int bos_id, int eos_id) {
            if (!v.empty() && v.front() == bos_id) v.erase(v.begin());
            if (!v.empty() && v.back() == eos_id) v.pop_back();
        };
        strip(ia, bos, eos);
        strip(ib, bos, eos);

        std::vector<int32_t> out;
        out.reserve(ia.size() + ib.size() + 4);
        if (bos >= 0) out.push_back(bos);
        for (int x : ia) out.push_back(x);
        if (eos >= 0) {
            out.push_back(eos);
            out.push_back(eos);
        }
        for (int x : ib) out.push_back(x);
        if (eos >= 0) out.push_back(eos);
        return out;
    }

private:
    sentencepiece::SentencePieceProcessor sp_;
};

}  // namespace
#endif  // BOJI_WITH_ONNX

std::unique_ptr<Tokenizer> MakeSentencePieceTokenizer(const std::string& path, std::string* error) {
#if defined(BOJI_WITH_ONNX)
    try {
        return std::make_unique<SentencePieceTokenizer>(path);
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
#else
    (void)path;
    if (error) *error = "未启用 ONNX Runtime（编译时需开启 BOJI_WITH_ONNX）";
    return nullptr;
#endif
}

}  // namespace boji
