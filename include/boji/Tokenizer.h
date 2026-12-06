// 分词器抽象：供嵌入器（Encode）与重排器（EncodePair）共用。
//
// 注意：SentencePieceProcessor 只在构造时 Load 一次；此后 Encode/EncodePair
// 被视为只读并发调用。若更换为不保证线程安全的 tokenizer，需要在实现内加锁。
// 调用方负责按 max_length 截断（本层不做截断）。
// SentencePiece 实现见 SentencePieceTokenizer.cpp（BOJI_WITH_ONNX）。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace boji {

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual std::string_view name() const = 0;
    // 编码单段文本。
    virtual std::vector<int32_t> Encode(std::string_view text) const = 0;
    // 编码一个句对（cross-encoder 用），如 XLM-R 的 "<s> a </s></s> b </s>"。
    virtual std::vector<int32_t> EncodePair(std::string_view a, std::string_view b) const = 0;
    virtual int32_t pad_id() const = 0;
};

// SentencePiece 分词器（BOJI_WITH_ONNX 时实现；否则返回 nullptr + error）。
std::unique_ptr<Tokenizer> MakeSentencePieceTokenizer(const std::string& path, std::string* error);

}  // namespace boji
