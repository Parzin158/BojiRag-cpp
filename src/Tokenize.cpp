// ===========================================================================
// Tokenize.cpp — 轻量分词（hash 嵌入 / BM25 / 去冗余）
// ===========================================================================
//
// 两套输出刻意不同：
//   * Tokenize：ASCII 词 + CJK unigram + 相邻 bigram，用于 hash 嵌入和
//     Jaccard 去冗余，召回更宽松；
//   * TokenizeForFts：CJK 只输出相邻 bigram（单字 run 保留单字），ASCII 按词，
//     索引与查询必须使用同一函数，否则 BM25 命中会漂移。
// 返回的 string_view 指向输入缓冲区，调用方需保证文本生命周期。
#include "boji/Tokenize.h"

#include <cctype>
#include <string>
#include <utility>

#include <utf8proc.h>

namespace boji {
namespace {

// ===========================================================================
// 轻量分词 / 哈希
// ===========================================================================
//
// 本文件有三套“分词”用途，务必区分：
//   Tokenize          —— hash 嵌入 + 去冗余 Jaccard：CJK 单字 + 相邻 bigram；
//   TokenizeForFts    —— FTS5 索引/查询：CJK 只输出相邻 bigram（单字 run 例外）；
//   CountApproxTokens —— 分块预算：ASCII 词=1、CJK 字=1。
//
// 三者都只识别 ASCII 与 CJK。其他多字节文字（俄文、阿拉伯文、带重音的
// 拉丁字母）会被丢弃或计为 0 token。这是当前实现最大的国际化缺口：
//   * TokenizeForFts 会直接跳过非 CJK 的多字节字符 → 这些文字无法被 BM25 召回；
//   * CountApproxTokens 对非 CJK 文本返回 0 → 分块器会把整篇当成 ≤target，
//     只产出一个巨大 chunk（再被模型截断）。
// 若目标语料包含非中英文本，必须在扩展 IsCjk 的同时补上通用的 Unicode 分词。
// ===========================================================================

// 判断码点是否为 CJK（中日韩统一表意文字、扩展 A、兼容表意文字、
// 日文假名、谚文音节）。
//
// 注意：不包含 CJK 扩展 B+（U+20000 起）、全角字母/数字、中文标点；
// 这些字符会被当作“非 CJK 多字节字符”跳过。
inline bool IsCjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||   // CJK 统一表意文字
           (cp >= 0x3400 && cp <= 0x4DBF) ||   // 扩展 A
           (cp >= 0x20000 && cp <= 0x2FA1F) || // 扩展 B~F / 兼容补充
           (cp >= 0xF900 && cp <= 0xFAFF) ||   // 兼容表意文字
           (cp >= 0x3040 && cp <= 0x30FF) ||   // 平假名 + 片假名
           (cp >= 0xAC00 && cp <= 0xD7AF);     // 谚文音节
}

// 是否为“词字符”：字母、数字、组合标记。
// 用 utf8proc 的 Unicode 类别，避免自己维护巨大的区间表。
// 注意：CJK 由 IsCjk 单独处理；这里主要覆盖拉丁/希腊/西里尔/阿拉伯等。
inline bool IsUnicodeWord(uint32_t cp) {
    if (cp < 0x80) return std::isalnum(static_cast<int>(cp)) != 0;
    switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO:
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_MC:
        case UTF8PROC_CATEGORY_ME:
            return true;
        default:
            return false;
    }
}

// 从 *i 处解码一个 UTF-8 码点，并把 *i 前进到码点之后。
// 对非法字节做宽容处理：按单字节返回，保证不会越界。
uint32_t DecodeUtf8(std::string_view s, std::size_t& i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {            // ASCII，单字节
        ++i;
        return c;
    }
    if ((c >> 5) == 0x6 && i + 1 < s.size()) {  // 2 字节
        uint32_t cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
        i += 2;
        return cp;
    }
    if ((c >> 4) == 0xE && i + 2 < s.size()) {  // 3 字节
        uint32_t cp = ((c & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        i += 3;
        return cp;
    }
    if ((c >> 3) == 0x1E && i + 3 < s.size()) {  // 4 字节
        uint32_t cp = ((c & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
        i += 4;
        return cp;
    }
    ++i;
    return c;  // 非法字节，当作单字节 token
}

}  // namespace

// 通用轻量分词（hash 嵌入 / 去冗余用）。
//
// 规则：
//   * ASCII 连续字母/数字 = 一个 token；
//   * 每个 CJK 字符 = 一个 unigram token；
//   * 相邻两个 CJK 字符 = 一个 bigram token（额外增加上下文信息）；
//   * 其余字符（标点、空白、非 CJK 多字节）跳过。
//
// 输出是 string_view，指向输入 text；调用方必须保证 text 的生命周期。
// 复杂度 O(n)，不分配 token 字符串（只 push 视图）。
void Tokenize(std::string_view text, std::vector<std::string_view>& out) {
    const std::size_t n = text.size();
    std::size_t i = 0;
    std::size_t word_begin = std::string_view::npos;
    std::size_t prev_cjk_begin = std::string_view::npos;
    std::size_t prev_cjk_end = std::string_view::npos;

    auto flush_word = [&](std::size_t end) {
        if (word_begin != std::string_view::npos && end > word_begin) {
            out.push_back(text.substr(word_begin, end - word_begin));
        }
        word_begin = std::string_view::npos;
    };

    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (std::isalnum(c)) {
                if (word_begin == std::string_view::npos) word_begin = i;
                prev_cjk_begin = prev_cjk_end = std::string_view::npos;
                ++i;
            } else {
                flush_word(i);
                prev_cjk_begin = prev_cjk_end = std::string_view::npos;
                ++i;
            }
            continue;
        }

        const std::size_t begin = i;
        const uint32_t cp = DecodeUtf8(text, i);
        if (IsCjk(cp)) {
            // CJK 保持 unigram + 相邻 bigram（hash 嵌入/去冗余用）。
            flush_word(begin);
            out.push_back(text.substr(begin, i - begin));
            if (prev_cjk_end == begin) {
                out.push_back(text.substr(prev_cjk_begin, i - prev_cjk_begin));
            }
            prev_cjk_begin = begin;
            prev_cjk_end = i;
        } else if (IsUnicodeWord(cp)) {
            // 非 CJK 的字母/数字/组合标记：连续 run 作为一个词。
            if (word_begin == std::string_view::npos) word_begin = begin;
            prev_cjk_begin = prev_cjk_end = std::string_view::npos;
        } else {
            flush_word(begin);
            prev_cjk_begin = prev_cjk_end = std::string_view::npos;
        }
    }
    flush_word(n);
}

void TokenizeForFts(std::string_view text, std::vector<std::string_view>& out) {
    const std::size_t n = text.size();
    std::size_t i = 0;
    std::size_t word_begin = std::string_view::npos;

    auto flush_word = [&](std::size_t end) {
        if (word_begin != std::string_view::npos && end > word_begin) {
            out.push_back(text.substr(word_begin, end - word_begin));
        }
        word_begin = std::string_view::npos;
    };

    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (std::isalnum(c)) {
                if (word_begin == std::string_view::npos) word_begin = i;
            } else {
                flush_word(i);
            }
            ++i;
            continue;
        }

        const std::size_t begin = i;
        const uint32_t cp = DecodeUtf8(text, i);
        if (IsCjk(cp)) {
            flush_word(begin);
            // CJK run：输出相邻两字 bigram；单字 run 输出该字。
            // 注意：这里不输出 unigram（按当前决策，避免索引膨胀）。
            std::vector<std::pair<std::size_t, std::size_t>> chars;
            chars.emplace_back(begin, i);
            while (i < n) {
                const std::size_t b = i;
                const uint32_t next = DecodeUtf8(text, i);
                if (!IsCjk(next)) {
                    i = b;
                    break;
                }
                chars.emplace_back(b, i);
            }
            if (chars.size() == 1) {
                out.push_back(text.substr(chars[0].first, chars[0].second - chars[0].first));
            } else {
                for (std::size_t k = 0; k + 1 < chars.size(); ++k) {
                    out.push_back(text.substr(chars[k].first,
                                              chars[k + 1].second - chars[k].first));
                }
            }
        } else if (IsUnicodeWord(cp)) {
            // 非 CJK 字母/数字/组合标记：连续 run 作为一个词，交给 unicode61
            // 做大小写折叠。索引与查询都走同一分支，保证一致。
            if (word_begin == std::string_view::npos) word_begin = begin;
        } else {
            flush_word(begin);
        }
    }
    flush_word(n);
}

uint64_t HashToken(std::string_view tok) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a 初始偏移基
    for (char ch : tok) {
        unsigned char c = static_cast<unsigned char>(ch);
        // 转小写，使 BM25 与 hash 嵌入对大小写不敏感。
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        h ^= c;
        h *= 1099511628211ull;  // FNV-1a 质数
    }
    return h;
}

// 近似 token 计数，用于分块预算。
//
// 这只是“成本模型”，不是模型 tokenizer：
//   * 英文 1 个词 ≈ 1 token，但 bge-m3 的 subword 往往更多（1.3~2×）；
//   * 中文 1 个字 ≈ 1 token，bge-m3 可能 1~2 字/token；
//   * 非 CJK 多字节文字完全不计数（见文件头）。
// 因此 target_tokens=256 的真实模型长度可能偏离，需要按语料实测校准。
std::size_t CountApproxTokens(std::string_view text) {
    std::size_t count = 0;
    std::size_t i = 0;
    const std::size_t n = text.size();
    bool in_word = false;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (std::isalnum(c)) {
                if (!in_word) {
                    ++count;
                    in_word = true;
                }
            } else {
                in_word = false;
            }
            ++i;
            continue;
        }
        const uint32_t cp = DecodeUtf8(text, i);
        if (IsCjk(cp)) {
            ++count;
            in_word = false;
        } else if (IsUnicodeWord(cp)) {
            if (!in_word) {
                ++count;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    return count;
}

std::string FtsTokenString(std::string_view text) {
    std::vector<std::string_view> tokens;
    TokenizeForFts(text, tokens);
    std::string out;
    out.reserve(text.size() + tokens.size());
    for (const std::string_view t : tokens) {
        if (!out.empty()) out += ' ';
        out.append(t.data(), t.size());
    }
    return out;
}

}  // namespace boji
