// ===========================================================================
// Snippet.cpp — 生成围绕查询词的短摘要，用于 sources_json / UI
// ===========================================================================
//
// 只影响展示：不修改 Hit::text（完整 chunk）。窗口按 UTF-8 码点截断，
// 优先落在查询词附近；找不到查询词时回退到文本开头。长度默认 240 字。
#include "boji/Snippet.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "boji/DocumentParser.h"
#include "boji/Tokenize.h"

namespace boji {
namespace {

constexpr std::size_t kNoPos = std::numeric_limits<std::size_t>::max();

// UTF-8 码点计数（只数非 continuation byte）。
std::size_t Utf8CharCount(std::string_view s) {
    std::size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++n;
    }
    return n;
}

// 返回前 max_chars 个码点对应的字节长度；不会切半个字符。
std::size_t Utf8PrefixBytes(std::string_view s, std::size_t max_chars) {
    std::size_t chars = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            if (chars == max_chars) return i;
            ++chars;
        }
    }
    return s.size();
}

unsigned char LowerAscii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

// 按字节做 ASCII 大小写不敏感查找；CJK 字节原样比较。
std::size_t FindToken(std::string_view text, std::string_view token) {
    if (token.empty() || token.size() > text.size()) return kNoPos;
    for (std::size_t i = 0; i + token.size() <= text.size(); ++i) {
        bool ok = true;
        for (std::size_t j = 0; j < token.size(); ++j) {
            if (LowerAscii(static_cast<unsigned char>(text[i + j])) !=
                LowerAscii(static_cast<unsigned char>(token[j]))) {
                ok = false;
                break;
            }
        }
        if (ok) return i;
    }
    return kNoPos;
}

std::string HeadSnippet(std::string_view text, std::size_t max_chars) {
    if (max_chars == 0) return {};
    const std::size_t bytes = Utf8PrefixBytes(text, max_chars);
    if (bytes >= text.size()) return std::string(text);
    const std::size_t keep = max_chars > 1 ? max_chars - 1 : 0;
    return std::string(text.substr(0, Utf8PrefixBytes(text, keep))) + "…";
}

// 以 match_byte 为中心取窗口；确保总长度不超过 max_chars。
std::string WindowSnippet(std::string_view text, std::size_t match_byte,
                          std::size_t max_chars) {
    if (max_chars == 0) return {};
    const std::size_t total = Utf8CharCount(text);
    if (total <= max_chars) return std::string(text);

    const std::size_t match_char = Utf8CharCount(text.substr(0, match_byte));
    std::size_t body = max_chars;
    std::size_t start = 0;
    for (int iter = 0; iter < 2; ++iter) {
        start = match_char > body / 2 ? match_char - body / 2 : 0;
        if (start + body > total) start = total > body ? total - body : 0;
        const std::size_t end = start + body;
        const std::size_t extra = (start > 0 ? 1u : 0u) + (end < total ? 1u : 0u);
        if (extra == 0 || body + extra <= max_chars) break;
        body = max_chars > extra ? max_chars - extra : 1;
    }
    const std::size_t start_byte = Utf8PrefixBytes(text, start);
    const std::size_t end_byte = Utf8PrefixBytes(text, start + body);
    std::string out;
    if (start > 0) out += "…";
    out.append(text.substr(start_byte, end_byte - start_byte));
    if (end_byte < text.size()) out += "…";
    return out;
}

}  // namespace

std::string MakeSnippet(std::string_view text, std::string_view query,
                        std::size_t max_chars) {
    if (text.empty() || max_chars == 0) return {};
    // 1~2 字时窗口没有意义，直接走开头截断，避免两侧省略号超过预算。
    if (max_chars <= 2) return HeadSnippet(text, max_chars);
    if (query.empty()) return HeadSnippet(text, max_chars);

    std::string normalized_query(query);
    NormalizeChars(normalized_query);
    if (normalized_query.empty()) return HeadSnippet(text, max_chars);

    std::vector<std::string_view> tokens;
    TokenizeForFts(normalized_query, tokens);
    // 优先用更长的 token：避免英文查询里的 "the" 把窗口带偏。
    std::sort(tokens.begin(), tokens.end(), [](std::string_view a, std::string_view b) {
        return a.size() > b.size();
    });

    std::size_t best = kNoPos;
    for (std::string_view token : tokens) {
        if (token.size() < 2) continue;  // 单字节/单字符噪声太大，回退到开头
        const std::size_t pos = FindToken(text, token);
        if (pos != kNoPos) {
            best = pos;
            break;  // tokens 已按长度降序，取最长可匹配 token
        }
    }
    if (best == kNoPos) return HeadSnippet(text, max_chars);
    return WindowSnippet(text, best, max_chars);
}

}  // namespace boji
