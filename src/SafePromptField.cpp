// ===========================================================================
// SafePromptField.cpp — 把不可信文本清洗成可放入 prompt 的单行字段
// ===========================================================================
//
// 规则：保留可读 Unicode；控制字符/换行折叠为空格；任意 '[' 转义为 '\['，
// 防止外部文档伪造 [TASK]/[GRADE_PLAN] 等段落标记；最后按码点截断。
// 仅用于“元数据/短字段”，完整检索正文由调用方按上下文预算处理。
#include "boji/SafePromptField.h"

#include <cstdint>

#include <utf8proc.h>

namespace boji {
namespace {

// 返回前 max_chars 个 UTF-8 码点的字节长度，不切半个字符。
std::size_t PrefixBytes(std::string_view s, std::size_t max_chars) {
    std::size_t chars = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            if (chars == max_chars) return i;
            ++chars;
        }
    }
    return s.size();
}

bool IsLineSeparator(std::int32_t cp) {
    return cp == 0x2028 || cp == 0x2029;
}

}  // namespace

std::string SafePromptField(std::string_view text, std::size_t max_chars) {
    if (text.empty() || max_chars == 0) return {};

    std::string out;
    out.reserve(text.size());
    bool last_space = false;
    const auto* data = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
    std::size_t pos = 0;
    while (pos < text.size()) {
        utf8proc_int32_t cp = 0;
        const utf8proc_ssize_t n = utf8proc_iterate(
            data + pos, static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
        if (n <= 0) {
            // 非法 UTF-8：丢弃该字节，避免把非法序列继续带进 prompt。
            ++pos;
            continue;
        }

        if (cp == '\r' || cp == '\n' || cp == '\t' || IsLineSeparator(cp)) {
            if (!last_space && !out.empty()) {
                out.push_back(' ');
                last_space = true;
            }
        } else {
            const utf8proc_category_t cat = utf8proc_category(cp);
            const bool control = cp < 0x20 || cp == 0x7F ||
                                 cat == UTF8PROC_CATEGORY_CC ||
                                 cat == UTF8PROC_CATEGORY_CF;
            if (!control) {
                if (cp == '[') {
                    out += "\\[";  // 防止伪造 [TASK]/[GRADE_PLAN] 等段落标记
                    last_space = false;
                } else {
                    out.append(reinterpret_cast<const char*>(data + pos),
                               static_cast<std::size_t>(n));
                    last_space = false;
                }
            }
        }
        pos += static_cast<std::size_t>(n);
    }

    // 去掉首尾空格。
    std::size_t begin = 0;
    std::size_t end = out.size();
    while (begin < end && out[begin] == ' ') ++begin;
    while (end > begin && out[end - 1] == ' ') --end;
    out = out.substr(begin, end - begin);

    // 按 Unicode 码点截断，超长时保留省略号。
    if (PrefixBytes(out, max_chars) < out.size()) {
        const std::size_t keep = max_chars > 1 ? max_chars - 1 : 0;
        out = out.substr(0, PrefixBytes(out, keep)) + "…";
    }
    return out;
}

}  // namespace boji
