// ===========================================================================
// TextEncoding.cpp — 文本编码探测与 UTF-8 转换
// ===========================================================================
//
// 顺序：BOM → 严格 UTF-8 校验 → uchardet 探测 → iconv 转换。
// 设计原则是“宁可报错，不可静默乱码”：无法确认编码时返回错误，让上层决定
// 跳过该文件还是人工处理。Windows 构建没有 iconv 时只保证 UTF-8/UTF-16。
#include "boji/TextEncoding.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <uchardet.h>

#if defined(BOJI_HAVE_ICONV)
#include <cerrno>
#include <iconv.h>
#endif

namespace boji {
namespace {

void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string Utf16ToUtf8(std::string_view bytes, bool little_endian) {
    std::string out;
    out.reserve(bytes.size());
    const std::size_t n = bytes.size() / 2;
    auto unit = [&](std::size_t i) -> uint16_t {
        const auto a = static_cast<unsigned char>(bytes[i * 2]);
        const auto b = static_cast<unsigned char>(bytes[i * 2 + 1]);
        return little_endian ? static_cast<uint16_t>(a | (b << 8))
                             : static_cast<uint16_t>((a << 8) | b);
    };
    for (std::size_t i = 0; i < n; ++i) {
        uint32_t u = unit(i);
        if (u >= 0xD800 && u <= 0xDBFF && i + 1 < n) {
            const uint32_t lo = unit(i + 1);
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                u = 0x10000u + ((u - 0xD800u) << 10) + (lo - 0xDC00u);
                ++i;
            }
        }
        if (u != 0) AppendUtf8(out, u);
    }
    return out;
}

#if defined(BOJI_HAVE_ICONV)
bool ConvertWithIconv(std::string_view bytes, const std::string& from,
                      std::string* out, std::string* error) {
    iconv_t cd = iconv_open("UTF-8", from.c_str());
    if (cd == reinterpret_cast<iconv_t>(-1)) {
        if (error) *error = "不支持的源编码: " + from;
        return false;
    }
    std::string result;
    result.reserve(bytes.size() * 2);
    char* in_ptr = const_cast<char*>(bytes.data());
    std::size_t in_left = bytes.size();
    char buf[8192];
    while (in_left > 0) {
        char* out_ptr = buf;
        std::size_t out_left = sizeof(buf);
        const std::size_t rc = iconv(cd, &in_ptr, &in_left, &out_ptr, &out_left);
        result.append(buf, sizeof(buf) - out_left);
        if (rc == static_cast<std::size_t>(-1)) {
            if (errno == E2BIG) continue;
            iconv_close(cd);
            if (error) *error = "编码转换失败: " + from + " -> UTF-8";
            return false;
        }
    }
    // flush shift state
    char* out_ptr = buf;
    std::size_t out_left = sizeof(buf);
    if (iconv(cd, nullptr, nullptr, &out_ptr, &out_left) != static_cast<std::size_t>(-1)) {
        result.append(buf, sizeof(buf) - out_left);
    }
    iconv_close(cd);
    if (!IsValidUtf8(result)) {
        if (error) *error = "转换结果不是合法 UTF-8（源编码 " + from + "）";
        return false;
    }
    *out = std::move(result);
    return true;
}
#endif

}  // namespace

bool IsValidUtf8(std::string_view text) {
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        int len = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (i + static_cast<std::size_t>(len) > n) return false;
        for (int k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(text[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
            (len == 4 && cp < 0x10000)) {
            return false;  // overlong
        }
        if (cp >= 0xD800 && cp <= 0xDFFF) return false;
        if (cp > 0x10FFFF) return false;
        i += static_cast<std::size_t>(len);
    }
    return true;
}

bool DecodeTextBytes(std::string_view bytes, std::string* out,
                     std::string* encoding, std::string* error) {
    if (!out) {
        if (error) *error = "DecodeTextBytes: out 为空";
        return false;
    }
    // 1) BOM
    if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xEF &&
        static_cast<unsigned char>(bytes[1]) == 0xBB &&
        static_cast<unsigned char>(bytes[2]) == 0xBF) {
        std::string body(bytes.substr(3));
        if (!IsValidUtf8(body)) {
            if (error) *error = "UTF-8 BOM 后内容非法";
            return false;
        }
        *out = std::move(body);
        if (encoding) *encoding = "UTF-8";
        return true;
    }
    if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
        static_cast<unsigned char>(bytes[1]) == 0xFE) {
        *out = Utf16ToUtf8(bytes.substr(2), true);
        if (encoding) *encoding = "UTF-16LE";
        return true;
    }
    if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFE &&
        static_cast<unsigned char>(bytes[1]) == 0xFF) {
        *out = Utf16ToUtf8(bytes.substr(2), false);
        if (encoding) *encoding = "UTF-16BE";
        return true;
    }

    // 2) 严格 UTF-8 优先
    if (IsValidUtf8(bytes)) {
        *out = std::string(bytes);
        if (encoding) *encoding = "UTF-8";
        return true;
    }

    // 3) uchardet 探测
    uchardet_t ud = uchardet_new();
    if (!ud) {
        if (error) *error = "uchardet 初始化失败";
        return false;
    }
    uchardet_handle_data(ud, bytes.data(), bytes.size());
    uchardet_data_end(ud);
    const char* charset = uchardet_get_charset(ud);
    std::string from = charset ? charset : "";
    uchardet_delete(ud);
    if (from.empty() || from == "ASCII") {
        if (error) *error = "无法识别文本编码（既非 UTF-8，uchardet 也无结果）";
        return false;
    }
    if (from == "UTF-8") {
        // 理论上不会到这里（前面已验证失败），保持严格。
        if (error) *error = "uchardet 判定 UTF-8 但内容校验失败";
        return false;
    }

#if defined(BOJI_HAVE_ICONV)
    if (!ConvertWithIconv(bytes, from, out, error)) return false;
    if (encoding) *encoding = from;
    return true;
#else
    if (error) {
        *error = "检测到源编码 " + from + "，但当前构建未启用 iconv，无法转换";
    }
    return false;
#endif
}

}  // namespace boji
