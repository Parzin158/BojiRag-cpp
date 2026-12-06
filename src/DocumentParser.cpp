// ===========================================================================
// DocumentParser.cpp — 纯文本解析、通用元数据与文本归一化
// ===========================================================================
//
// 本文件是解析层的公共部分：注册表、文件元数据、字符/段落归一化，以及
// txt/md 的纯文本解析器。具体格式（docx/csv/pdf）在各自编译单元实现。
// 详细边界见下方“通用文档解析工具”注释块。
#include "boji/DocumentParser.h"

#include "boji/TextEncoding.h"

#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace boji {
namespace fs = std::filesystem;
namespace {

// ===========================================================================
// 通用文档解析工具 + 纯文本解析器 + 文本归一化
// ===========================================================================
//
// 解析器只负责“把文件变成 UTF-8 纯文本 + 元数据”；不做分块/向量化。
// 主流程：DocumentParserRegistry::Parse → 具体 Parser::Parse → NormalizeText。
//
// 已知边界：
//   * 纯文本按 UTF-8 读取，不识别 GBK/GB18030；中文旧教材的 txt/csv 会乱码；
//   * 整个文件一次性读入内存（std::ostringstream），没有大小上限；
//   * 归一化会同时持有原文/中间串/结果串，峰值约 3~4 倍文本大小；
//   * CSV 没有转成 Markdown 表格，只是当普通文本处理。
// ===========================================================================

// 读取整个文件（构建期一次性读取；大文件上限由调用方/部署控制）。
bool ReadFileBytes(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "无法打开 " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

// 小写扩展名（含 '.'，空则原样返回）。
std::string ToLowerExt(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

// 从 *i 处解码一个 UTF-8 码点并前进 *i；非法字节按单字节处理。
//
// 这里不做严格校验（不检查续字节是否合法、不拒绝超长编码），
// 目的是“尽力读取”而不是安全解析。随后 AppendUtf8 会把单字节值重新
// 编码成合法 UTF-8（例如孤立的 0xE4 会变成 U+00E4），从而清洗掉坏字节。
uint32_t DecodeUtf8(std::string_view s, std::size_t& i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        ++i;
        return c;
    }
    if ((c >> 5) == 0x6 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
        i += 2;
        return cp;
    }
    if ((c >> 4) == 0xE && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        i += 3;
        return cp;
    }
    if ((c >> 3) == 0x1E && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
        i += 4;
        return cp;
    }
    ++i;
    return c;
}

// 把一个 Unicode 码点编码为 UTF-8 追加到 out。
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

// 纯文本解析器：txt / md / markdown / text / csv 以及无扩展名。
//
// .csv 目前没有结构化处理：它和 .txt 一样读入、归一化、按空行/长度分块。
// 若需要“表格按 Markdown 文本”语义，应在这里把 CSV 转成 Markdown 表格，
// 或在分块前做专门的表格解析。
class PlainTextDocumentParser final : public DocumentParser {
public:
    std::string_view name() const override { return "plain"; }

    ParseResult Parse(const std::string& path) const override {
        ParseResult r;
        std::string bytes;
        if (!ReadFileBytes(path, bytes, r.error)) return r;
        std::string encoding;
        if (!DecodeTextBytes(bytes, &r.document.text, &encoding, &r.error)) {
            return r;  // 明确报错：不静默把乱码写入索引
        }
        if (encoding != "UTF-8" && encoding != "ASCII") {
            r.document.meta.attributes["source_encoding"] = encoding;
        }
        NormalizeText(r.document.text);

        const fs::path p(path);
        const std::string ext = ToLowerExt(p);
        r.document.path = path;
        r.document.meta.title = p.stem().string();
        r.document.meta.mime =
            (ext == ".md" || ext == ".markdown") ? "text/markdown" : "text/plain";
        FillFileMeta(r.document, path);
        return r;
    }
};

}  // namespace

void DocumentParserRegistry::Register(const std::string& ext,
                                      std::shared_ptr<DocumentParser> parser) {
    parsers_[ext] = std::move(parser);
}

DocumentParser* DocumentParserRegistry::Find(const std::string& ext) const {
    const auto it = parsers_.find(ext);
    return it != parsers_.end() ? it->second.get() : nullptr;
}

ParseResult DocumentParserRegistry::Parse(const std::string& path) const {
    const std::string ext = ToLowerExt(fs::path(path));
    DocumentParser* parser = Find(ext);
    if (!parser) {
        ParseResult r;
        r.error = "不支持的文件格式: " + ext;
        return r;
    }
    return parser->Parse(path);
}

// 填充文件级元数据（路径、大小、mtime、入库时间）。
//
// mtime 使用 file_time_type 的 epoch 直接转秒，在不同标准库/平台上
// 可能与 Unix epoch 有偏差（例如 libstdc++ 的 file_clock 偏移）；
// 它只作展示/增量判断，不参与 kb_version。
void FillFileMeta(Document& doc, const std::string& path) {
    const fs::path p(path);
    std::error_code ec;
    doc.meta.source_path = fs::absolute(p).string();
    doc.meta.file_size = fs::file_size(p, ec);
    if (ec) doc.meta.file_size = 0;
    ec.clear();
    const auto ftime = fs::last_write_time(p, ec);
    doc.meta.mtime_unix = ec ? 0 : static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(ftime.time_since_epoch()).count());
    doc.meta.ingest_time_unix = static_cast<int64_t>(std::time(nullptr));
}

// 文本归一化（只实现简单项）：
//   字符层：去 BOM/零宽字符/控制字符、CRLF 归一为 LF、全角转半角、表意空格转半角空格。
//   结构层：压缩重复空白、合并多余空行。
//   语义层：去除连续重复段落。
//
// 设计取舍：
//   * 全角→半角会让“ＡＢＣ”和“ABC”在索引中一致，但也改变了原文（返回给
//     用户的 text 是归一化后的文本，不是 PDF/DOCX 的原始字符）；
//   * 连续重复段落只做“完全相等”判断，不做近似去重（近似去重代价高且可能误删）；
//   * 多空格压缩会破坏用空格对齐的表格/代码缩进；
//   * 本函数不做编码检测，输入必须是 UTF-8（PDF/DOCX 由解析器保证）。
//
// 分层：NormalizeChars 只做字符级归一化（查询也要用），
//       NormalizeText = NormalizeChars + 结构级压缩/去重（仅文档用）。
void NormalizeChars(std::string& text) {
    // 1) 去掉 UTF-8 BOM。
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }

    // 2) 逐码点：过滤零宽/控制字符、CR->LF、全角->半角。
    std::string stage;
    stage.reserve(text.size());
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            const char ch = text[i++];
            if (ch == '\r') {
                if (i < n && text[i] == '\n') ++i;  // CRLF
                stage.push_back('\n');
            } else if (ch == '\t') {
                stage.push_back(' ');
            } else if (ch == '\n') {
                stage.push_back('\n');
            } else if (ch >= 0x20) {  // 丢弃其余控制字符与 NUL
                stage.push_back(ch);
            }
        } else {
            const uint32_t cp = DecodeUtf8(text, i);
            // 零宽字符、软连字符、BOM
            if (cp == 0x200B || cp == 0x200C || cp == 0x200D || cp == 0x2060 ||
                cp == 0xFEFF || cp == 0x00AD) {
                continue;
            }
            if (cp >= 0xFF01 && cp <= 0xFF5E) {  // 全角 ASCII -> 半角
                AppendUtf8(stage, cp - 0xFEE0);
            } else if (cp == 0x3000) {  // 表意空格 -> 半角空格
                stage.push_back(' ');
            } else {
                AppendUtf8(stage, cp);
            }
        }
    }
    text.swap(stage);
}

void NormalizeText(std::string& text) {
    NormalizeChars(text);
    const std::string& stage = text;

    // 3) 压缩空白：多空格合并为 1、去行首行尾空格、3+ 连续换行合并为 2（至多一个空行）。
    std::string compact;
    compact.reserve(stage.size());
    bool pending_space = false;
    int newlines = 0;
    for (const char ch : stage) {
        if (ch == '\n') {
            pending_space = false;
            ++newlines;
            if (newlines <= 2) compact.push_back('\n');
        } else if (ch == ' ') {
            pending_space = true;
        } else {
            if (pending_space && !compact.empty() && compact.back() != '\n') compact.push_back(' ');
            pending_space = false;
            newlines = 0;
            compact.push_back(ch);
        }
    }

    // 4) 去除连续重复段落（以空行分隔）。
    std::vector<std::string> paras;
    std::size_t start = 0;
    while (start <= compact.size()) {
        const std::size_t pos = compact.find("\n\n", start);
        std::string para =
            pos == std::string::npos ? compact.substr(start) : compact.substr(start, pos - start);
        if (!para.empty()) paras.push_back(std::move(para));
        if (pos == std::string::npos) break;
        start = pos + 2;
    }

    std::string out;
    const std::string* prev = nullptr;
    for (const std::string& p : paras) {
        if (prev != nullptr && *prev == p) continue;  // 连续重复段
        if (!out.empty()) out += "\n\n";
        out += p;
        prev = &p;
    }
    text.swap(out);
}

std::unique_ptr<DocumentParserRegistry> MakeDefaultDocumentParserRegistry() {
    auto registry = std::make_unique<DocumentParserRegistry>();
    auto plain = std::make_shared<PlainTextDocumentParser>();
    for (const char* ext : {".txt", ".md", ".markdown", ".text", ""}) {
        registry->Register(ext, plain);
    }
    // docx / csv / pdf 解析器在各自编译单元中注册（pdf 受 BOJI_WITH_PDFIUM 控制）。
    RegisterDocxDocumentParser(*registry);
    RegisterCsvDocumentParser(*registry);
#if defined(BOJI_WITH_PDFIUM)
    RegisterPdfDocumentParser(*registry);
#endif
    return registry;
}

}  // namespace boji
