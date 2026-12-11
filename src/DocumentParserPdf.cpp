// PDF 文档解析器（基于 PDFium）。
//
// 使用 PDFium 的文本抽取 API：加载 PDF、逐页抽取文本，并转换为 Markdown
// 风格文本——每页前加 "# 第 N 页" 作为标题，从而复用递归分块器的标题识别，
// 使每个文本块能带上所在页码的章节信息。
//
// 依赖：PDFium 预编译包（third_party/pdfium，BSD-3-Clause），
// 仅在启用 BOJI_WITH_PDFIUM 时编译。
//
// 已知边界：
//   * 使用 FPDFText_GetText 的阅读顺序，不还原分栏/表格结构；
//   * 不插入缺失的空格（英文 PDF 可能出现单词粘连）；
//   * 扫描件没有文本层 → 直接报错，不做 OCR；
//   * 加密 PDF 只尝试空密码；
//   * 整本 PDF 的字节与全部页面文本同时在内存中，没有页数/大小上限。
#include "boji/DocumentParser.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <fpdf_doc.h>
#include <fpdf_text.h>
#include <fpdfview.h>
#include <cpp/fpdf_scopers.h>

namespace boji {
namespace fs = std::filesystem;
namespace {

// PDFium 库只需初始化一次（进程级）。用 call_once 保证线程安全，
// 进程退出时统一释放。
void EnsurePdfiumInit() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        FPDF_InitLibrary();
        std::atexit([] { FPDF_DestroyLibrary(); });
    });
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

// 把 UTF-16LE 码元序列（含代理对）转为 UTF-8 字符串。
std::string Utf16ToUtf8(const unsigned short* s, std::size_t n) {
    std::string out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned short u = s[i];
        if (u >= 0xD800 && u <= 0xDBFF && i + 1 < n && s[i + 1] >= 0xDC00 &&
            s[i + 1] <= 0xDFFF) {
            const uint32_t cp = 0x10000u + ((u - 0xD800u) << 10) + (s[i + 1] - 0xDC00u);
            AppendUtf8(out, cp);
            ++i;
        } else if (u != 0) {
            AppendUtf8(out, static_cast<uint32_t>(u));
        }
    }
    return out;
}

// 去除首尾空白。
std::string Trim(std::string s) {
    std::size_t b = 0, e = s.size();
    while (b < e && static_cast<unsigned char>(s[b]) <= ' ') ++b;
    while (e > b && static_cast<unsigned char>(s[e - 1]) <= ' ') --e;
    return s.substr(b, e - b);
}

// 递归读取 PDF 书签，填充目录（页码 1-based）。限制递归深度，避免异常 PDF 造成栈溢出。
//
// 只取书签指向的“页码”，不取页内 y 坐标，因此同一页上的多个书签
// 在后续 SectionAtPage 中会归到该页最后一个条目（章节边界偏粗）。
void CollectToc(FPDF_DOCUMENT doc, FPDF_BOOKMARK bookmark, int level, int page_count,
                std::vector<TocEntry>& out, int depth = 0) {
    if (depth > 64) return;
    for (; bookmark; bookmark = FPDFBookmark_GetNextSibling(doc, bookmark)) {
        std::string title;
        const unsigned long len = FPDFBookmark_GetTitle(bookmark, nullptr, 0);
        if (len > 2) {
            std::vector<unsigned short> buf(static_cast<std::size_t>(len / 2) + 1, 0);
            if (FPDFBookmark_GetTitle(bookmark, buf.data(), len) == len) {
                title = Trim(Utf16ToUtf8(buf.data(), static_cast<std::size_t>(len / 2)));
            }
        }
        FPDF_DEST dest = FPDFBookmark_GetDest(doc, bookmark);
        const int page_index = dest ? FPDFDest_GetDestPageIndex(doc, dest) : -1;
        if (page_index >= 0 && page_index < page_count) {
            out.push_back({level, std::move(title), page_index + 1});
        }
        CollectToc(doc, FPDFBookmark_GetFirstChild(doc, bookmark), level + 1, page_count, out,
                   depth + 1);
    }
}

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

class PdfDocumentParser final : public DocumentParser {
public:
    std::string_view name() const override { return "pdf"; }

    ParseResult Parse(const std::string& path) const override {
        ParseResult r;
        r.document.path = path;
        r.document.meta.mime = "application/pdf";

        std::string bytes;
        if (!ReadFileBytes(path, bytes, r.error)) return r;

        EnsurePdfiumInit();
        ScopedFPDFDocument doc(
            FPDF_LoadMemDocument(bytes.data(), static_cast<int>(bytes.size()), nullptr));
        if (!doc) {
            r.error = "PDF 解析失败（可能损坏或加密）";
            return r;
        }

        const int page_count = FPDF_GetPageCount(doc.get());
        if (page_count <= 0) {
            r.error = "PDF 不含页面";
            return r;
        }

        std::string out;
        std::vector<PageSpan> pages;
        for (int p = 0; p < page_count; ++p) {
            ScopedFPDFPage page(FPDF_LoadPage(doc.get(), p));
            if (!page) continue;
            ScopedFPDFTextPage tp(FPDFText_LoadPage(page.get()));
            if (!tp) continue;

            const int n = FPDFText_CountChars(tp.get());
            if (n <= 0) continue;

            // PDFium 要求 buffer 能放下 count 个 UCS-2 值 + 终止 NUL；
            // 返回值包含终止符，因此实际字符数是 written - 1。
            std::vector<unsigned short> buf(static_cast<std::size_t>(n) + 1, 0);
            const int written = FPDFText_GetText(tp.get(), 0, n, buf.data());
            if (written <= 1) continue;

            // PDFium 返回 UTF-16（含换行/制表等）；先转 UTF-8，再逐页归一化。
            // 逐页归一化而不是最后整体归一化，是为了让 PageSpan 的字节偏移
            // 与最终 Document::text 完全一致（归一化会改变长度）。
            std::string page_text = Trim(Utf16ToUtf8(
                buf.data(), static_cast<std::size_t>(written - 1)));
            if (page_text.empty()) continue;
            // 逐页归一化，保证 PageSpan 的字节偏移与最终 text 一致；
            // 同时避免把「第 N 页」这类标记写进正文影响 embedding / BM25。
            NormalizeText(page_text);
            if (page_text.empty()) continue;

            if (!out.empty()) out += "\n\n";
            const uint32_t begin = static_cast<uint32_t>(out.size());
            out += page_text;
            pages.push_back({p + 1, begin, static_cast<uint32_t>(out.size())});
        }

        if (out.empty()) {
            r.error = "PDF 无可提取文本（可能是扫描件）";
            return r;
        }
        r.document.text = std::move(out);
        r.document.pages = std::move(pages);
        CollectToc(doc.get(), FPDFBookmark_GetFirstChild(doc.get(), nullptr), 1, page_count,
                   r.document.toc);
        r.document.meta.title = fs::path(path).stem().string();
        FillFileMeta(r.document, path);
        return r;
    }
};

}  // namespace

void RegisterPdfDocumentParser(DocumentParserRegistry& registry) {
    registry.Register(".pdf", std::make_shared<PdfDocumentParser>());
}

}  // namespace boji
