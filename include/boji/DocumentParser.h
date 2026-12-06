// 文档解析与清洗：把各类格式解析为归一化纯文本，并提取元数据。
//
// 已知边界（阅读源码时请留意）：
//   * 纯文本解析假设输入是 UTF-8，不自动识别 GBK/GB18030；
//   * 整个文件会一次性读入内存，没有大小/页数上限；
//   * docx 处理 body 段落/表格、脚注/尾注与文本框；页眉/页脚默认跳过
//     （可用 BOJI_DOCX_HEADERS_FOOTERS=1 开启）；批注不读取；
//   * PDF 依赖 PDFium 的阅读顺序，不做分栏/表格结构还原，也不做 OCR。
//
// 不同格式各自实现 DocumentParser，产出统一的、归一化后的纯文本 Document。
// 通过 DocumentParserRegistry 按（小写）扩展名路由，新增格式无需改动构建器。
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include "boji/Types.h"

namespace boji {

// 解析结果：ok() 为 false 时，error 说明失败原因。
struct ParseResult {
    Document document;
    std::string error;
    bool ok() const { return error.empty(); }
};

class DocumentParser {
public:
    virtual ~DocumentParser() = default;
    virtual std::string_view name() const = 0;  // 如 "plain"、"docx"、"pdf"
    // 解析 path 指向的文件。失败时返回 error 非空、document 无效。
    virtual ParseResult Parse(const std::string& path) const = 0;
};

// 按（小写）扩展名选择解析器。解析器可被多个扩展名共享。
class DocumentParserRegistry {
public:
    void Register(const std::string& ext, std::shared_ptr<DocumentParser> parser);
    DocumentParser* Find(const std::string& ext) const;
    // 便捷方法：找到解析器并解析；找不到或失败时填充 error。
    ParseResult Parse(const std::string& path) const;

private:
    std::unordered_map<std::string, std::shared_ptr<DocumentParser>> parsers_;
};

// 构建默认注册表：内置纯文本（txt/md/...）与 OOXML（docx）；
// 启用 BOJI_WITH_PDFIUM 时还会注册 pdf。
std::unique_ptr<DocumentParserRegistry> MakeDefaultDocumentParserRegistry();

// 填充文档通用元数据（路径、大小、修改时间、入库时间）。供各解析器复用。
void FillFileMeta(Document& doc, const std::string& path);

// 字符级归一化：BOM/零宽/控制字符、CRLF、全角->半角、表意空格。
// 查询侧也应调用它（只做字符级，不做段落去重/空行压缩）。
void NormalizeChars(std::string& text);

// 文档级归一化：NormalizeChars + 压缩重复空白/空行 + 去连续重复段落。
// parser 产出文本后调用；查询不要用这个（会做结构级改写）。
void NormalizeText(std::string& text);

// 各格式解析器向注册表登记自身（分别在各自编译单元实现）。
void RegisterDocxDocumentParser(DocumentParserRegistry& registry);
void RegisterCsvDocumentParser(DocumentParserRegistry& registry);

#if defined(BOJI_WITH_PDFIUM)
void RegisterPdfDocumentParser(DocumentParserRegistry& registry);
#endif

}  // namespace boji
