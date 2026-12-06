// CSV 解析器：读取原始字节 → 编码检测/转 UTF-8 → rapidcsv 解析 → Markdown 表格。
//
// 依赖 rapidcsv（BSD-3-Clause，header-only，RFC4180）。
// 设计目标：把表格结构保留为 Markdown，供分块/BM25/向量检索使用。
#include "boji/DocumentParser.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "rapidcsv.h"

#include "boji/TextEncoding.h"

namespace boji {
namespace fs = std::filesystem;
namespace {

constexpr std::size_t kMaxRows = 200000;
constexpr std::size_t kMaxCols = 512;

std::string Trim(std::string s) {
    std::size_t b = 0, e = s.size();
    while (b < e && static_cast<unsigned char>(s[b]) <= ' ') ++b;
    while (e > b && static_cast<unsigned char>(s[e - 1]) <= ' ') --e;
    return s.substr(b, e - b);
}

// Markdown 单元格转义：竖线/换行/制表符不能破坏表格结构。
std::string EscapeCell(std::string s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '|') {
            out += "\\|";
        } else if (c == '\n' || c == '\r') {
            out += "<br>";
        } else if (c == '\t') {
            out += ' ';
        } else {
            out += c;
        }
    }
    return out;
}

std::string ToMarkdown(const rapidcsv::Document& doc, std::size_t rows, std::size_t cols) {
    auto cell = [&](std::size_t r, std::size_t c) {
        try {
            return EscapeCell(Trim(doc.GetCell<std::string>(c, r)));
        } catch (...) {
            return std::string();
        }
    };
    std::string md;
    // header
    md += "|";
    for (std::size_t c = 0; c < cols; ++c) {
        md += " ";
        md += cell(0, c);
        md += " |";
    }
    md += "\n|";
    for (std::size_t c = 0; c < cols; ++c) md += " --- |";
    md += "\n";
    for (std::size_t r = 1; r < rows; ++r) {
        md += "|";
        for (std::size_t c = 0; c < cols; ++c) {
            md += " ";
            md += cell(r, c);
            md += " |";
        }
        md += "\n";
    }
    return md;
}

class CsvDocumentParser final : public DocumentParser {
public:
    std::string_view name() const override { return "csv"; }

    ParseResult Parse(const std::string& path) const override {
        ParseResult r;
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            r.error = "无法打开 " + path;
            return r;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string bytes = ss.str();

        std::string utf8;
        std::string encoding;
        if (!DecodeTextBytes(bytes, &utf8, &encoding, &r.error)) return r;

        try {
            std::istringstream in(utf8);
            rapidcsv::Document doc(
                in, rapidcsv::LabelParams(-1, -1),
                rapidcsv::SeparatorParams(',', true, false, true, true, '"'));
            const std::size_t rows = static_cast<std::size_t>(doc.GetRowCount());
            const std::size_t cols = static_cast<std::size_t>(doc.GetColumnCount());
            if (rows == 0 || cols == 0) {
                r.error = "CSV 为空: " + path;
                return r;
            }
            if (rows > kMaxRows || cols > kMaxCols) {
                r.error = "CSV 过大（行/列超过限制）: " + path;
                return r;
            }
            r.document.text = ToMarkdown(doc, rows, cols);
        } catch (const std::exception& e) {
            r.error = std::string("CSV 解析失败: ") + e.what();
            return r;
        }

        NormalizeChars(r.document.text);
        const fs::path p(path);
        r.document.path = path;
        r.document.meta.title = p.stem().string();
        r.document.meta.mime = "text/csv";
        if (encoding != "UTF-8" && encoding != "ASCII") {
            r.document.meta.attributes["source_encoding"] = encoding;
        }
        FillFileMeta(r.document, path);
        return r;
    }
};

}  // namespace

void RegisterCsvDocumentParser(DocumentParserRegistry& registry) {
    registry.Register(".csv", std::make_shared<CsvDocumentParser>());
}

}  // namespace boji
