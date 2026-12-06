// OOXML (.docx) 文档解析器。
//
// docx 本质是 zip + XML：本解析器用 miniz 读取 zip、用 pugixml 解析
// word/document.xml，抽取段落/表格，并转换为 Markdown 文本——
// 标题映射为 "# ..."（复用递归分块器的标题识别），表格映射为 Markdown
// 表格（对应决策 D3）。标题层级来自段落样式（Heading1..9 / 标题1..9）。
//
// 当前覆盖：
//   * word/document.xml 的 body 段落与表格（含顶层/嵌套表格）；
//   * footnotes.xml / endnotes.xml 追加为“脚注/尾注”段落；
//   * 文本框（w:txbxContent）随段落递归读取；
//   * 页眉/页脚默认跳过，设置 BOJI_DOCX_HEADERS_FOOTERS=1 才追加；
//   * 修订删除（w:del/w:delText）与域指令（instrText）跳过；
//   * 复杂合并单元格、多级列表编号不做完全还原。
// 对教材类 docx，仍建议人工抽查公式、图表与跨页表格。
#include "boji/DocumentParser.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "miniz.h"
#include "pugixml.hpp"

namespace boji {
namespace fs = std::filesystem;
namespace {

// ---------------------------------------------------------------------------
// 通用小工具
// ---------------------------------------------------------------------------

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

std::string Trim(std::string s) {
    std::size_t b = 0, e = s.size();
    while (b < e && static_cast<unsigned char>(s[b]) <= ' ') ++b;
    while (e > b && static_cast<unsigned char>(s[e - 1]) <= ' ') --e;
    return s.substr(b, e - b);
}

// 取 XML 节点的局部名（去掉 "w:" 之类命名空间前缀）。
std::string_view LocalName(pugi::xml_node n) {
    std::string_view q = n.name();
    const auto p = q.find(':');
    return p == std::string_view::npos ? q : q.substr(p + 1);
}

std::string_view LocalName(pugi::xml_attribute a) {
    std::string_view q = a.name();
    const auto p = q.find(':');
    return p == std::string_view::npos ? q : q.substr(p + 1);
}

// 按局部名找第一个子元素。
pugi::xml_node FindChild(pugi::xml_node n, std::string_view local) {
    for (pugi::xml_node c = n.first_child(); c; c = c.next_sibling()) {
        if (LocalName(c) == local) return c;
    }
    return pugi::xml_node();
}

// ---------------------------------------------------------------------------
// zip 解包
// ---------------------------------------------------------------------------

// 从压缩包中解出某个条目（失败时写 err）。
bool ExtractEntry(mz_zip_archive& za, const char* name, std::string& out, std::string& err) {
    const int idx = mz_zip_reader_locate_file(&za, name, nullptr, 0);
    if (idx < 0) {
        err = std::string("压缩包中缺少 ") + name;
        return false;
    }
    mz_zip_archive_file_stat st{};
    if (mz_zip_reader_file_stat(&za, static_cast<mz_uint>(idx), &st) &&
        st.m_uncomp_size > 256u * 1024u * 1024u) {
        err = std::string("docx 条目解压后过大（疑似 zip bomb）: ") + name;
        return false;
    }
    std::size_t size = 0;
    void* buf = mz_zip_reader_extract_to_heap(&za, static_cast<mz_uint>(idx), &size, 0);
    if (!buf) {
        err = std::string("解压失败: ") + name;
        return false;
    }
    out.assign(static_cast<const char*>(buf), size);
    mz_free(buf);
    return true;
}

// 尝试解出某条目，失败不报错（可选内容）。
bool TryExtract(mz_zip_archive& za, const char* name, std::string& out) {
    const int idx = mz_zip_reader_locate_file(&za, name, nullptr, 0);
    if (idx < 0) return false;
    mz_zip_archive_file_stat st{};
    if (mz_zip_reader_file_stat(&za, static_cast<mz_uint>(idx), &st) &&
        st.m_uncomp_size > 256u * 1024u * 1024u) {
        return false;
    }
    std::size_t size = 0;
    void* buf = mz_zip_reader_extract_to_heap(&za, static_cast<mz_uint>(idx), &size, 0);
    if (!buf) return false;
    out.assign(static_cast<const char*>(buf), size);
    mz_free(buf);
    return true;
}

// ---------------------------------------------------------------------------
// OOXML 文本抽取
// ---------------------------------------------------------------------------

// 递归收集段落内的文本：<w:t> 为正文，<w:tab> 转制表符，<w:br>/<w:cr> 转换行；
// 递归进入 hyperlink / smartTag / 文本框等包裹层。
//
// 修订处理：
//   * w:del / w:delText 是“已删除内容”，必须跳过；
//   * w:ins 是“插入内容”，保留；
//   * w:instrText 是域代码（如 PAGE \* MERGEFORMAT），跳过，只保留 w:t。
void CollectRuns(pugi::xml_node n, std::string& out) {
    for (pugi::xml_node c = n.first_child(); c; c = c.next_sibling()) {
        const std::string_view ln = LocalName(c);
        if (ln == "del" || ln == "delText" || ln == "instrText") {
            continue;  // 已删除 / 域代码：不进入正文
        }
        if (ln == "p") {
            // 单元格/页眉里可能有多个段落，用换行分隔，避免单词粘连。
            out += '\n';
            CollectRuns(c, out);
            out += '\n';
            continue;
        }
        if (ln == "t") {
            out += c.text().get();
        } else if (ln == "tab") {
            out += '\t';
        } else if (ln == "br" || ln == "cr") {
            out += '\n';
        } else if (ln == "noBreakHyphen") {
            out += '-';
        } else if (ln == "pPr" || ln == "rPr") {
            continue;  // 段落/run 属性，无文本
        } else {
            CollectRuns(c, out);
        }
    }
}

// 取段落的样式名（w:pPr/w:pStyle@w:val）。
std::string ParaStyle(pugi::xml_node p) {
    const pugi::xml_node pPr = FindChild(p, "pPr");
    if (!pPr) return {};
    const pugi::xml_node pStyle = FindChild(pPr, "pStyle");
    if (!pStyle) return {};
    for (pugi::xml_attribute a : pStyle.attributes()) {
        if (LocalName(a) == "val") return a.value();
    }
    return {};
}

// 从样式名判断是否为标题，并返回层级（1..6）；非标题返回 0。
//
// 启发式：样式名包含 heading/标题/標題/titre/title；然后取样式名中
// 第一个 1~9 数字作为层级。对 “Heading 10” 会误判为 1（只取第一个数字），
// 对自定义样式名也可能误判。
int HeadingLevel(const std::string& style) {
    if (style.empty()) return 0;
    std::string s = style;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const bool is_heading = s.find("heading") != std::string::npos ||
                            style.find("标题") != std::string::npos ||
                            style.find("標題") != std::string::npos ||
                            s.find("titre") != std::string::npos;
    const bool is_title = s.find("title") != std::string::npos;
    if (!is_heading && !is_title) return 0;
    for (char c : style) {
        if (c >= '1' && c <= '9') return c - '0';
    }
    return 1;  // 无数字（如 Title / Subtitle）按 1 级
}

// 单元格文本：递归收集段落/嵌套表格中的文本，转义 '|' 与换行以保持表格结构。
std::string CellText(pugi::xml_node tc) {
    std::string out;
    CollectRuns(tc, out);
    out = Trim(out);
    for (char& ch : out) {
        if (ch == '|' || ch == '\n' || ch == '\t') ch = ' ';
    }
    return out;
}

// 读取 tcPr/w:gridSpan（默认 1）。
int GridSpan(pugi::xml_node tc) {
    const pugi::xml_node tcPr = FindChild(tc, "tcPr");
    if (!tcPr) return 1;
    const pugi::xml_node gs = FindChild(tcPr, "gridSpan");
    if (!gs) return 1;
    for (pugi::xml_attribute a : gs.attributes()) {
        if (LocalName(a) == "val") {
            try {
                return std::max(1, std::stoi(a.value()));
            } catch (...) {
                return 1;
            }
        }
    }
    return 1;
}

// vMerge 状态：0=无，1=restart，2=continue。
int VMergeState(pugi::xml_node tc) {
    const pugi::xml_node tcPr = FindChild(tc, "tcPr");
    if (!tcPr) return 0;
    const pugi::xml_node vm = FindChild(tcPr, "vMerge");
    if (!vm) return 0;
    for (pugi::xml_attribute a : vm.attributes()) {
        if (LocalName(a) == "val") {
            const std::string v = a.value();
            if (v == "restart") return 1;
            return 2;
        }
    }
    return 2;  // <w:vMerge/> 等价于 continue
}

// 表格 -> Markdown 表格。
//
// 处理 gridSpan/vMerge：
//   * gridSpan=n：该单元格占 n 列，文本放第一列，其余列留空；
//   * vMerge=continue：该行单元格留空（合并区域只保留 restart 行的文本）；
//   * 列数取所有行 gridSpan 之和的最大值。
// Markdown 本身不支持 colspan/rowspan，留空是兼容性最好的表达。
std::string TableToMarkdown(pugi::xml_node tbl) {
    struct RawCell {
        std::string text;
        int span = 1;
        int vmerge = 0;  // 0 none, 1 restart, 2 continue
    };
    std::vector<std::vector<RawCell>> rows;
    std::size_t cols = 0;
    for (pugi::xml_node r = tbl.first_child(); r; r = r.next_sibling()) {
        if (LocalName(r) != "tr") continue;
        std::vector<RawCell> cells;
        std::size_t row_cols = 0;
        for (pugi::xml_node c = r.first_child(); c; c = c.next_sibling()) {
            if (LocalName(c) != "tc") continue;
            RawCell cell;
            cell.text = CellText(c);
            cell.span = GridSpan(c);
            cell.vmerge = VMergeState(c);
            row_cols += static_cast<std::size_t>(cell.span);
            cells.push_back(std::move(cell));
        }
        cols = std::max(cols, row_cols);
        rows.push_back(std::move(cells));
    }
    if (rows.empty()) return {};
    if (cols == 0) cols = 1;

    auto expand = [&](const std::vector<RawCell>& raw) {
        std::vector<std::string> out(cols);
        std::size_t col = 0;
        for (const RawCell& c : raw) {
            if (col >= cols) break;
            if (c.vmerge != 2) out[col] = c.text;  // continue 留空
            col += static_cast<std::size_t>(std::max(1, c.span));
        }
        return out;
    };

    std::string md;
    auto fmt_row = [&](const std::vector<RawCell>& raw, bool header) {
        const auto cells = expand(raw);
        md += "|";
        for (std::size_t i = 0; i < cols; ++i) {
            md += " ";
            md += cells[i];
            md += " |";
        }
        md += "\n";
        if (header) {
            md += "|";
            for (std::size_t i = 0; i < cols; ++i) md += " --- |";
            md += "\n";
        }
    };

    fmt_row(rows[0], true);
    for (std::size_t i = 1; i < rows.size(); ++i) fmt_row(rows[i], false);
    return md;
}

// 递归收集某种元素（footnote/endnote）的文本。
void CollectNoteTexts(pugi::xml_node n, std::string_view local,
                      std::vector<std::string>& out) {
    for (pugi::xml_node c = n.first_child(); c; c = c.next_sibling()) {
        if (LocalName(c) == local) {
            bool skip = false;
            for (pugi::xml_attribute a : c.attributes()) {
                if (LocalName(a) == "type" && std::string_view(a.value()) != "normal") {
                    skip = true;
                }
            }
            if (!skip) {
                std::string text;
                CollectRuns(c, text);
                text = Trim(text);
                if (!text.empty()) out.push_back(std::move(text));
            }
        }
        CollectNoteTexts(c, local, out);
    }
}

// 把 footnotes.xml / endnotes.xml 的正文追加到 md。
// 缺失该 part 时返回 true（不是所有 docx 都有脚注）。
bool AppendNotes(mz_zip_archive& za, const char* entry, std::string_view local,
                 const char* label, std::string& md, std::string* error) {
    std::string xml;
    if (!TryExtract(za, entry, xml)) return true;
    pugi::xml_document doc;
    if (!doc.load_buffer(xml.data(), xml.size())) {
        if (error) *error = std::string("解析失败: ") + entry;
        return false;
    }
    std::vector<std::string> notes;
    CollectNoteTexts(doc, local, notes);
    if (notes.empty()) return true;
    md += "\n\n# ";
    md += label;
    for (const std::string& n : notes) {
        md += "\n\n";
        md += n;
    }
    return true;
}

// 页眉/页脚（默认关闭）：遍历 zip 中的 word/header*.xml、word/footer*.xml。
// 默认关闭的原因：教材页眉页脚多为书名/页码，重复且噪声大。
// 需要时设置环境变量 BOJI_DOCX_HEADERS_FOOTERS=1。
bool AppendHeadersFooters(mz_zip_archive& za, std::string& md, std::string* error) {
    const char* env = std::getenv("BOJI_DOCX_HEADERS_FOOTERS");
    if (!env || std::atoi(env) == 0) return true;

    const mz_uint count = mz_zip_reader_get_num_files(&za);
    bool appended_header = false;
    bool appended_footer = false;
    for (mz_uint i = 0; i < count; ++i) {
        char name[512];
        if (mz_zip_reader_get_filename(&za, i, name, sizeof(name)) == 0) continue;
        const std::string n(name);
        const bool is_header = n.rfind("word/header", 0) == 0 && n.size() > 5 &&
                               n.compare(n.size() - 5, 5, ".xml") == 0;
        const bool is_footer = n.rfind("word/footer", 0) == 0 && n.size() > 5 &&
                               n.compare(n.size() - 5, 5, ".xml") == 0;
        if (!is_header && !is_footer) continue;
        std::string xml;
        if (!TryExtract(za, n.c_str(), xml)) continue;
        pugi::xml_document doc;
        if (!doc.load_buffer(xml.data(), xml.size())) continue;
        std::string text;
        CollectRuns(doc, text);
        text = Trim(text);
        if (text.empty()) continue;
        if (is_header && !appended_header) {
            md += "\n\n# 页眉";
            appended_header = true;
        } else if (is_footer && !appended_footer) {
            md += "\n\n# 页脚";
            appended_footer = true;
        }
        md += "\n\n";
        md += text;
    }
    (void)error;
    return true;
}

// 正文 -> Markdown。
//
// 只遍历 body 的直接子节点：顶层 <w:p> 与顶层 <w:tbl>。
// 嵌套在表格单元格里的表格/段落由 CellText 处理。
// 标题层级来自 ParaStyle（pStyle），不读取 w:outlineLvl。
// 文本框（w:txbxContent）由 CollectRuns 递归读取。
// 页眉/页脚默认不读（教材中多为书名/页码噪声）；脚注/尾注默认追加。
std::string ConvertBody(pugi::xml_node body) {
    std::string md;
    auto append = [&](const std::string& block) {
        if (!md.empty()) md += "\n\n";
        md += block;
    };
    for (pugi::xml_node c = body.first_child(); c; c = c.next_sibling()) {
        const std::string_view ln = LocalName(c);
        if (ln == "p") {
            const int lvl = HeadingLevel(ParaStyle(c));
            std::string text;
            CollectRuns(c, text);
            text = Trim(text);
            if (text.empty()) continue;
            if (lvl > 0) append(std::string(static_cast<std::size_t>(lvl), '#') + " " + text);
            else append(text);
        } else if (ln == "tbl") {
            const std::string t = TableToMarkdown(c);
            if (!t.empty()) append(t);
        }
    }
    return md;
}

// 递归查找第一个指定局部名的文本（用于从 core.xml 取 dc:title）。
std::string FindLocalText(pugi::xml_node n, std::string_view local) {
    for (pugi::xml_node c = n.first_child(); c; c = c.next_sibling()) {
        if (LocalName(c) == local) return c.text().get();
        std::string r = FindLocalText(c, local);
        if (!r.empty()) return r;
    }
    return {};
}

class DocxDocumentParser final : public DocumentParser {
public:
    std::string_view name() const override { return "docx"; }

    ParseResult Parse(const std::string& path) const override {
        ParseResult r;
        r.document.path = path;
        r.document.meta.mime =
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

        std::string bytes;
        if (!ReadFileBytes(path, bytes, r.error)) return r;

        mz_zip_archive za;
        std::memset(&za, 0, sizeof(za));
        if (!mz_zip_reader_init_mem(&za, bytes.data(), bytes.size(), 0)) {
            r.error = "不是有效的 docx（zip 结构损坏）";
            return r;
        }

        // 主文档正文。
        std::string doc_xml;
        if (!ExtractEntry(za, "word/document.xml", doc_xml, r.error)) {
            mz_zip_reader_end(&za);
            return r;
        }

        pugi::xml_document xdoc;
        if (!xdoc.load_buffer(doc_xml.data(), doc_xml.size())) {
            r.error = "word/document.xml 解析失败";
            mz_zip_reader_end(&za);
            return r;
        }

        const pugi::xml_node body = FindChild(xdoc.document_element(), "body");
        if (body) r.document.text = ConvertBody(body);
        // 脚注/尾注：正文里的 reference 只是标记，真正文本在单独 part。
        if (!AppendNotes(za, "word/footnotes.xml", "footnote", "脚注",
                         r.document.text, &r.error) ||
            !AppendNotes(za, "word/endnotes.xml", "endnote", "尾注",
                         r.document.text, &r.error) ||
            !AppendHeadersFooters(za, r.document.text, &r.error)) {
            mz_zip_reader_end(&za);
            return r;
        }
        NormalizeText(r.document.text);

        // 标题：优先取 docProps/core.xml 的 dc:title。
        std::string core;
        if (TryExtract(za, "docProps/core.xml", core)) {
            pugi::xml_document cdoc;
            if (cdoc.load_buffer(core.data(), core.size())) {
                r.document.meta.title = Trim(FindLocalText(cdoc, "title"));
            }
        }
        mz_zip_reader_end(&za);

        if (r.document.meta.title.empty()) r.document.meta.title = fs::path(path).stem().string();
        FillFileMeta(r.document, path);
        return r;
    }
};

}  // namespace

void RegisterDocxDocumentParser(DocumentParserRegistry& registry) {
    registry.Register(".docx", std::make_shared<DocxDocumentParser>());
}

}  // namespace boji
