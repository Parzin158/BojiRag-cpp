// ===========================================================================
// TextChunker.cpp — 章节感知的递归文本分块
// ===========================================================================
//
// 目标是把文档切成“语义边界优先、token 预算可控”的块。四层结构、复杂度
// 与已知限制见下方“递归文本分块实现”块。
#include "boji/TextChunker.h"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "boji/Tokenize.h"

namespace boji {
namespace {

// ===========================================================================
// 递归文本分块实现
// ===========================================================================
//
// 为什么不用“按固定字符数硬切”：
//   * 中文教材的章/节/段落边界比字符数更重要，硬切会把定义、例题和答案拆开；
//   * 英文单词/句子需要尽量在空格、句号处断开。
//
// 本实现的四层结构：
//   1) BuildSegments：按空行分段，识别 Markdown 标题（#）并维护标题栈；
//      TOC 存在时，后续会用“页 -> 章节”覆盖 Markdown 标题。
//   2) RecursiveSplit：超长段按 separators 的优先级递归下切；所有分隔符都
//      失败时 HardSplit 按 token 预算硬切（保证 UTF-8 边界）。
//   3) MergePieces：同章节内把小片合并到 target_tokens；跨章节强制 flush；
//      同章节块间保留 overlap（当前按字符近似，见 MergePieces 注释）。
//   4) MergeTiny：把小于 min_tokens 的块并入同章节前一块，减少碎片。
//
// 复杂度：BuildSegments/RecursiveSplit 近似 O(文本长度)；HardSplit 对每个
// 切点做一次 token 计数（前缀二分），最坏 O(n log n)；MergePieces 每次合并
// 都会复制当前块（O(块大小)），整体 O(总 token 数 * 块数) 的常数级开销。
//
// 已知限制：
//   * CountApproxTokens 只认识 ASCII 与 CJK，其他文字（俄文/阿拉伯文/带重音
//     的拉丁字母）会被当成 0 token，可能导致整篇文本变成一块；
//   * overlap 是“字符级近似”，不保证等于模型 token 数；
//   * 页码来自 char_begin/char_end，overlap 部分可能把块起始页算到上一页。

// 去除首尾空白（空格、制表、换行等）。
std::string Trim(std::string s) {
    std::size_t b = 0, e = s.size();
    while (b < e && static_cast<unsigned char>(s[b]) <= ' ') ++b;
    while (e > b && static_cast<unsigned char>(s[e - 1]) <= ' ') --e;
    return s.substr(b, e - b);
}

// 极简 Markdown 标题识别："# "、"## " …… 最多 6 级。
bool AsHeading(std::string_view line, int& level, std::string& title) {
    std::size_t i = 0;
    while (i < line.size() && line[i] == '#') ++i;
    if (i >= 1 && i <= 6 && i < line.size() && line[i] == ' ') {
        level = static_cast<int>(i);
        title = Trim(std::string(line.substr(i + 1)));
        return true;
    }
    return false;
}

// 段落（或标题）级别的切分单元。begin/end 是在 Document::text 中的字节偏移。
struct Segment {
    std::string text;
    std::string section;
    std::size_t begin = 0;
    std::size_t end = 0;
};

// 合并的最小单元；begin/end 是在 Document::text 中的字节偏移。
// Piece 是 RecursiveSplit 的输出，通常远小于 target_tokens。
struct Piece {
    std::string text;
    std::string section;
    std::size_t begin = 0;
    std::size_t end = 0;
};

// 分隔符切分后的片段（偏移相对当前 text）。
struct Part {
    std::string text;
    std::size_t begin = 0;
    std::size_t end = 0;
};

// 把标题栈拼成 "第 2 章 > 2.1 安装" 这样的路径字符串。
std::string JoinSection(const std::vector<std::pair<int, std::string>>& stack) {
    std::string s;
    for (const auto& kv : stack) {
        if (!kv.second.empty()) {
            if (!s.empty()) s += " > ";
            s += kv.second;
        }
    }
    return s;
}

// 字节偏移 -> 页码（1-based）；doc.pages 为空时返回 0。
int32_t PageAt(const Document& doc, std::size_t offset) {
    if (doc.pages.empty()) return 0;
    std::size_t lo = 0, hi = doc.pages.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (static_cast<std::size_t>(doc.pages[mid].begin) <= offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return doc.pages.front().page;
    return doc.pages[lo - 1].page;
}

// 页码 -> 目录章节路径。假设 toc 已按文档顺序（页码递增）排列。
std::string SectionAtPage(const Document& doc, int32_t page) {
    if (doc.toc.empty() || page <= 0) return {};
    std::vector<std::pair<int, std::string>> stack;
    for (const TocEntry& e : doc.toc) {
        if (e.page <= 0) continue;
        if (e.page > page) break;
        while (!stack.empty() && stack.back().first >= e.level) stack.pop_back();
        stack.emplace_back(e.level, e.title);
    }
    return JoinSection(stack);
}

// 按分隔符切分（丢弃分隔符，trim 每段，去空），保留相对偏移。
std::vector<Part> SplitBySep(std::string_view text, std::string_view sep) {
    std::vector<Part> parts;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t found = text.find(sep, pos);
        const std::size_t stop = (found == std::string_view::npos) ? text.size() : found;
        std::size_t b = pos, e = stop;
        while (b < e && static_cast<unsigned char>(text[b]) <= ' ') ++b;
        while (e > b && static_cast<unsigned char>(text[e - 1]) <= ' ') --e;
        if (e > b) {
            parts.push_back({std::string(text.substr(b, e - b)), b, e});
        }
        if (found == std::string_view::npos) break;
        pos = found + sep.size();
    }
    return parts;
}

// 从字符串末尾向前取至多 max_chars 个 Unicode 码点，返回字节长度。
//
// 为什么需要它：overlap 的 tail 必须从 UTF-8 码点边界开始。如果直接用
// “末尾 N 个字节”，N 可能落在某个 3 字节汉字的中间，产生非法 UTF-8；
// 这样的 chunk 文本一旦被 nlohmann::json 序列化会抛异常（服务端会崩）。
std::size_t Utf8SuffixBytes(std::string_view s, std::size_t max_chars) {
    std::size_t i = s.size();
    std::size_t count = 0;
    while (i > 0 && count < max_chars) {
        --i;
        // 跳过续字节（10xxxxxx），停在当前码点的首字节。
        while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) --i;
        ++count;
    }
    return s.size() - i;
}

// 最后兜底：按 token 预算硬切（不破坏 UTF-8），尽量落在标点/空白后。
//
// 思路：以“每 token 至多 16 字节”为粗上界，二分查找不超过 budget 个
// token 的最长前缀；再在切点前半段内回退到最近的标点/空白；最后把切点
// 推到下一个码点边界。16 字节/ token 是保守上界（CJK 3B、ASCII 1B，
// 即使遇到异常文本也不会无限扫描）。
void HardSplit(std::string_view text, std::size_t budget, std::size_t base,
               const std::string& section, const ITokenCounter& counter,
               std::vector<Piece>& out) {
    const std::size_t n = text.size();
    const std::size_t target = std::max<std::size_t>(1, budget);
    const auto is_continuation = [](char c) {
        return (static_cast<unsigned char>(c) & 0xC0) == 0x80;
    };

    std::size_t start = 0;
    while (start < n) {
        // 以「每 token 最多 16 字节」为粗上界，二分找 ≤ target token 的最长前缀。
        // 注意：counter.Count 是近似 token 数；这里的 hi 只是防止二分越界，
        // 真正保证“不超预算”的是 counter.Count(mid) <= target 的判断。
        std::size_t lo = start + 1;
        const std::size_t cap = (target > (n - start) / 16) ? n : start + target * 16 + 1;
        std::size_t hi = std::min(n, cap);
        std::size_t best = start + 1;
        while (lo <= hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (counter.Count(text.substr(start, mid - start)) <= target) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }

        std::size_t end = best;
        // 尽量在标点/空白处断开（不早于半程，避免切得过碎）。
        for (std::size_t k = end; k > start + (end - start) / 2; --k) {
            const char c = text[k - 1];
            if (c == ' ' || c == '\n' || c == '.' || c == '!' || c == '?' || c == ';' || c == ',') {
                end = k;
                break;
            }
        }
        // 不要把多字节字符切成两半。
        while (end < n && is_continuation(text[end])) ++end;
        if (end <= start) end = start + 1;

        std::size_t b = start, e = end;
        while (b < e && static_cast<unsigned char>(text[b]) <= ' ') ++b;
        while (e > b && static_cast<unsigned char>(text[e - 1]) <= ' ') --e;
        if (e > b) {
            out.push_back({std::string(text.substr(b, e - b)), section, base + b, base + e});
        }
        start = end;
    }
}

// 递归切分：≤ target 直接返回；否则按 separators[idx] 切，逐段用下一级分隔符
// 递归；到最后一级仍超限则硬切。base 是 text[0] 在 Document::text 中的偏移。
void RecursiveSplit(std::string_view text, std::size_t base,
                    const std::vector<std::string>& seps, std::size_t idx,
                    const ChunkConfig& cfg, const ITokenCounter& counter,
                    const std::string& section, std::vector<Piece>& out) {
    if (counter.Count(text) <= cfg.target_tokens) {
        std::size_t b = 0, e = text.size();
        while (b < e && static_cast<unsigned char>(text[b]) <= ' ') ++b;
        while (e > b && static_cast<unsigned char>(text[e - 1]) <= ' ') --e;
        if (e > b) {
            out.push_back({std::string(text.substr(b, e - b)), section, base + b, base + e});
        }
        return;
    }
    if (idx >= seps.size()) {
        HardSplit(text, std::max<std::size_t>(1, cfg.target_tokens), base, section, counter, out);
        return;
    }
    for (const Part& part : SplitBySep(text, seps[idx])) {
        RecursiveSplit(part.text, base + part.begin, seps, idx + 1, cfg, counter, section, out);
    }
}

// 把 pieces 按目标大小带重叠地合并为块。
//
// 合并规则：
//   * 章节不同 → 立即 flush，绝不把上一章尾巴带进新章节（硬边界）；
//   * 同章节且合并后不超过 target_tokens → 直接追加；
//   * 同章节但会超限 → flush 当前块，然后用当前块末尾的 overlap 作为
//     下一块的前缀，再追加当前 piece。
//
// overlap 语义提醒：
//   cfg.overlap_tokens 本意是“token 数”，但这里按“字符数”近似实现
//   （Utf8SuffixBytes），因为分块器使用的是近似 token 计数器，且真正的
//   模型 tokenizer 不在这一层可用。对 CJK 来说 1 字≈1 token，误差不大；
//   对英文来说 32 个字符≈5~6 个单词，overlap 会比 32 token 小。
//
// 复杂度：每个 piece 只被追加一次；但 `cur + "\n\n" + p.text` 会临时复制
// 当前块，因此单个块越大，合并成本越高（块大小有 target_tokens 上界）。
void MergePieces(const std::vector<Piece>& pieces, const ChunkConfig& cfg,
                 const ITokenCounter& counter, std::vector<Chunk>& out) {
    std::string cur;
    std::string cur_section;
    std::size_t cur_begin = 0;
    std::size_t cur_end = 0;

    auto flush = [&]() {
        cur = Trim(cur);
        if (cur.empty()) return;
        Chunk c;
        c.text = cur;
        c.meta.section_path = cur_section;
        c.char_begin = static_cast<uint32_t>(cur_begin);
        c.char_end = static_cast<uint32_t>(cur_end);
        out.push_back(std::move(c));
        cur.clear();
    };

    for (const Piece& p : pieces) {
        if (cur.empty()) {
            cur = p.text;
            cur_section = p.section;
            cur_begin = p.begin;
            cur_end = p.end;
            continue;
        }
        const bool same_section = (p.section == cur_section);
        const std::size_t combined = counter.Count(cur + "\n\n" + p.text);
        if (!same_section) {
            // 章节是硬边界：不把上一章的尾部 overlap 带进新章节。
            flush();
            cur = p.text;
            cur_begin = p.begin;
            cur_end = p.end;
            cur_section = p.section;
            continue;
        }
        if (combined > cfg.target_tokens) {
            // 同一章节内的相邻块：取尾部 overlap_tokens 个“字符”作为下一块前缀。
            // Utf8SuffixBytes 保证 tail 从完整 UTF-8 码点开始，避免半个汉字。
            const std::size_t keep = Utf8SuffixBytes(cur, cfg.overlap_tokens);
            std::string tail = keep ? cur.substr(cur.size() - keep) : std::string();
            const std::size_t tail_begin =
                (keep && cur_end > keep) ? (cur_end - keep) : cur_begin;
            flush();
            cur = tail;
            cur_begin = tail.empty() ? p.begin : tail_begin;
            cur_end = p.end;
            if (!tail.empty()) cur += "\n\n";
            cur += p.text;
            cur_section = p.section;
            continue;
        }
        cur += "\n\n";
        cur += p.text;
        cur_end = p.end;
        cur_section = p.section;
    }
    flush();
}

// 把过小的块并入前一块。
//
// 只合并“同一章节”的相邻块；不同章节即使很小也保留（避免章节信息错位）。
// 合并后可能略超 target_tokens（最多 target + min_tokens），这是可接受的：
// 碎片块对检索伤害更大。
void MergeTiny(std::vector<Chunk>& chunks, std::size_t min_tokens,
               const ITokenCounter& counter) {
    if (chunks.empty()) return;
    std::vector<Chunk> merged;
    merged.reserve(chunks.size());
    for (auto& c : chunks) {
        const bool same_section =
            !merged.empty() && merged.back().meta.section_path == c.meta.section_path;
        if (!merged.empty() && same_section && counter.Count(c.text) < min_tokens) {
            merged.back().text += "\n\n";
            merged.back().text += c.text;
            merged.back().char_end = c.char_end;
        } else {
            merged.push_back(std::move(c));
        }
    }
    chunks.swap(merged);
}

// 解析文本为 Segment：按空行分段，识别标题并维护标题栈；记录原始偏移。
//
// 细节：
//   * 连续非空行属于同一段（段内保留换行）；
//   * Markdown 标题本身也是一个 Segment（标题文字会进入检索）；
//   * 标题层级用栈维护：遇到同级/更高级标题时弹栈，得到 “章 > 节” 路径；
//   * 这里不解析代码围栏，代码块里的 “#” 也可能被当成标题（已知限制）。
std::vector<Segment> BuildSegments(std::string_view text, const ChunkConfig& cfg) {
    std::vector<Segment> segs;
    std::vector<std::pair<int, std::string>> stack;  // (层级, 标题)
    std::string para;
    std::size_t para_begin = 0;

    auto flush_para = [&]() {
        std::size_t b = 0, e = para.size();
        while (b < e && static_cast<unsigned char>(para[b]) <= ' ') ++b;
        while (e > b && static_cast<unsigned char>(para[e - 1]) <= ' ') --e;
        if (e > b) {
            segs.push_back({para.substr(b, e - b), JoinSection(stack), para_begin + b,
                            para_begin + e});
        }
        para.clear();
    };

    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t nl = text.find('\n', pos);
        std::string_view line =
            nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        const std::size_t line_begin = pos;
        const std::size_t line_end = pos + line.size();

        int level = 0;
        std::string title;
        if (line.empty()) {
            flush_para();  // 空行 = 段落边界
        } else if (cfg.heading_aware && AsHeading(line, level, title)) {
            flush_para();
            while (!stack.empty() && stack.back().first >= level) stack.pop_back();
            stack.emplace_back(level, title);
            std::size_t b = 0, e = line.size();
            while (b < e && static_cast<unsigned char>(line[b]) <= ' ') ++b;
            while (e > b && static_cast<unsigned char>(line[e - 1]) <= ' ') --e;
            if (e > b) {
                segs.push_back({std::string(line.substr(b, e - b)), JoinSection(stack),
                                line_begin + b, line_begin + e});
            }
        } else {
            if (para.empty()) para_begin = line_begin;
            if (!para.empty()) para += '\n';
            para.append(line.data(), line.size());
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    flush_para();
    return segs;
}

// 字符近似 token 计数：ASCII 词=1、CJK 字=1。
class CharTokenCounter final : public ITokenCounter {
public:
    std::size_t Count(std::string_view text) const override { return CountApproxTokens(text); }
};

// 把 ASCII 转小写（只处理 A-Z，保留 UTF-8 字节）。
std::string AsciiLower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

// 根据章节标题 / 块首文本给 chunk 打「习题 / 答案 / 例题」标记。
// 仅作元数据，不参与排序；已有标记会保留（OR 语义）。
//
// 这是关键词启发式，误报/漏报都不可避免：
//   * 只检查章节路径 + 块首 256 字节；
//   * 英文 “example” 在普通正文中也会命中；
//   * 不做题号关联（习题与答案不会被绑定）。
// 若业务需要精确区分，应改为模型/规则可插拔的分类器。
void TagChunkFlags(Chunk& c) {
    const std::size_t head_len = std::min<std::size_t>(256, c.text.size());
    std::string scope = c.meta.section_path;
    scope += '\n';
    scope.append(c.text.data(), head_len);
    const std::string lower = AsciiLower(scope);

    const auto has = [&](std::initializer_list<std::string_view> needles) {
        for (const std::string_view n : needles) {
            if (lower.find(n) != std::string::npos) return true;
        }
        return false;
    };

    c.meta.is_exercise =
        c.meta.is_exercise || has({"习题", "练习", "exercises", "exercise", "problems", "problem"});
    c.meta.is_answer = c.meta.is_answer ||
                       has({"答案", "参考答案", "解答", "solutions", "solution", "answers",
                            "answer key"});
    c.meta.is_example =
        c.meta.is_example || has({"例题", "示例", "examples", "example"});
}

class RecursiveTextChunker final : public TextChunker {
public:
    RecursiveTextChunker() : counter_(MakeCharTokenCounter()) {}

    std::string_view name() const override { return "recursive"; }

    std::vector<Chunk> Split(const Document& doc, const ChunkConfig& cfg) const override {
        const std::vector<Segment> segments = BuildSegments(doc.text, cfg);

        // 1) 对超限段落按分隔符优先级递归下切，得到 ≤ target 的 pieces。
        std::vector<Piece> pieces;
        pieces.reserve(segments.size());
        for (const Segment& seg : segments) {
            if (counter_->Count(seg.text) <= cfg.target_tokens) {
                pieces.push_back({seg.text, seg.section, seg.begin, seg.end});
            } else {
                RecursiveSplit(seg.text, seg.begin, cfg.separators, 0, cfg, *counter_,
                               seg.section, pieces);
            }
        }

        // 2) 有 TOC 时，用「页 -> 章节」覆盖 Markdown 标题，并让章节成为硬边界。
        //    TOC 只精确到页：同一页上的多个条目会归到该页最后一个条目，
        //    因此章节边界在“一页多节”的 PDF 上可能偏粗。
        if (!doc.toc.empty()) {
            for (Piece& p : pieces) {
                const std::string s = SectionAtPage(doc, PageAt(doc, p.begin));
                if (!s.empty()) p.section = s;
            }
        }

        // 3) 合并（带重叠）-> 合并碎片。
        std::vector<Chunk> chunks;
        MergePieces(pieces, cfg, *counter_, chunks);
        MergeTiny(chunks, cfg.min_tokens, *counter_);

        // 4) 填充元信息、序号、页码。
        //    chunks[i].meta 先整体复制 doc.meta（含 attributes），再恢复
        //    MergePieces 计算出的 section_path；页码用块的首/末字符反查。
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const std::string section = chunks[i].meta.section_path;  // MergePieces 已设置
            chunks[i].seq = static_cast<uint32_t>(i);
            chunks[i].meta = doc.meta;  // 含 doc_id
            chunks[i].meta.section_path = section;
            if (!doc.pages.empty()) {
                const uint32_t first = chunks[i].char_begin;
                const uint32_t last =
                    chunks[i].char_end > first ? chunks[i].char_end - 1 : first;
                chunks[i].meta.page = PageAt(doc, first);
                chunks[i].meta.page_end = PageAt(doc, last);
            }
            TagChunkFlags(chunks[i]);
        }
        return chunks;
    }

private:
    std::unique_ptr<ITokenCounter> counter_;
};

}  // namespace

std::unique_ptr<ITokenCounter> MakeCharTokenCounter() {
    return std::make_unique<CharTokenCounter>();
}

std::unique_ptr<TextChunker> MakeRecursiveTextChunker() {
    return std::make_unique<RecursiveTextChunker>();
}

}  // namespace boji
