// ===========================================================================
// Generator.cpp — 把检索命中拼装为 context
// ===========================================================================
//
// 这里刻意不做“生成”：RAG 只提供可追溯的原文片段，避免把模型幻觉混进
// 检索结果。Render() 只按分隔符拼接 passages；长度控制由调用方负责。
#include "boji/Generator.h"

#include <string>
#include <utility>
#include <vector>

namespace boji {

// 把多个 passage 用分隔符拼成一段文本；空 passages 返回空串。
// 注意：不在这里做长度截断/去重，调用方需要控制总上下文长度。
std::string GeneratedText::Render(const std::string& sep) const {
    std::string out;
    for (const std::string& p : passages) {
        if (!out.empty()) out += sep;
        out += p;
    }
    return out;
}

Generator::Generator(bool include_source) : include_source_(include_source) {}

GeneratedText Generator::Generate(const std::vector<Hit>& hits) const {
    GeneratedText g;
    g.passages.reserve(hits.size());
    for (const Hit& h : hits) {
        std::string p;
        if (include_source_) {
            p += "【来源: ";
            if (!h.book.empty()) p += h.book;
            if (!h.section_path.empty()) {
                if (!h.book.empty()) p += " - ";
                p += h.section_path;
            }
            p += "】\n";
        }
        // 1022 版不做父块回填：直接返回命中块的原文。
        // h.text 是 string_view；若它为空，data() 可能是 nullptr，
        // 直接 append(data, 0) 在标准上属于未定义行为，这里用空串兜底。
        if (!h.text.empty()) p.append(h.text.data(), h.text.size());
        g.passages.push_back(std::move(p));
    }
    return g;
}

}  // namespace boji
