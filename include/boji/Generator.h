// 生成器：把检索结果输出为原始文本，由调用方自行组装成 context。
//
// 本项目不做 LLM 生成（第 6 步不在范围内），Generator 只负责把命中的
// 文本块整理成可直接拼接进提示词上下文的原始文本片段。
#pragma once

#include <string>
#include <vector>

#include "boji/Types.h"

namespace boji {

struct GeneratedText {
    // 每个命中块的原始文本片段（可按需附加来源标注）。
    std::vector<std::string> passages;

    // 用分隔符拼接成一段连续文本，便于调用方直接放入 context。
    std::string Render(const std::string& sep = "\n\n") const;
};

class Generator {
public:
    // include_source 为 true 时，每个片段前会附一行来源标注（标题 + 章节）。
    explicit Generator(bool include_source = false);

    GeneratedText Generate(const std::vector<Hit>& hits) const;

private:
    bool include_source_ = false;
};

}  // namespace boji
