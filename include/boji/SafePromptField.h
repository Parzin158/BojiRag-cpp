// 不可信元数据的 prompt/API 安全化。
//
// 知识库里的 book/section/attributes 来自文档，可能包含换行、控制字符或
// 行首 "["，如果直接拼进 [RETRIEVED] 头部，可以伪造新的 prompt 段落。
// 这里统一压成单行、去掉控制字符、转义 "["，并按 UTF-8 码点截断。
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace boji {

std::string SafePromptField(std::string_view text, std::size_t max_chars);

}  // namespace boji
