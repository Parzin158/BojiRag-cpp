// 查询相关 snippet 生成。
//
// 契约：返回不超过 max_chars 个 Unicode 码点的窗口；优先围绕查询词，
// 找不到查询词时回退到文本开头。只用于 sources_json / UI 展示，
// 不改变 Hit::text（完整 chunk）。
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace boji {

std::string MakeSnippet(std::string_view text, std::string_view query,
                        std::size_t max_chars = 240);

}  // namespace boji
