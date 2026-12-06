// 轻量文本分词器，供 BM25 索引与回退（hash）嵌入器共用。
//
// 设计说明：
//   * 不依赖任何外部库，因此在接入真实模型之前整条流水线即可运行。
//   * `Tokenize`：ASCII 词 + CJK unigram + 相邻 bigram，供 hash 嵌入/去冗余。
//   * `TokenizeForFts`：**FTS5 专用**，CJK 用相邻 bigram（单字 run 保留单字），
//     ASCII 按词；索引与查询必须使用同一函数。`fts_ver` 会写入 kb_version。
//   * 返回的 string_view 直接指向输入缓冲区，调用方必须保证其生命周期。
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace boji {

void Tokenize(std::string_view text, std::vector<std::string_view>& out);

// FTS5 专用：CJK 相邻两字一个 token（单字保留单字），ASCII 连续字母/数字一个 token。
void TokenizeForFts(std::string_view text, std::vector<std::string_view>& out);

// 大小写不敏感的 FNV-1a 哈希，用作紧凑的 token id。
uint64_t HashToken(std::string_view tok);

// 近似 token 计数：ASCII 字母/数字连串计 1 token，CJK 单字计 1 token，
// 标点/空白忽略。用于分块按 token 预算估算；接入真实 tokenizer 后可替换。
std::size_t CountApproxTokens(std::string_view text);

// FTS5 索引/查询字符串：TokenizeForFts 后以空格拼接。
std::string FtsTokenString(std::string_view text);

}  // namespace boji
