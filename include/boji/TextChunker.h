// 文本分块：把长文档切分为文本块。
//
// 1022 版：章节（TOC）是硬边界，章节内按 target_tokens 递归切分；
// 不做父子分块，每个块独立检索。
//   1. 递归字符分块（RecursiveTextChunker）：按分隔符优先级递归下切。
//   2. TOC 章节：Document::toc 非空时，章节作为硬边界并写入 section_path。
//
// 算法概览（RecursiveTextChunker::Split）：
//   BuildSegments（按空行分段 + 识别 Markdown 标题，记录原始字节偏移）
//     → 超长段 RecursiveSplit（按 separators 逐级下切，最后 HardSplit 硬切）
//     → MergePieces（同章节内按 target_tokens 合并，块间带 overlap）
//     → MergeTiny（过小的块并入同章节前一块）
//     → 回填 doc.meta/page/page_end/flags
//
// 重要不变量：
//   * chunk.meta.section_path 是章节硬边界，跨章节绝不合并/不携带 overlap；
//   * char_begin/char_end 是 Document::text 的字节偏移，用于反查页码；
//   * token 数是近似值（CJK 字=1、ASCII 词=1），不是 bge-m3 的真实 token 数；
//   * overlap 目前按「字符近似」实现，不保证与模型 token 对齐。
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "boji/Types.h"

namespace boji {

// token 计数抽象：分块大小按 token 计。默认用字符近似（ASCII 词=1、CJK 字=1），
// 接入嵌入模型的 tokenizer 后可在不改变接口的前提下替换。
class ITokenCounter {
public:
    virtual ~ITokenCounter() = default;
    virtual std::size_t Count(std::string_view text) const = 0;
};

std::unique_ptr<ITokenCounter> MakeCharTokenCounter();

struct ChunkConfig {
    // 分隔符优先级，从左到右递减。
    std::vector<std::string> separators = {"\n\n", "\n", "。", "！", "？", "；", "，"};
    std::size_t target_tokens = 256;   // 目标块大小（1022 版）
    std::size_t overlap_tokens = 32;   // 前一块尾部带进下一块的 token 数
    std::size_t min_tokens = 20;       // 更小的块并入前一块
    bool heading_aware = true;         // 标题永远作为块边界
};

class TextChunker {
public:
    virtual ~TextChunker() = default;
    virtual std::string_view name() const = 0;

    // 将一份已归一化的文档切成有序的扁平块。Chunk::id 保持 kInvalidChunk，
    // 由构建器分配；每个 chunk 独立检索，没有父子关系。
    virtual std::vector<Chunk> Split(const Document& doc, const ChunkConfig& cfg) const = 0;
};

std::unique_ptr<TextChunker> MakeRecursiveTextChunker();

}  // namespace boji
