// 全流程共享的核心值类型。
//
// 这里的一切都刻意保持为「纯数据」结构：这些结构体会跨模块传递
// （DocumentParser -> TextChunker -> Embedder -> VectorStore -> Retriever），
// 同时也是离线构建器与只读运行时之间的契约。
//
// 数据流（构建期）：
//   DocumentParser 产出 Document{text, meta, pages, toc}
//          ↓ TextChunker
//   Chunk{text, meta, seq, char_begin/char_end}
//          ↓ RagBuilder 分配连续 id、批量向量化
//   VectorStoreWriter 落成 artifact（chunks.bin / chunks.idx / metadata.db）
//
// 数据流（查询期）：
//   QueryOptions{query 参数 + filters}
//          ↓ Retriever（向量 + BM25 + RRF + 去冗余）
//   Hit{text/section/page/flags/attributes 的只读视图或副本}
//
// 注意：Hit::text / book / source_path / section_path 是 string_view，
// 指向 VectorStore 的 mmap 区域；RagEngine 析构后立即失效。Hit::attributes
// 是按值拷贝的 map（来自 metadata.db），不依赖 mmap。
#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace boji {

using DocId = uint32_t;    // 文档编号
using ChunkId = uint32_t;  // 文本块编号

// 各编号空间通用的非法哨兵值。
inline constexpr DocId kInvalidDoc = 0xFFFFFFFFu;
inline constexpr ChunkId kInvalidChunk = 0xFFFFFFFFu;

// Chunk 级标记位（artifact 内以 uint32 存储）。
inline constexpr uint32_t kFlagExercise = 1u << 0;  // 习题 / 练习
inline constexpr uint32_t kFlagAnswer = 1u << 1;    // 答案 / 解答
inline constexpr uint32_t kFlagExample = 1u << 2;   // 例题

// 把 Metadata 中的三个标记编码为 artifact 使用的位图。
// 文档级元数据，在解析清洗阶段提取；chunk 级字段（page/page_end/flags）
// 在分块时由解析器 / 预分块输入填充，doc 级时保持默认值。
struct Metadata {
    DocId doc_id = kInvalidDoc;   // 所属文档编号（从 Chunk 移入，随块继承）
    std::string title;            // 标题；对书籍来说就是 book（文件名去后缀）
    std::string author;           // 作者
    std::string source_path;      // 磁盘上的原始文件路径
    std::string mime;             // 识别出的内容类型
    uint64_t file_size = 0;       // 文件大小（字节）
    int64_t mtime_unix = 0;       // 文件最后修改时间（Unix 秒）
    int64_t ingest_time_unix = 0; // 入库时间（Unix 秒）
    // 该块所属的标题层级，例如 "第 2 章 > 2.1 安装"。
    std::string section_path;
    // 业务方自定义元数据（通用 key/value，RAG 不解释其含义）。
    // 约定：
    //   1) 文档级 attributes 在构建时复制到该文档的每个 chunk；
    //   2) PreChunk::attributes 覆盖文档级同名 key；
    //   3) 值统一按字符串保存/比较（协议层的数字/布尔会被规范化成字符串）；
    //   4) 所有 attributes 都参与 doc_set_hash → 改 metadata 必须重建。
    std::map<std::string, std::string> attributes;
    // 以下为 chunk 级：PDF 物理页（1-based），doc 级时为 0。
    int32_t page = 0;             // 起始页
    int32_t page_end = 0;         // 结束页（跨页块时与 page 不同）
    bool is_exercise = false;     // 习题 / 练习块
    bool is_answer = false;       // 答案 / 解答块
    bool is_example = false;      // 例题块
};

inline uint32_t EncodeChunkFlags(const Metadata& m) {
    uint32_t f = 0;
    if (m.is_exercise) f |= kFlagExercise;
    if (m.is_answer) f |= kFlagAnswer;
    if (m.is_example) f |= kFlagExample;
    return f;
}

// 分页文档（目前是 PDF）中每页在 Document::text 里的字节区间。
struct PageSpan {
    int32_t page = 0;    // 1-based 物理页码
    uint32_t begin = 0;  // 起始字节偏移
    uint32_t end = 0;    // 结束字节偏移（不含）
};

// 目录 / 书签条目。PDF 解析器按文档顺序填充，page 为 1-based。
struct TocEntry {
    int level = 1;
    std::string title;
    int32_t page = 0;
};

// 一份已完成解析 + 归一化的文档。
// 注意：`text` 仅在构建期临时持有（解析产物，供分块使用），不持久化。
struct Document {
    DocId id = kInvalidDoc;
    std::string path;
    std::string text;          // 归一化后的纯文本（UTF-8、LF 换行）
    Metadata meta;
    // 分页与目录信息（PDF 使用；txt/md/docx 为空）。
    std::vector<PageSpan> pages;
    std::vector<TocEntry> toc;
};

// 分块器产出的一个检索单元。1022 版不做父子分块，每个 chunk 独立检索。
struct Chunk {
    ChunkId id = kInvalidChunk;
    uint32_t seq = 0;          // 在文档内的顺序，从 0 开始
    std::string text;
    Metadata meta;             // 继承自文档；page/page_end/flags 为 chunk 级
    uint32_t char_begin = 0;   // 在 Document::text 中的起始偏移
    uint32_t char_end = 0;     // 在 Document::text 中的结束偏移
    std::string keywords;      // 预留：关键词（当前未填充）
};

// 已分块输入（用于跳过分块，直接进入向量化等后续处理）。
struct PreChunk {
    std::string text;
    std::string section_path;  // 可选章节层级
    int32_t page = 0;          // 起始页（1-based；非 PDF 为 0）
    int32_t page_end = 0;      // 结束页
    bool is_exercise = false;
    bool is_answer = false;
    bool is_example = false;
    // chunk 级属性；覆盖文档级同名 key。
    std::map<std::string, std::string> attributes;
};

// 一份「已分块文档」：直接把若干块登记为文档的检索单元，跳过 DocumentParser
// 与 TextChunker。
struct PreChunkedDocument {
    std::string title;
    std::string source;        // 来源标识（如文件名 / URI）
    // 文档级属性；会下发到每个 chunk（chunk 级同名 key 优先）。
    std::map<std::string, std::string> attributes;
    std::vector<PreChunk> chunks;
};

// 单条检索结果。
//
// 生命周期：text/book/source_path/section_path 是零拷贝视图，指向
// VectorStore 的 mmap 区域，在所属 RagEngine 句柄存活期间有效；
// attributes 是拷贝（每个 hit 一次 SQL 查询，见 VectorStore::chunk_attributes）。
//
// 字段来源：
//   chunk_id/doc_id/page/page_end/flags  ← chunks.idx（定长、mmap/内存）
//   text/section_path                    ← chunks.bin + chunks.meta.txt
//   book/source_path                     ← docs 表
//   attributes                           ← chunk_meta 表（文档级 + chunk 级合并结果）
struct Hit {
    ChunkId chunk_id = kInvalidChunk;
    DocId doc_id = kInvalidDoc;
    float score = 0.0f;         // 融合后的最终得分
    float vector_score = 0.0f;  // 余弦相似度（未使用时为 0）
    float bm25_score = 0.0f;    // BM25 得分（未使用时为 0）
    std::string_view text;      // 块文本（零拷贝视图）
    std::string snippet;        // 查询相关窗口（≤240 字），用于 sources/UI
    std::string_view book;      // 书名 / 标题（= Metadata::title）
    std::string_view source_path;
    // 该 chunk 的通用元数据（文档级 + chunk 级合并后的结果）。
    std::map<std::string, std::string> attributes;
    int32_t page = 0;           // 起始页（1-based；非 PDF 为 0）
    int32_t page_end = 0;       // 结束页
    std::string_view section_path;
    bool is_exercise = false;
    bool is_answer = false;
    bool is_example = false;
};

// 一次查询的统计信息（用于“无答案”判断、阈值校准和排障）。
struct QueryStats {
    float best_vector_score = -1.0f;  // 阈值过滤前的最高向量分；-1 表示没有候选
    float best_bm25_score = -1.0f;    // 阈值过滤前的最高 BM25 分
    int vector_candidates = 0;        // 通过阈值并进入 RRF 的向量候选数
    int bm25_candidates = 0;          // 通过阈值并进入 RRF 的 BM25 候选数
    bool threshold_filtered = false;  // 有候选但全部低于阈值
    bool timed_out = false;           // deadline 到期（结果可能不完整）
    bool bm25_error = false;          // BM25/SQLite 查询失败（结果不完整）
    bool attributes_error = false;    // chunk_meta 批量读取失败（metadata 可能缺失）
};

inline std::uint64_t SteadyNowMs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
inline bool DeadlineExpired(std::uint64_t deadline_ms) {
    return deadline_ms != 0 && SteadyNowMs() >= deadline_ms;
}

// 每次查询的检索控制参数。
struct QueryOptions {
    int top_k = 10;
    int candidates = 100;       // 每个召回通道拉取的粗排候选数
    bool use_vector = true;     // 是否使用向量召回
    bool use_bm25 = true;       // 是否使用 BM25 关键词召回
    bool rerank = false;        // 预留字段；重排器落地前为空操作
    bool deduplicate = true;    // 是否去除冗余（近似重复/重叠块）
    float rrf_k = 60.0f;        // 倒数排名融合（RRF）常数
    // RRF 通道权重：默认 1:1；0 表示该通道不贡献融合分。
    // 用于按评测集校准 vector/BM25 的相对强弱（DESIGN_AUDIT B3）。
    float vector_weight = 1.0f;
    float bm25_weight = 1.0f;
    // 通道阈值：<0 关闭；作用在原始通道分数上（过滤后才编 RRF 排名）。
    // 默认 -1 保持库层向后兼容；ragd 会用自己的配置覆盖。
    float min_vector_score = -1.0f;
    float min_bm25_score = -1.0f;
    // 请求 deadline（steady_clock 毫秒，0=不启用）。Retriever 在阶段之间检查。
    std::uint64_t deadline_ms = 0;
    std::optional<DocId> filter_doc;  // 限制只在单个文档内检索（doc_id 只在单次构建内稳定）
    // 通用元数据过滤：所有条件 AND 等值匹配；任一 key 缺失视为整条不匹配。
    // 空 map = 不过滤。实现上会先查 chunk_meta 得到允许的 chunk 集合，
    // 再对向量做精确扫描、对 BM25 结果做后过滤（见 Retriever::Retrieve）。
    std::map<std::string, std::string> filters;
};

}  // namespace boji
