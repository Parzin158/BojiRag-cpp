// ===========================================================================
// Rag.cpp — RagEngine / RagBuilder 的组装与生命周期
// ===========================================================================
//
// 阅读顺序：先看查询端 RagEngine::Open/Query，再看构建端 RagBuilder::Build。
// 详细流程图与不变量见下方“RagEngine / RagBuilder 实现”注释块。
#include "boji/Rag.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "boji/DocumentParser.h"
#include "boji/Sha256.h"

namespace boji {
namespace fs = std::filesystem;

// ===========================================================================
// RagEngine / RagBuilder 实现
// ===========================================================================
//
// 【查询端 RagEngine】
//   Open(dir, cfg):
//     VectorStore::Open（mmap 制品）
//       → 按 manifest 重建 Embedder（模型路径可被 cfg 覆盖）
//       → Retriever(store, embedder)
//       → 可选 Reranker
//   Query(query, opts):
//     Retriever::Retrieve（向量 + BM25 + RRF + 去冗余）
//       → 可选 Rerank
//       → Generator::Generate（只拼原文，不做 LLM 生成）
//
//   RagEngine 打开后不可变；Query/EmbedBatch 是 const，可被多个 worker 并发调用。
//   注意：manifest 里的 embedder 可能是构建机的绝对路径，部署时通常需要用
//   RagEngineConfig::embed_model / embed_tokenizer 覆盖。
//
// 【构建端 RagBuilder】
//   AddFile / AddChunks 只是入队，不解析/不向量化。
//   Build:
//     1) 每个 Document 分块；每个 PreChunkedDocument 直接转 Chunk
//     2) 扁平化并分配连续 chunk id [0, N)
//     3) 一次性批量向量化（内存中保存 N × dim 个 float）
//     4) 计算五维 kb_version
//     5) 写 artifact（可选的 FAISS 索引 + VectorStoreWriter）
//
//   构建期峰值内存 ≈ 文本 + N×dim×4B + 嵌入器；大语料需要分片构建（当前未实现）。
//
// 【kb_version 五维】
//   model_ver（模型/池化/前缀/max_length）
//   tokenizer_ver（SentencePiece 指纹）
//   chunker_ver（分块规则与参数）
//   doc_set_hash（标题 + attributes + 文本 + 页码/TOC）
//   fts_ver（FTS5 分词规则）
//   任一变化都必须整体重建；运行期只信任 manifest，不再重新计算大文件哈希。

// ---------------------------------------------------------------------------
// RagEngine —— 只读查询引擎
// ---------------------------------------------------------------------------

struct RagEngine::Impl {
    std::unique_ptr<VectorStore> store;
    std::unique_ptr<Embedder> embedder;
    std::unique_ptr<Retriever> retriever;
    std::unique_ptr<Reranker> reranker;  // 可选
    Generator generator;
};

RagEngine::RagEngine() : impl_(std::make_unique<Impl>()) {}
RagEngine::~RagEngine() = default;

const Manifest& RagEngine::manifest() const { return impl_->store->manifest(); }
std::string_view RagEngine::embedder_name() const { return impl_->embedder->name(); }
const VectorStore& RagEngine::store() const { return *impl_->store; }
const Retriever& RagEngine::retriever() const { return *impl_->retriever; }

std::unique_ptr<RagEngine> RagEngine::Open(const std::string& dir, std::string* error) {
    return Open(dir, RagEngineConfig{}, error);
}

std::unique_ptr<RagEngine> RagEngine::Open(const std::string& dir, const RagEngineConfig& cfg,
                                           std::string* error) {
    auto e = std::unique_ptr<RagEngine>(new RagEngine());

    VectorStore::OpenOptions store_options;
    store_options.sqlite_pool_size = cfg.store_sqlite_pool_size;
    store_options.sqlite_mmap_mb = cfg.store_sqlite_mmap_mb;
    e->impl_->store = VectorStore::Open(dir, store_options, error);
    if (!e->impl_->store) return nullptr;
    if (!cfg.expected_kb_version.empty() &&
        e->impl_->store->manifest().kb_version != cfg.expected_kb_version) {
        if (error) {
            *error = "kb_version 不匹配: manifest=" + e->impl_->store->manifest().kb_version +
                     " expected=" + cfg.expected_kb_version;
        }
        return nullptr;
    }

    // 依据制品清单重建嵌入器（名称、维度必须一致）；cfg 可覆盖模型路径。
    const Manifest& m = e->impl_->store->manifest();
    EmbedConfig ec;
    ec.dim = m.dim;
    ec.model = cfg.embed_model.empty() ? m.embedder : cfg.embed_model;
    ec.tokenizer = cfg.embed_tokenizer.empty() ? m.embed_tokenizer : cfg.embed_tokenizer;
    ec.max_length = cfg.embed_max_length > 0
                        ? cfg.embed_max_length
                        : (m.embed_max_length > 0 ? m.embed_max_length : 512);
    ec.query_prefix =
        cfg.embed_query_prefix.empty() ? m.embed_query_prefix : cfg.embed_query_prefix;
    ec.passage_prefix =
        cfg.embed_passage_prefix.empty() ? m.embed_passage_prefix : cfg.embed_passage_prefix;
    ec.pooling = cfg.embed_pooling.empty()
                     ? (m.embed_pooling.empty() ? "cls" : m.embed_pooling)
                     : cfg.embed_pooling;
    ec.intra_op_threads = cfg.embed_intra_op_threads;
    ec.inter_op_threads = cfg.embed_inter_op_threads;
    ec.batch = cfg.embed_batch_size > 0 ? cfg.embed_batch_size : 32;
    e->impl_->embedder = MakeEmbedder(ec, error);
    if (!e->impl_->embedder) return nullptr;
    if (e->impl_->embedder->dim() != m.dim) {
        if (error) *error = "嵌入器维度与制品不一致";
        return nullptr;
    }

    e->impl_->retriever = std::make_unique<Retriever>(*e->impl_->store, *e->impl_->embedder);

    // 可选重排器。
    if (!cfg.reranker.empty() && cfg.reranker != "none") {
        RerankConfig rc;
        rc.model = cfg.reranker;
        rc.tokenizer = cfg.reranker_tokenizer;
        rc.max_length = cfg.rerank_max_length;
        rc.batch = cfg.rerank_batch;
        e->impl_->reranker = MakeReranker(rc, error);
        if (!e->impl_->reranker) return nullptr;
    }

    e->impl_->generator = Generator(false);
    return e;
}

QueryResult RagEngine::Query(std::string_view query, const QueryOptions& opts) const {
    QueryResult r;
    r.hits = impl_->retriever->Retrieve(query, opts, &r.stats);
    if (opts.rerank && impl_->reranker) {
        r.hits = impl_->reranker->Rerank(query, r.hits, opts.top_k);
    }
    r.text = impl_->generator.Generate(r.hits);
    return r;
}

void RagEngine::EmbedBatch(const std::vector<std::string_view>& texts,
                           std::vector<float>& out) const {
    impl_->embedder->Embed(texts, out);
}

// ---------------------------------------------------------------------------
// RagBuilder —— 离线构建器
// ---------------------------------------------------------------------------

// 构建器的全部可变状态。Build 之后通常不再复用同一个 builder。
struct RagBuilder::Impl {
    RagConfig cfg;
    std::unique_ptr<DocumentParserRegistry> registry;
    std::vector<Document> docs;                  // 常规文档（含完整原文，构建后释放）
    std::vector<PreChunkedDocument> pre_chunked; // 已分块文档（跳过分块器）
    // 通过 SetDefaultAttributes / CLI --meta 设置的默认 metadata。
    // 合并优先级：默认值 < AddFile/AddChunks 显式传入 < 文档自身 attributes。
    std::map<std::string, std::string> default_attributes;
};

namespace {

// 制品 schema 版本。修改时同时进入 kb_version，避免未来 v4 与 v3
// 发布到同一个 artifact-<kb_version> 目录。
constexpr int kArtifactFormatVersion = 3;

// 把字符串按「8 字节大端长度 + 内容」追加到哈希，避免拼接歧义。
void HashString(Sha256& h, std::string_view s) {
    std::uint64_t n = s.size();
    std::uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = static_cast<std::uint8_t>(n >> ((7 - i) * 8));
    h.Update(len, sizeof(len));
    h.Update(s.data(), s.size());
}

bool HasOnnxPrefix(const std::string& model) { return model.rfind("onnx:", 0) == 0; }

std::string StripOnnxPrefix(const std::string& model) {
    return HasOnnxPrefix(model) ? model.substr(5) : model;
}

// 把 metadata map 按「key 有序」写入哈希，保证构建结果稳定。
//
// std::map 本身按 key 排序，因此遍历顺序确定；每个 key/value 前都加
// 8 字节大端长度，避免 ("ab","c") 与 ("a","bc") 拼出相同字节串。
void HashAttributes(Sha256& h, const std::map<std::string, std::string>& attributes) {
    HashString(h, std::to_string(attributes.size()));
    for (const auto& kv : attributes) {
        HashString(h, kv.first);
        HashString(h, kv.second);
    }
}

// 把 PreChunkedDocument 转为扁平的 chunk 列表；页码 / 标记直接来自调用方。
// 文档级 attributes 下发到每个 chunk，PreChunk::attributes 覆盖同名 key。
//
// 这里不做 token 校验、不做分块：调用方（大模型/外部工具）已经切好块，
// 我们只负责补齐 doc_id/title/source/seq 等构建期字段。
std::vector<Chunk> BuildPreChunkedBatch(const PreChunkedDocument& pre, DocId doc_id) {
    std::vector<Chunk> out;
    out.reserve(pre.chunks.size());
    uint32_t seq = 0;
    for (const PreChunk& pc : pre.chunks) {
        // 空文本块没有检索价值，且会让 FTS/ONNX 走无意义的空输入路径。
        if (pc.text.empty()) continue;
        Chunk c;
        c.meta.doc_id = doc_id;
        c.meta.title = pre.title;
        c.meta.source_path = pre.source;
        c.meta.attributes = pre.attributes;
        for (const auto& kv : pc.attributes) c.meta.attributes[kv.first] = kv.second;
        c.text = pc.text;
        c.seq = seq++;
        c.meta.section_path = pc.section_path;
        c.meta.page = pc.page;
        c.meta.page_end = pc.page_end;
        c.meta.is_exercise = pc.is_exercise;
        c.meta.is_answer = pc.is_answer;
        c.meta.is_example = pc.is_example;
        out.push_back(std::move(c));
    }
    return out;
}

}  // namespace

RagBuilder::RagBuilder(RagConfig cfg) : impl_(std::make_unique<Impl>()) {
    impl_->cfg = std::move(cfg);
    impl_->registry = MakeDefaultDocumentParserRegistry();
}
RagBuilder::~RagBuilder() = default;

// 登记一份已解析文档。
// doc_id 按“加入顺序”分配；直接调用 AddFile/AddDocument 时，顺序不同会改变
// doc_id 与 doc_set_hash。CLI 的 CollectInputs 会按路径排序，因此命令行构建
// 对同一批文件是可复现的；库调用方如需稳定版本，也应自行保证加入顺序。
void RagBuilder::AddDocument(Document doc) {
    doc.id = static_cast<DocId>(impl_->docs.size());
    doc.meta.doc_id = doc.id;
    // 默认 metadata 只补缺失的 key，文档自身属性优先。
    for (const auto& kv : impl_->default_attributes) doc.meta.attributes.emplace(kv.first, kv.second);
    impl_->docs.push_back(std::move(doc));
}

bool RagBuilder::AddFile(const std::string& path, std::string* error) {
    return AddFile(path, {}, error);
}

// 解析一个文件并登记；metadata 覆盖默认值，但不覆盖文档自身已有 key
// （这里用 operator[]，因此显式传入的值优先于默认值；AddDocument 再补默认值）。
//
// 注意：解析失败只返回 false，不会终止整个构建；CLI 目前只打印“跳过”，
// 因此坏文件会导致语料静默缺页。生产构建应统计失败文件数并决定是否失败。
bool RagBuilder::AddFile(const std::string& path,
                         const std::map<std::string, std::string>& metadata,
                         std::string* error) {
    // 解析交给 DocumentParser 注册表，各格式（txt/md/docx/pdf）自动路由。
    ParseResult r = impl_->registry->Parse(path);
    if (!r.ok()) {
        if (error) *error = r.error;
        return false;
    }
    for (const auto& kv : metadata) r.document.meta.attributes[kv.first] = kv.second;
    AddDocument(std::move(r.document));
    return true;
}

// 登记一份“已分块文档”。默认 metadata 只补缺失 key；
// 真正的 chunk 级合并发生在 Build → BuildPreChunkedBatch。
void RagBuilder::AddChunks(PreChunkedDocument doc) {
    for (const auto& kv : impl_->default_attributes) doc.attributes.emplace(kv.first, kv.second);
    impl_->pre_chunked.push_back(std::move(doc));
}

void RagBuilder::SetDefaultAttributes(std::map<std::string, std::string> attributes) {
    impl_->default_attributes = std::move(attributes);
}

// 执行完整构建。返回的 BuildStats 只有在 chunks > 0 时才代表成功；
// 任何一步失败都返回 stats（chunks == 0），调用方应据此判定失败。
//
// 重要：这里先把所有 chunk 文本与向量都放在内存里，再一次性写盘。
// 30k chunk/1024 维约 120MB 向量；1M chunk 约 4GB，当前实现不适合超大语料。
// 构建是单线程、一次性的：AddFile/AddChunks 只入队，Build 才真正执行
// “分块 → 批量嵌入 → 版本指纹 → 写制品”。高峰 RSS 约等于
// 全部 chunk 文本 + 全部向量（num_chunks × dim × 4B），大语料请分批/加内存。
//
// out_dir 可以是最终目录，也可以是 PublishArtifact 的临时目录；本函数只保证
// “写完并 Finalize”，是否发布、是否更新 CURRENT 由 CLI/调用方决定。
BuildStats RagBuilder::Build(const std::string& out_dir, std::string* error) {
    const auto t0 = std::chrono::steady_clock::now();
    BuildStats stats;

    auto embedder = MakeEmbedder(impl_->cfg.embed, error);
    if (!embedder) return stats;
    if (impl_->cfg.chunker != "recursive") {
        if (error) *error = "不支持的分块器: " + impl_->cfg.chunker;
        return stats;
    }
    if (impl_->cfg.index != "flat" && impl_->cfg.index != "hnsw") {
        if (error) *error = "不支持的索引类型: " + impl_->cfg.index;
        return stats;
    }
    std::unique_ptr<TextChunker> chunker = MakeRecursiveTextChunker();

    // ---- 1) 分块：每文档一个 batch，记录文档元数据 ----
    std::vector<std::vector<Chunk>> batches;
    std::vector<Metadata> doc_metas;
    batches.reserve(impl_->docs.size() + impl_->pre_chunked.size());
    doc_metas.reserve(batches.capacity());

    for (const Document& doc : impl_->docs) {
        batches.push_back(chunker->Split(doc, impl_->cfg.chunk));
        doc_metas.push_back(doc.meta);
    }
    DocId next_doc = static_cast<DocId>(doc_metas.size());
    for (const PreChunkedDocument& pre : impl_->pre_chunked) {
        batches.push_back(BuildPreChunkedBatch(pre, next_doc));
        Metadata m;
        m.doc_id = next_doc;
        m.title = pre.title;
        m.source_path = pre.source;
        m.attributes = pre.attributes;
        m.mime = "text/plain";
        doc_metas.push_back(std::move(m));
        ++next_doc;
    }

    // ---- 2) 扁平化并分配连续 id [0, N) ----
    std::size_t total = 0;
    for (const auto& batch : batches) total += batch.size();
    if (total == 0) {
        if (error) *error = "没有可写入的 chunk（输入为空或解析结果为空）";
        return stats;
    }
    std::vector<Chunk> chunks;
    chunks.reserve(total);
    for (auto& batch : batches) {
        for (Chunk& c : batch) {
            c.id = static_cast<ChunkId>(chunks.size());
            chunks.push_back(std::move(c));
        }
    }

    // ---- 3) 全部块批量向量化 ----
    std::vector<std::string_view> texts;
    texts.reserve(chunks.size());
    for (const Chunk& c : chunks) texts.push_back(c.text);
    std::vector<float> vectors;
    try {
        embedder->Embed(texts, vectors);
    } catch (const std::exception& e) {
        if (error) *error = std::string("向量化失败: ") + e.what();
        return stats;
    }
    const int dim = embedder->dim();
    if (dim <= 0 ||
        vectors.size() != chunks.size() * static_cast<std::size_t>(dim)) {
        if (error) *error = "嵌入输出尺寸异常";
        return stats;
    }

    // ---- 4) 版本指纹（kb_version 五维） ----
    // 这里只对“输入”做指纹：模型文件、tokenizer、分块参数、文档内容/属性。
    // 不包含 out_dir、构建时间、ingest_time 等运行环境信息，因此同样的输入
    // 重复构建应得到相同的 kb_version（但 doc_id/chunk_id 可能因文件顺序而变）。
    // model_ver / tokenizer_ver / chunker_ver / doc_set_hash 任一变化都必须重建。
    std::string model_sha = "hash";
    std::string tokenizer_sha = "none";
    // hash embedder 没有模型文件；这里带算法版本，避免实现变化后旧缓存/旧制品被复用。
    std::string model_ver = "hash-v2:" + std::to_string(dim);
    if (HasOnnxPrefix(impl_->cfg.embed.model)) {
        const std::string model_path = StripOnnxPrefix(impl_->cfg.embed.model);
        Sha256 model_hash;
        bool ok = Sha256UpdateFile(model_hash, model_path);
        const std::string data_path = model_path + ".data";
        std::error_code ec;
        if (fs::exists(data_path, ec)) ok = Sha256UpdateFile(model_hash, data_path) && ok;
        model_sha = ok ? model_hash.HexDigest() : "missing";
        model_ver = "onnx:" + model_sha;

        std::string tokenizer_path = impl_->cfg.embed.tokenizer;
        if (tokenizer_path.empty()) {
            tokenizer_path =
                (fs::path(model_path).parent_path() / "sentencepiece.bpe.model").string();
        }
        std::error_code tec;
        if (fs::exists(tokenizer_path, tec)) {
            tokenizer_sha = Sha256FileHex(tokenizer_path);
        }
    }
    // separators 会直接改变切分结果，必须进入 chunker_ver；否则库调用方
    // 修改分隔符后 kb_version 不变，检索/缓存会误以为制品仍可复用。
    // 默认分隔符继续写 seps=v1，保持既有制品 kb_version 不变；非默认值写
    // seps=v2:<sha256>，这样只让真正改过 separators 的构建换版本。
    static const std::vector<std::string> kDefaultSeparators = {
        "\n\n", "\n", "。", "！", "？", "；", "，"};
    std::string seps_ver = "v1";
    if (impl_->cfg.chunk.separators != kDefaultSeparators) {
        Sha256 sep_hash;
        HashString(sep_hash, std::to_string(impl_->cfg.chunk.separators.size()));
        for (const auto& sep : impl_->cfg.chunk.separators) HashString(sep_hash, sep);
        seps_ver = "v2:" + sep_hash.HexDigest();
    }
    const std::string chunker_ver =
        "recursive-toc-v1|parser=v2|seps=" + seps_ver +
        "|heading=" + std::string(impl_->cfg.chunk.heading_aware ? "1" : "0") +
        "|tokens=" + std::to_string(impl_->cfg.chunk.target_tokens) +
        "|overlap=" + std::to_string(impl_->cfg.chunk.overlap_tokens) +
        "|min=" + std::to_string(impl_->cfg.chunk.min_tokens) + "|flags=v1";

    // 池化 / 前缀 / 最大长度也会改变向量，必须纳入 model_ver。
    const std::string embed_params =
        "q=" + impl_->cfg.embed.query_prefix + "|p=" + impl_->cfg.embed.passage_prefix +
        "|pool=" + (impl_->cfg.embed.pooling.empty() ? "cls" : impl_->cfg.embed.pooling) +
        "|max=" + std::to_string(impl_->cfg.embed.max_length > 0 ? impl_->cfg.embed.max_length
                                                                : 512);
    model_ver += "|" + Sha256Hex(embed_params);

    // doc_set_hash：把文档顺序也纳入（按加入顺序遍历）。
    // 如果上层文件的加入顺序不稳定，kb_version 也会不稳定 → 触发无意义重建。
    Sha256 docs_hash;
    for (const Document& doc : impl_->docs) {
        HashString(docs_hash, doc.meta.title);
        HashString(docs_hash, doc.meta.source_path);
        HashAttributes(docs_hash, doc.meta.attributes);
        HashString(docs_hash, doc.text);
        // 页码 / TOC 也会影响 chunk 的 page/section 元数据，纳入指纹。
        for (const PageSpan& p : doc.pages) {
            HashString(docs_hash, std::to_string(p.page));
            HashString(docs_hash, std::to_string(p.begin));
            HashString(docs_hash, std::to_string(p.end));
        }
        for (const TocEntry& t : doc.toc) {
            HashString(docs_hash, std::to_string(t.level));
            HashString(docs_hash, t.title);
            HashString(docs_hash, std::to_string(t.page));
        }
    }
    for (const PreChunkedDocument& pre : impl_->pre_chunked) {
        HashString(docs_hash, pre.title);
        HashString(docs_hash, pre.source);
        HashAttributes(docs_hash, pre.attributes);
        for (const PreChunk& pc : pre.chunks) {
            // 与 BuildPreChunkedBatch 保持一致：空文本块不会进入制品，
            // 也不应影响 kb_version。
            if (pc.text.empty()) continue;
            HashString(docs_hash, pc.text);
            HashString(docs_hash, pc.section_path);
            HashString(docs_hash, std::to_string(pc.page));
            HashString(docs_hash, std::to_string(pc.page_end));
            HashString(docs_hash, std::to_string(static_cast<int>(pc.is_exercise)));
            HashString(docs_hash, std::to_string(static_cast<int>(pc.is_answer)));
            HashString(docs_hash, std::to_string(static_cast<int>(pc.is_example)));
            HashAttributes(docs_hash, pc.attributes);
        }
    }
    const std::string doc_set_hash = docs_hash.HexDigest();

    const std::string tokenizer_ver = tokenizer_sha == "none" ? "none" : "sp:" + tokenizer_sha;
    // kb_version 必须覆盖所有影响检索结果的构建维度：
    // model / tokenizer / chunker / doc_set / fts / index / format。
    // index_type 与 HNSW 参数不进入版本会导致 flat→hnsw 发布到同一个
    // artifact-<kb_version> 目录并被静默丢弃。
    const std::string fts_ver = "unicode-v2|unicode61";
    const std::string index_ver =
        "index=" + impl_->cfg.index + "|m=" + std::to_string(impl_->cfg.hnsw_m) +
        "|efc=" + std::to_string(impl_->cfg.hnsw_ef_construction) +
        "|format=" + std::to_string(kArtifactFormatVersion);
    const std::string kb_version =
        Sha256Hex(model_ver + "\n" + tokenizer_ver + "\n" + chunker_ver + "\n" +
                  doc_set_hash + "\n" + fts_ver + "\n" + index_ver);

    // ---- 5) 写制品 ----
    Manifest m;
    m.format_version = kArtifactFormatVersion;
    m.dim = dim;
    m.embedder = std::string(embedder->name());
    m.chunker = std::string(chunker->name());
    m.chunker_ver = chunker_ver;
    m.fts_ver = fts_ver;
    m.model_sha = model_sha;
    m.tokenizer_sha = tokenizer_sha;
    m.doc_set_hash = doc_set_hash;
    m.kb_version = kb_version;
    m.index_type = impl_->cfg.index;
    m.embed_query_prefix = impl_->cfg.embed.query_prefix;
    m.embed_passage_prefix = impl_->cfg.embed.passage_prefix;
    m.embed_pooling = impl_->cfg.embed.pooling.empty() ? "cls" : impl_->cfg.embed.pooling;
    m.embed_tokenizer = impl_->cfg.embed.tokenizer;
    m.embed_max_length = impl_->cfg.embed.max_length > 0 ? impl_->cfg.embed.max_length : 512;
    m.chunk_size = impl_->cfg.chunk.target_tokens;
    m.overlap = impl_->cfg.chunk.overlap_tokens;
    m.num_chunks = chunks.size();
    m.num_vectors = chunks.size();
    m.num_docs = doc_metas.size();

    // 写制品。注意 FAISS 索引先写、VectorStore 后写；两者任何一步失败
    // 都会留下不完整目录（manifest 未更新），调用方必须从干净目录重建。
    // 因此 CLI 的默认发布流程是：写到临时目录 → 成功后 PublishArtifact。
    auto writer = VectorStoreWriter::Create(out_dir, m, error);
    if (!writer) return stats;

    // 构建并保存 FAISS 索引（运行期优先使用 FAISS；未启用时回退到内置 flat）。
    if (!chunks.empty()) {
        const std::string faiss_path = (fs::path(out_dir) / "vectors.faiss").string();
        if (impl_->cfg.index == "hnsw") {
            if (!BuildFaissHnswIndex(vectors.data(), chunks.size(), dim, impl_->cfg.hnsw_m,
                                     impl_->cfg.hnsw_ef_construction, faiss_path, error)) {
                return stats;
            }
        }
#if defined(BOJI_WITH_FAISS)
        else if (impl_->cfg.index == "flat") {
            if (!BuildFaissFlatIndex(vectors.data(), chunks.size(), dim, faiss_path, error)) {
                return stats;
            }
        }
#endif
    }

    try {
        for (const Metadata& meta : doc_metas) writer->AddDocMeta(meta);
        for (const Chunk& c : chunks) {
            writer->AddChunk(c, vectors.data() + static_cast<std::size_t>(c.id) * dim);
        }
        if (!writer->Finalize(error)) return stats;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return stats;
    }

    stats.docs = doc_metas.size();
    stats.chunks = chunks.size();
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats.kb_version = kb_version;
    return stats;
}

}  // namespace boji
