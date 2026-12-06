// ===========================================================================
// Retriever.cpp — 向量 + BM25 混合召回、RRF 融合与去冗余
// ===========================================================================
//
// 过滤在召回阶段生效（先算 allowed chunk 集合），再分别走向量/BM25。
// 完整步骤、复杂度与线程安全说明见下方“Retriever：混合召回 + RRF 融合”块。
#include "boji/Retriever.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "boji/DocumentParser.h"
#include "boji/Snippet.h"
#include "boji/Tokenize.h"
#include "boji/VectorIndex.h"

namespace boji {
namespace {

// ===========================================================================
// Retriever：混合召回 + RRF 融合
// ===========================================================================
//
// 一次 Retrieve 的完整流程：
//   query
//    ├─ EmbedQuery（向量通道；模型内部会加 query 前缀）
//    ├─ BuildMatchQuery（BM25 通道；bigram + ASCII 词）
//    ├─ 可选 metadata 硬过滤（先算 allowed 集合）
//    ├─ 两路各取 candidates 个候选（有过滤时 BM25 取全量再过滤）
//    ├─ RRF：score = Σ 1/(k + rank)
//    ├─ 去冗余：Jaccard ≥ 0.85 的近似重复块只留第一个
//    └─ 取 top_k，回填 text/book/page/section/flags/attributes
//
// 注意：这里没有“最低相关度阈值”。即使 query 与语料完全无关，只要
// candidates/top_k > 0，也会返回分数很低的块（向量 flat 总会给出 top-N）。
// Server 若需要“无答案”语义，必须自己设定分数阈值或改成本层支持 min_score。
// ===========================================================================

// 去冗余的相似度阈值：token 集 Jaccard 高于该值视为近似重复。
constexpr double kDedupJaccard = 0.85;

// 构造 FTS5 MATCH 查询串：使用与索引侧完全相同的 TokenizeForFts
// （CJK 相邻两字 bigram、ASCII 按词），去重后用 " OR " 连接。
// 每个 token 用双引号包住，避免 AND/OR/NOT/NEAR 被当成 FTS5 操作符。
//
// 已知召回缺口：索引侧对长度 ≥2 的 CJK run 只写 bigram，不写 unigram，
// 因此单字查询（如“行”）无法命中“行列式”这样的 3 字 run。要修复需在
// 索引侧同时写 unigram+bigram，或在查询侧扩展/前缀匹配。
//
// 另一个缺口：查询没有先做 NormalizeText（全角/零宽等），因此全角字符
// 不会与索引中的半角形式匹配。
std::string BuildMatchQuery(std::string_view query) {
    std::vector<std::string_view> tokens;
    TokenizeForFts(query, tokens);
    std::unordered_set<uint64_t> seen;
    std::string out;
    for (const std::string_view t : tokens) {
        if (!seen.insert(HashToken(t)).second) continue;
        if (!out.empty()) out += " OR ";
        out += '"';
        out.append(t.data(), t.size());
        out += '"';
    }
    return out;
}

// 两个文本的 token 集 Jaccard 相似度（用于去冗余）。
//
// Tokenize 同时产出 CJK unigram + bigram，因此对中文近似重复比较敏感；
// 但 32-token overlap（约 12% 块大小）远低于 0.85 阈值，所以相邻重叠块
// 不会被去重——top_k 中可能同时出现同一段落的相邻块。
double TokenJaccard(std::string_view a, std::string_view b) {
    std::vector<std::string_view> ta, tb;
    Tokenize(a, ta);
    Tokenize(b, tb);
    std::unordered_set<uint64_t> sa, sb;
    sa.reserve(ta.size() * 2);
    sb.reserve(tb.size() * 2);
    for (const auto& t : ta) sa.insert(HashToken(t));
    for (const auto& t : tb) sb.insert(HashToken(t));
    if (sa.empty() || sb.empty()) return 0.0;

    std::size_t inter = 0;
    for (const uint64_t x : sa) {
        if (sb.count(x)) ++inter;
    }
    const double uni = static_cast<double>(sa.size() + sb.size() - inter);
    return uni > 0.0 ? static_cast<double>(inter) / uni : 0.0;
}

// 最长“a 的后缀 == b 的前缀”字节数（KMP prefix function，O(|a|+|b|)）。
// 用于识别 chunker 产生的相邻 overlap：32-token overlap 通常低于 Jaccard
// 阈值，但会在块边界形成一段完全相同的前后缀。
std::size_t BoundaryOverlapBytes(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return 0;
    std::string s;
    s.reserve(b.size() + 1 + a.size());
    s.append(b);
    s.push_back('\0');  // UTF-8 文本不含 NUL，作为分隔符
    s.append(a);

    std::vector<std::size_t> pi(s.size(), 0);
    for (std::size_t i = 1; i < s.size(); ++i) {
        std::size_t j = pi[i - 1];
        while (j > 0 && s[i] != s[j]) j = pi[j - 1];
        if (s[i] == s[j]) ++j;
        pi[i] = j;
    }
    return pi.back();
}

}  // namespace

struct Retriever::Impl {
    const VectorStore* store = nullptr;
    const Embedder* embedder = nullptr;
};

Retriever::Retriever(const VectorStore& store, const Embedder& embedder)
    : impl_(std::make_unique<Impl>()) {
    impl_->store = &store;
    impl_->embedder = &embedder;
}

Retriever::~Retriever() = default;

std::vector<Hit> Retriever::Retrieve(std::string_view query, const QueryOptions& opts,
                                     QueryStats* stats) const {
    const Impl& im = *impl_;
    const VectorStore& store = *im.store;
    const std::size_t n = store.chunk_count();
    QueryStats local_stats;
    QueryStats& st = stats ? *stats : local_stats;
    st = QueryStats{};
    const auto expired = [&] {
        if (DeadlineExpired(opts.deadline_ms)) {
            st.timed_out = true;
            return true;
        }
        return false;
    };
    if (expired()) return {};
    // 每个通道先取 candidates 个候选，RRF 融合后最终只返回 top_k 个。
    // 库层也要有上限：ragd 已 clamp，但直接调用 RagEngine 的代码可能传入
    // 极大值，导致 cand.reserve / hits 分配失控。
    constexpr int kMaxTopK = 1000;
    constexpr int kMaxCandidates = 10000;
    const int candidates = std::min(std::max(1, opts.candidates), kMaxCandidates);
    const int top_k = std::min(std::max(0, opts.top_k), kMaxTopK);
    const float rrf_k = std::max(0.001f, opts.rrf_k);
    float vector_weight = std::max(0.0f, opts.vector_weight);
    float bm25_weight = std::max(0.0f, opts.bm25_weight);
    // 两路权重都为 0 时没有可比较的融合分，回退到等权，避免随机排序。
    if (vector_weight == 0.0f && bm25_weight == 0.0f) {
        vector_weight = 1.0f;
        bm25_weight = 1.0f;
    }
    if (top_k == 0) return {};

    // 查询归一化：与文档侧共用字符级规则（全角/零宽/CRLF），但不去重段落。
    // 必须在分词/EmbedQuery 之前做，否则全角查询会与索引不一致。
    std::string normalized_query(query);
    NormalizeChars(normalized_query);
    if (normalized_query.empty()) return {};
    const std::string_view q(normalized_query);

    // 融合候选集：按块编号聚合两路的得分与排名。
    struct Cand {
        float v = 0.0f;   // 向量得分
        float b = 0.0f;   // BM25 得分
        int vr = -1;      // 向量排名
        int br = -1;      // BM25 排名
        float fused = 0.0f;
    };
    std::unordered_map<uint32_t, Cand> cand;
    cand.reserve(static_cast<std::size_t>(candidates) * 2);

    // 过滤器：在召回阶段生效。通用 metadata filters 是硬过滤（AND 等值）；
    // 向量走精确暴力扫描，BM25 拉全量命中后再过滤，避免「先召回再过滤」导致候选不足。
    //
    // 缺失 key 的语义：FilterChunks 返回空集合 → 这里直接返回空结果。
    // 这与 SQL 的 “WHERE key=... AND ...” 语义一致，不会退化成“不过滤”。
    const bool has_attr_filter = !opts.filters.empty();
    std::unordered_set<ChunkId> allowed_attrs;
    if (has_attr_filter) {
        const auto ids = store.FilterChunks(opts.filters);
        allowed_attrs.reserve(ids.size() * 2);
        allowed_attrs.insert(ids.begin(), ids.end());
        if (allowed_attrs.empty()) return {};  // 任一 key 缺失 → 无匹配
    }
    const bool has_filter = opts.filter_doc.has_value() || has_attr_filter;
    bool vector_passed_threshold = false;
    bool bm25_passed_threshold = false;
    const auto allowed = [&](uint32_t chunk) {
        if (opts.filter_doc && store.chunk_doc(chunk) != *opts.filter_doc) return false;
        if (has_attr_filter && allowed_attrs.find(chunk) == allowed_attrs.end()) return false;
        return true;
    };

    // --- 向量召回 ---
    // 权重为 0 表示该通道完全不参与（包括候选），否则 0 分候选会在
    // active 通道命中不足 top_k 时被返回，违背“关闭通道”的语义。
    if (opts.use_vector && n > 0 && vector_weight > 0.0f) {
        if (expired()) return {};
        std::vector<float> qvec;
        im.embedder->EmbedQuery(q, qvec);
        if (expired()) return {};
        // 查询向量必须与索引维度一致，否则跳过向量召回（避免空向量越界）。
        if (qvec.size() == static_cast<std::size_t>(store.vectors().dim())) {
            std::vector<Neighbor> neighbors;
            if (has_filter) {
                store.SearchVectorsFiltered(qvec.data(), candidates, allowed, neighbors);
            } else {
                store.vectors().Search(qvec.data(), candidates, neighbors);
            }
            int rank = 0;
            for (const Neighbor& nb : neighbors) {
                if (nb.score > st.best_vector_score) st.best_vector_score = nb.score;
                if (opts.min_vector_score >= 0.0f && nb.score <= opts.min_vector_score) continue;
                vector_passed_threshold = true;
                if (!allowed(nb.id)) continue;
                Cand& c = cand[nb.id];
                c.v = nb.score;
                c.vr = rank++;
                ++st.vector_candidates;
            }
        }
    }

    // --- BM25 召回（FTS5，CJK bigram） ---
    if (expired()) return {};
    if (opts.use_bm25 && n > 0 && bm25_weight > 0.0f) {
        const std::string match = BuildMatchQuery(q);
        std::vector<std::pair<uint32_t, float>> bm25;
        const int bm25_limit =
            has_filter ? static_cast<int>(std::min<std::size_t>(n, 1000000)) : candidates;
        std::string bm25_error;
        store.SearchBM25(match, bm25_limit, bm25, &bm25_error);
        if (!bm25_error.empty()) st.bm25_error = true;
        int rank = 0;
        for (const auto& kv : bm25) {
            if (kv.second > st.best_bm25_score) st.best_bm25_score = kv.second;
            if (opts.min_bm25_score >= 0.0f && kv.second <= opts.min_bm25_score) continue;
            bm25_passed_threshold = true;
            if (!allowed(kv.first)) continue;
            Cand& c = cand[kv.first];
            c.b = kv.second;
            c.br = rank++;
            ++st.bm25_candidates;
            if (rank >= candidates) break;
        }
    }

    // 如果两路都有原始候选，但全部被阈值过滤，标记 threshold_filtered。
    // 只有“确实有分数通过阈值、但最终没有被任何通道接纳”才标记为阈值过滤；
    // 元数据过滤掉全部候选不应误报成阈值问题。
    if (cand.empty() && !vector_passed_threshold && !bm25_passed_threshold &&
        (st.best_vector_score >= 0.0f || st.best_bm25_score >= 0.0f) &&
        ((opts.min_vector_score >= 0.0f && opts.use_vector) ||
         (opts.min_bm25_score >= 0.0f && opts.use_bm25))) {
        st.threshold_filtered = true;
    }
    if (expired()) return {};

    // --- 倒数排名融合（RRF）---
    // 两路排名越高，融合分越高；单一通道也能独立工作。
    // 这里两路等权（没有 vector/BM25 权重），也没有按分数归一化；
    // 若后续发现 BM25 噪声大，可在此加入权重或按通道校准。
    for (auto& kv : cand) {
        Cand& c = kv.second;
        if (c.vr >= 0) {
            c.fused += vector_weight / (rrf_k + static_cast<float>(c.vr + 1));
        }
        if (c.br >= 0) {
            c.fused += bm25_weight / (rrf_k + static_cast<float>(c.br + 1));
        }
    }

    std::vector<std::pair<uint32_t, Cand>> ordered(cand.begin(), cand.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.second.fused > b.second.fused; });

    // --- 去冗余 ---
    // 按融合排名遍历，跳过与已保留结果 token 高度重合（近似重复）的块。
    // 只比较文本，不区分 doc/book；不同书里的相同段落可能被误去重。
    // 复杂度 O(K^2 * L)，K 为候选数（通常 20~100），L 为文本长度。
    std::vector<std::pair<uint32_t, Cand>> deduped;
    deduped.reserve(ordered.size());
    if (opts.deduplicate) {
        struct KeptText {
            ChunkId id;
            std::string_view text;
        };
        std::vector<KeptText> kept;
        kept.reserve(static_cast<std::size_t>(top_k));
        for (const auto& kv : ordered) {
            const ChunkId cid = kv.first;
            const std::string_view text = store.chunk_text(cid);
            const DocId did = store.chunk_doc(cid);
            const uint32_t seq = store.chunk_seq(cid);
            bool redundant = false;
            for (const KeptText& k : kept) {
                if (TokenJaccard(k.text, text) >= kDedupJaccard) {
                    redundant = true;
                    break;
                }
                if (store.chunk_doc(k.id) != did) continue;
                const uint32_t kseq = store.chunk_seq(k.id);
                const uint32_t seq_diff = kseq > seq ? kseq - seq : seq - kseq;
                if (seq_diff != 1) continue;
                // 相邻块：只有边界确实有较长重叠时才抑制，避免误伤
                // 同一文档中正常相邻但内容不同的两个块。
                const std::size_t overlap =
                    std::max(BoundaryOverlapBytes(k.text, text),
                             BoundaryOverlapBytes(text, k.text));
                const std::size_t min_len = std::min(k.text.size(), text.size());
                if (min_len > 0 && overlap >= 24 && overlap * 20 >= min_len) {
                    redundant = true;
                    break;
                }
            }
            if (!redundant) {
                deduped.push_back(kv);
                kept.push_back({cid, text});
                // 已经凑够 top_k，后续候选不会再进入结果；提前结束，
                // 避免把 O(K^2) 的去重比较做满整个候选集。
                if (static_cast<int>(deduped.size()) >= top_k) break;
            }
        }
    } else {
        deduped = ordered;
    }

    if (expired()) return {};
    if (static_cast<int>(deduped.size()) > top_k) {
        deduped.resize(static_cast<std::size_t>(top_k));
    }

    // 组装结果：文本等字段直接从 mmap 取视图，零拷贝。
    // attributes 需要访问 SQLite（chunk_meta），每个 hit 一次查询；
    // 这是 top_k 级的 N+1，top_k 很大时应改为批量查询。
    std::vector<ChunkId> final_ids;
    final_ids.reserve(deduped.size());
    for (const auto& kv : deduped) final_ids.push_back(kv.first);
    std::string attr_error;
    auto attr_maps = store.chunk_attributes_batch(final_ids, &attr_error);
    if (!attr_error.empty()) st.attributes_error = true;

    std::vector<Hit> hits;
    hits.reserve(deduped.size());
    std::size_t attr_idx = 0;
    for (const auto& kv : deduped) {
        const ChunkId cid = kv.first;
        const DocId did = store.chunk_doc(cid);
        const Metadata& dm = store.doc_meta(did);
        Hit h;
        h.chunk_id = cid;
        h.doc_id = did;
        h.score = kv.second.fused;
        h.vector_score = kv.second.v;
        h.bm25_score = kv.second.b;
        h.text = store.chunk_text(cid);
        h.snippet = MakeSnippet(h.text, normalized_query);
        h.book = dm.title;
        h.source_path = dm.source_path;
        if (attr_idx < attr_maps.size()) h.attributes = std::move(attr_maps[attr_idx]);
        ++attr_idx;
        h.page = store.chunk_page(cid);
        h.page_end = store.chunk_page_end(cid);
        h.section_path = store.chunk_section(cid);
        const uint32_t flags = store.chunk_flags(cid);
        h.is_exercise = (flags & kFlagExercise) != 0;
        h.is_answer = (flags & kFlagAnswer) != 0;
        h.is_example = (flags & kFlagExample) != 0;
        hits.push_back(std::move(h));
    }
    return hits;
}

}  // namespace boji
