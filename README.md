# BojiRag-cpp

> 本地、只读、可嵌入的 C++20 RAG 检索服务。  
> A self-contained, read-only RAG retrieval engine and service in C++20.

**English overview.** BojiRag-cpp turns local documents into versioned, immutable
artifacts (chunks + vectors + SQLite FTS5 metadata), then serves hybrid
vector/BM25 retrieval over a small JSON protocol on Unix Domain Socket or TCP.
It is **not** an LLM and does not generate answers: it returns original passages
with stable metadata so your application can ground its own prompts.

---

## 特性

- **两阶段、可离线**：构建期解析/分块/向量化/写制品；运行期只读，热路径零写入。
- **混合召回**：向量（flat / FAISS HNSW）+ SQLite FTS5 BM25，RRF 融合后做近似去重。
- **章节感知分块**：识别 Markdown/Word 标题，按章节边界切分，再按 token 预算递归下切并保留 overlap。
- **自包含制品**：`CURRENT + artifact-<kb_version>/` 版本目录，含 `manifest.txt`、`checksums.txt`；发布时 fsync + rename + 原子更新，可回滚。
- **多格式输入**：`.txt/.md/.markdown/.text/.csv/.docx`；启用 PDFium 后支持 `.pdf`。
- **可插拔模型**：零依赖 `hash` 嵌入用于流程验证；`onnx:` 接入 bge-m3 / multilingual-e5；可选 cross-encoder 重排。
- **服务化**：JSON-over-UDS/TCP，4 字节大端分帧；固定 worker 池、有界队列、健康检查、热 `reload`。
- **只读并发**：查询侧共享 mmap + 只读 SQLite，`Query`/`EmbedBatch` 可被多线程并发调用。
- **运行环境**：Linux/Unix（POSIX mmap + socket）。Windows 开发建议使用 WSL2 或容器。

## 架构

```text
构建期（离线，单线程）
  txt / md / csv / docx / pdf
        │  DocumentParser：编码检测、字符/段落归一化
        ▼
  TextChunker：标题栈 + 章节边界 + 递归分块 + overlap
        │
        ▼
  Embedder：hash（零依赖）或 ONNX（bge-m3）
        │
        ▼
  VectorStoreWriter：chunks.bin / chunks.idx / vectors.bin + metadata.db(SQLite/FTS5)
        │
        ▼
  PublishArtifact：fsync → rename → 原子更新 CURRENT → 清理旧版本

查询期（只读，多线程）
  query ──► Embedder ──► VectorIndex（flat / HNSW） ─┐
    │                                                ├─► RRF 融合 + 去冗余
    └─────► SQLite FTS5 BM25 ────────────────────────┘
                                                     │
                                     可选 Reranker ──┤
                                                     ▼
                              Generator：拼接原文 passages（不做 LLM 生成）
```

| 模块 | 职责 | 头文件 |
|---|---|---|
| `DocumentParser` | 多格式解析、编码检测、文本归一化 | `include/boji/DocumentParser.h` |
| `TextChunker` | 章节边界 + token 预算分块 | `include/boji/TextChunker.h` |
| `Embedder` | hash / ONNX 向量化（输出已 L2 归一化） | `include/boji/Embedder.h` |
| `VectorIndex` | flat / FAISS 最近邻搜索 | `include/boji/VectorIndex.h` |
| `VectorStore` | 制品写入、mmap 只读读取、SQLite FTS5 | `include/boji/VectorStore.h` |
| `Retriever` | 混合召回、RRF、去冗余、metadata 过滤 | `include/boji/Retriever.h` |
| `Reranker` | 可选 cross-encoder 精排 | `include/boji/Reranker.h` |
| `Generator` | 把命中原文组装为 context | `include/boji/Generator.h` |
| `RagEngine` / `RagBuilder` | 对外的查询/构建入口 | `include/boji/Rag.h` |
| `Artifact` | 版本发布、CURRENT、checksums | `include/boji/Artifact.h` |

## 目录结构

```text
BojiRag-cpp/
├── apps/
│   ├── cli/            # boji：build / search / info / verify / selfcheck
│   └── ragd/           # boji_ragd：JSON-over-UDS/TCP 只读服务（仅 Unix）
├── include/boji/       # 公共头文件（稳定接口）
├── src/                # 实现
├── tests/              # C++ 冒烟测试（ctest）
├── scripts/            # 协议契约测试、压测、BM25 检查
├── config/             # ragd 示例配置（常规 / 低内存）
├── proto/              # gRPC 备选协议定义
├── samples/            # 小型示例语料
├── third_party/        # 内置源码依赖（许可证随目录保留）
├── .github/workflows/  # GitHub Actions：构建 + ctest
├── CMakeLists.txt
├── CMakePresets.json
├── vcpkg.json
├── LICENSE
└── README.md
```

模型权重与构建产物不提交；`models/`、`out/` 已在 `.gitignore` 中忽略。

## 快速开始

### 1. 环境

- CMake ≥ 3.20、C++20 编译器
- Linux 推荐 `build-essential cmake ninja-build`
- 运行环境为 POSIX（mmap + Unix socket）；Windows 请使用 WSL2 或 Docker

核心功能（hash 嵌入 + flat 索引 + FTS5）不依赖任何外部库，`third_party/`
已包含所需源码。

### 2. 最小构建（无 ONNX / FAISS / PDFium）

```bash
cmake -S . -B out/build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBOJI_BUILD_TESTS=ON
cmake --build out/build/release -j
ctest --test-dir out/build/release --output-on-failure
```

Windows（WSL2/Ubuntu）：

```bash
sudo apt install -y build-essential cmake ninja-build
cd /mnt/c/path/to/BojiRag-cpp
cmake -S . -B out/build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build/release -j
ctest --test-dir out/build/release --output-on-failure
```

也可以使用预设：

```bash
cmake --preset linux-release
cmake --build --preset linux-release -j
ctest --preset linux-release --output-on-failure
```

### 3. 构建知识库制品

```bash
# samples/ 内包含 txt / md / csv / docx 示例
./out/build/release/boji build ./samples ./out/demo \
  --chunk 256 --overlap 32

./out/build/release/boji info   ./out/demo
./out/build/release/boji verify ./out/demo
./out/build/release/boji search ./out/demo "混合检索" --k 3
```

`boji build` 默认使用 `--embed-model hash`（确定性词袋，仅用于流程验证）。
真实语义检索需要 ONNX 模型：

```bash
# 自行创建 models/bge-m3/，放入 model.onnx、model.onnx.data 与
# sentencepiece.bpe.model（目录已在 .gitignore 中忽略）
./out/build/release/boji build ./samples ./out \
  --embed-model onnx:./models/bge-m3/model_int8.onnx \
  --tokenizer   ./models/bge-m3/sentencepiece.bpe.model \
  --embed-batch 32 --intra-op 2
```

### 4. 启动检索服务

```bash
./out/build/release/boji_ragd \
  --artifact-root ./out \
  --endpoint uds:///tmp/bojirag.sock \
  --workers 2
```

或使用配置文件（推荐生产）：

```bash
cp config/ragd.example.json config/ragd.json
# 修改 artifactRoot / endpoint / 资源参数
./out/build/release/boji_ragd --config config/ragd.json
```

`--artifact-root` 读取 `<root>/CURRENT` 指向的当前版本；也可用 `--artifact`
直接指定某个 `artifact-<kb_version>` 目录。配置优先级：
**默认值 < JSON 文件 < 环境变量 < CLI**。

### 5. 调用协议

传输为 `4 字节大端长度 + UTF-8 JSON`。

请求：

```json
{"v":1,"id":1,"op":"search","params":{
  "query":"混合检索","top_k":3,"candidates":20,
  "use_bm25":true,"include_text":true
}}
```

成功响应：

```json
{"v":1,"id":1,"ok":true,"result":{
  "kb_version":"...","hits":[{"chunk_id":"...","text":"...","score":0.1}],
  "zero_hit":false,"stats":{}
}}
```

错误响应：

```json
{"v":1,"id":1,"ok":false,"code":"BAD_REQUEST","msg":"..."}
```

操作：`health`、`search`、`embed_batch`、`reload`。最小 Python 客户端：

```python
import json, socket, struct

def call(sock_path, req):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    body = json.dumps(req, ensure_ascii=False).encode()
    s.sendall(struct.pack(">I", len(body)) + body)

    def read_exact(n):
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    size = struct.unpack(">I", read_exact(4))[0]
    return json.loads(read_exact(size).decode())

print(call("/tmp/bojirag.sock", {
    "v": 1, "id": 1, "op": "search",
    "params": {"query": "混合检索", "top_k": 3,
               "candidates": 20, "use_bm25": True, "include_text": True},
}))
```

## 配置要点（ragd）

| 键 | 默认 | 说明 |
|---|---|---|
| `artifactRoot` | — | 发布根目录，读取 `CURRENT` |
| `endpoint` | `uds:///tmp/bojirag.sock` | UDS 或 `tcp://host:port` |
| `workers` | 2 | 推理 worker 数 |
| `maxConnections` | 8 | 最大客户端连接/reader 线程数 |
| `queueCapacity` | 16 | 任务队列条数 |
| `queueBytesMb` | 64 | 任务队列字节上限 |
| `maxFrameMb` | 16 | 单请求帧上限 |
| `requestTimeoutMs` | 4500 | 单请求超时 |
| `minVectorScore` / `minBm25Score` | 0 | 召回阈值 |
| `verifyChecksums` | false | 启动时全量校验（慢） |
| `intraOpThreads` / `interOpThreads` | 1 | ONNX 线程数 |
| `embedBatchSize` | 32 | 批量嵌入 |
| `sqlitePoolSize` / `sqliteMmapMb` | 2 / 64 | 只读 FTS5 连接池 |

低配 4C/4G 可直接使用 `config/ragd.lowmem.json`：`workers=2`、
`maxConnections=4`、`queueBytesMb=32`、`maxFrameMb=8`、`embedBatchSize=8`、
`sqliteMmapMb=32`。

## 可选能力

| 能力 | 开关 | 依赖放置 | 说明 |
|---|---|---|---|
| ONNX 嵌入/重排 | `-DBOJI_WITH_ONNX=ON` | `third_party/onnxruntime`、`third_party/sentencepiece` | bge-m3 / bge-reranker |
| FAISS HNSW | `-DBOJI_WITH_FAISS=ON` | vcpkg 或 `third_party/faiss` | 大规模向量索引 |
| PDF 解析 | `-DBOJI_WITH_PDFIUM=ON` | `third_party/pdfium` 或 `-DPDFium_DIR=` | 仅数字版 PDF，无 OCR |

```bash
cmake -S . -B out/build/full -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBOJI_WITH_ONNX=ON \
  -DBOJI_WITH_FAISS=ON \
  -DBOJI_WITH_PDFIUM=ON
```

也可以使用 `vcpkg.json` 安装可选依赖：

```bash
cmake -S . -B out/build/vcpkg -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
  -DBOJI_WITH_ONNX=ON -DBOJI_WITH_FAISS=ON
```

ONNX 模型需要 ONNX Runtime 与 SentencePiece C++ 库；PDFium 为可选预编译包，
不随仓库提交，放到 `third_party/pdfium` 或用 `-DPDFium_DIR=` 指定。

## 运行流程

- **构建知识库**：文件 → 解析/归一化 → 章节分块 → 向量化 → 写 artifact →
  `checksums` → 原子更新 `CURRENT`。
- **提供检索服务**：加载 `CURRENT` → mmap + SQLite FTS5 → 启动
  worker/health/control 线程 → 处理 `search/embed_batch/health/reload`。

## 测试

```bash
# C++ 冒烟测试：解析→分块→嵌入→写入→检索
ctest --test-dir out/build/release --output-on-failure

# 协议契约验收：启动临时 ragd，验证 health/search/filters/embed_batch/reload
python3 scripts/test_ragd_contract.py \
  --artifact ./out/demo \
  --ragd ./out/build/release/boji_ragd \
  --query "混合检索"

# 其他辅助脚本
python3 scripts/check_bm25.py --help
python3 scripts/stress_queue.py --help
```

测试覆盖点见 `tests/RagTests.cpp` 与 `scripts/` 下的脚本。

## 设计文档

本仓库只保留本 README。构建/服务时序图、协议契约、依赖部署、设计审阅与
测试验收文档由维护者在独立文档库中管理，不随代码仓库发布。

## 已知限制

- RAG 只返回原文与元数据；生成由调用方完成。
- 纯文本解析默认按 UTF-8；编码探测失败会明确报错，不会静默写入乱码。
- docx 处理 body 段落/表格、脚注/尾注与文本框；页眉/页脚默认跳过（可用 `BOJI_DOCX_HEADERS_FOOTERS=1` 开启）；批注不读取。
- PDF 依赖 PDFium 文本层，不做 OCR；扫描件会报错。
- 构建期所有 chunk 文本与向量都在内存中，超大语料会占用较高 RSS。
- `boji_ragd` 的 TCP 模式**没有 TLS/鉴权**；跨机部署请放在私网/网关后，或使用 UDS。
- 当前版本不支持动态批处理与父子分块。

## 第三方依赖

| 目录 | 许可证 | 用途 |
|---|---|---|
| `third_party/miniz` | MIT | docx zip |
| `third_party/nlohmann` | MIT | JSON |
| `third_party/pugixml` | MIT | docx XML |
| `third_party/rapidcsv` | BSD-3-Clause | CSV |
| `third_party/sqlite` | Public Domain | 元数据 + FTS5 |
| `third_party/uchardet` | MPL-1.1 / GPL-2.0 / LGPL-2.1 | 编码探测 |
| `third_party/utf8proc` | MIT | Unicode |

PDFium（BSD-3-Clause）、ONNX Runtime（MIT）、SentencePiece（Apache-2.0）、
FAISS（MIT）为可选依赖，不随仓库提交。

## License

本项目使用 [MIT License](LICENSE)。分发时请保留 `third_party/` 各目录内的
LICENSE/COPYING 文件。
