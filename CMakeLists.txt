cmake_minimum_required(VERSION 3.20)

project(BojiRag-cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
endif()

# 重型依赖按需开启，核心库在任何环境都可构建运行。设计说明见项目文档库。
option(BOJI_WITH_ONNX "链接 ONNX Runtime 做嵌入/重排" OFF)
option(BOJI_WITH_FAISS "链接 FAISS 做近似最近邻搜索" OFF)
option(BOJI_WITH_PDFIUM "链接 PDFium 做 PDF 文本抽取（需预编译包）" OFF)
option(BOJI_BUILD_TESTS "构建单元测试" ON)

# ---------------------------------------------------------------------------
# 第三方库（vendored：pugixml + miniz，均为宽松许可）
# 单独成库，避免把第三方告警混入核心代码。
# ---------------------------------------------------------------------------
set(BOJI_UCHARDET_SOURCES
  third_party/uchardet/CharDistribution.cpp
  third_party/uchardet/JpCntx.cpp
  third_party/uchardet/nsBig5Prober.cpp
  third_party/uchardet/nsCharSetProber.cpp
  third_party/uchardet/nsEUCJPProber.cpp
  third_party/uchardet/nsEUCKRProber.cpp
  third_party/uchardet/nsEUCTWProber.cpp
  third_party/uchardet/nsEscCharsetProber.cpp
  third_party/uchardet/nsEscSM.cpp
  third_party/uchardet/nsGB2312Prober.cpp
  third_party/uchardet/nsHebrewProber.cpp
  third_party/uchardet/nsLatin1Prober.cpp
  third_party/uchardet/nsMBCSGroupProber.cpp
  third_party/uchardet/nsMBCSSM.cpp
  third_party/uchardet/nsSBCSGroupProber.cpp
  third_party/uchardet/nsSBCharSetProber.cpp
  third_party/uchardet/nsSJISProber.cpp
  third_party/uchardet/nsUTF8Prober.cpp
  third_party/uchardet/nsUniversalDetector.cpp
  third_party/uchardet/uchardet.cpp
  third_party/uchardet/LangModels/LangArabicModel.cpp
  third_party/uchardet/LangModels/LangBulgarianModel.cpp
  third_party/uchardet/LangModels/LangDanishModel.cpp
  third_party/uchardet/LangModels/LangEsperantoModel.cpp
  third_party/uchardet/LangModels/LangFrenchModel.cpp
  third_party/uchardet/LangModels/LangGermanModel.cpp
  third_party/uchardet/LangModels/LangGreekModel.cpp
  third_party/uchardet/LangModels/LangHebrewModel.cpp
  third_party/uchardet/LangModels/LangHungarianModel.cpp
  third_party/uchardet/LangModels/LangRussianModel.cpp
  third_party/uchardet/LangModels/LangSpanishModel.cpp
  third_party/uchardet/LangModels/LangThaiModel.cpp
  third_party/uchardet/LangModels/LangTurkishModel.cpp
  third_party/uchardet/LangModels/LangVietnameseModel.cpp
)

add_library(boji_thirdparty STATIC
  third_party/pugixml/pugixml.cpp
  third_party/miniz/miniz.c
  third_party/sqlite/sqlite3.c
  third_party/utf8proc/utf8proc.c
  ${BOJI_UCHARDET_SOURCES}
)
target_include_directories(boji_thirdparty PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pugixml"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sqlite"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/utf8proc"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rapidcsv"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/uchardet"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)
# FTS5 与线程安全（sqlite3.c 单独编译为 C）
target_compile_definitions(boji_thirdparty PRIVATE
  SQLITE_ENABLE_FTS5
  SQLITE_THREADSAFE=1
)
# utf8proc 在 Windows 默认按 DLL 导入；本项目静态链接，必须让消费者也看到该宏。
target_compile_definitions(boji_thirdparty PUBLIC UTF8PROC_STATIC)
# sqlite3 需要线程与 dl（Linux）
find_package(Threads REQUIRED)
target_link_libraries(boji_thirdparty PUBLIC Threads::Threads)
if (UNIX)
  target_link_libraries(boji_thirdparty PUBLIC ${CMAKE_DL_LIBS})
endif()

# ---------------------------------------------------------------------------
# 核心库（boji_core）
# ---------------------------------------------------------------------------
add_library(boji_core STATIC
  src/MmapFile.cpp
  src/Tokenize.cpp
  src/Sha256.cpp
  src/TextChunker.cpp
  src/EmbedderHash.cpp
  src/EmbedderOnnx.cpp
  src/SentencePieceTokenizer.cpp
  src/RerankerOnnx.cpp
  src/VectorIndex.cpp
  src/FaissVectorIndex.cpp
  src/VectorStore.cpp
  src/Artifact.cpp
  src/TextEncoding.cpp
  src/DocumentParser.cpp
  src/DocumentParserCsv.cpp
  src/DocumentParserDocx.cpp
  src/Retriever.cpp
  src/Snippet.cpp
  src/SafePromptField.cpp
  src/Generator.cpp
  src/Rag.cpp
)
target_include_directories(boji_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(boji_core PRIVATE boji_thirdparty)
target_compile_options(boji_core PRIVATE -Wall -Wextra)

# iconv：glibc 自带；Windows 若没有则只支持 UTF-8/UTF-16（TextEncoding 会明确报错）。
find_package(Iconv QUIET)
if (Iconv_FOUND)
  target_compile_definitions(boji_core PRIVATE BOJI_HAVE_ICONV)
  target_link_libraries(boji_core PRIVATE Iconv::Iconv)
endif()

# 运行时库目录（用于可执行文件的 rpath，便于项目内自包含部署）
set(BOJI_RUNTIME_LIB_DIRS "")

if (BOJI_WITH_PDFIUM)
  # PDFium 预编译包：默认使用 vendored 路径，也可用 -DPDFium_DIR=... 覆盖。
  set(PDFium_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pdfium"
      CACHE PATH "PDFium 预编译包路径（含 PDFiumConfig.cmake）")
  find_package(PDFium REQUIRED)
  # PUBLIC：把 BOJI_WITH_PDFIUM 宏与 pdfium 依赖传给 CLI / 测试等使用者。
  target_compile_definitions(boji_core PUBLIC BOJI_WITH_PDFIUM)
  target_sources(boji_core PRIVATE src/DocumentParserPdf.cpp)
  target_link_libraries(boji_core PUBLIC pdfium)
  list(APPEND BOJI_RUNTIME_LIB_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pdfium/lib")
endif()

if (BOJI_WITH_ONNX)
  # 默认从项目内 third_party/ 查找；也可用 -Donnxruntime_DIR / -Dsentencepiece_DIR 覆盖。
  set(BOJI_ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
      CACHE PATH "ONNX Runtime 根目录（项目内 third_party/onnxruntime）")
  set(BOJI_SENTENCEPIECE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sentencepiece"
      CACHE PATH "SentencePiece 根目录（项目内 third_party/sentencepiece）")
  # 优先使用项目内的预编译/自建目录（没有 CMake config 也能工作）。
  if (EXISTS "${BOJI_ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h" AND
      EXISTS "${BOJI_ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
    add_library(onnxruntime::onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      IMPORTED_LOCATION "${BOJI_ONNXRUNTIME_ROOT}/lib/libonnxruntime.so"
      INTERFACE_INCLUDE_DIRECTORIES "${BOJI_ONNXRUNTIME_ROOT}/include")
  else()
    find_package(onnxruntime CONFIG REQUIRED
      HINTS "${BOJI_ONNXRUNTIME_ROOT}/lib/cmake/onnxruntime")
  endif()

  if (EXISTS "${BOJI_SENTENCEPIECE_ROOT}/include/sentencepiece_processor.h" AND
      EXISTS "${BOJI_SENTENCEPIECE_ROOT}/lib/libsentencepiece.so")
    add_library(sentencepiece::sentencepiece SHARED IMPORTED)
    set_target_properties(sentencepiece::sentencepiece PROPERTIES
      IMPORTED_LOCATION "${BOJI_SENTENCEPIECE_ROOT}/lib/libsentencepiece.so"
      INTERFACE_INCLUDE_DIRECTORIES "${BOJI_SENTENCEPIECE_ROOT}/include")
  else()
    find_package(sentencepiece CONFIG REQUIRED
      HINTS "${BOJI_SENTENCEPIECE_ROOT}/lib/cmake"
            "${BOJI_SENTENCEPIECE_ROOT}/lib/cmake/sentencepiece")
  endif()

  target_compile_definitions(boji_core PUBLIC BOJI_WITH_ONNX)
  target_link_libraries(boji_core PUBLIC onnxruntime::onnxruntime)
  target_link_libraries(boji_core PUBLIC sentencepiece::sentencepiece)
  list(APPEND BOJI_RUNTIME_LIB_DIRS
    "${BOJI_ONNXRUNTIME_ROOT}/lib"
    "${BOJI_SENTENCEPIECE_ROOT}/lib")
endif()

if (BOJI_WITH_FAISS)
  # FAISS（vcpkg 包 "faiss"；目标名随版本可能是 faiss::faiss 或 faiss）。
  find_package(faiss CONFIG REQUIRED)
  target_compile_definitions(boji_core PUBLIC BOJI_WITH_FAISS)
  if (TARGET faiss::faiss)
    target_link_libraries(boji_core PUBLIC faiss::faiss)
  else()
    target_link_libraries(boji_core PUBLIC faiss)
  endif()
endif()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
add_executable(boji apps/cli/Main.cpp)
target_link_libraries(boji PRIVATE boji_core)
if (BOJI_RUNTIME_LIB_DIRS)
  set_target_properties(boji PROPERTIES BUILD_RPATH "${BOJI_RUNTIME_LIB_DIRS}")
endif()

# ---------------------------------------------------------------------------
# RAG 服务（JSON-over-UDS / TCP；仅 Linux/Unix）
# ---------------------------------------------------------------------------
if (UNIX)
  add_executable(boji_ragd apps/ragd/Main.cpp)
  target_link_libraries(boji_ragd PRIVATE boji_core boji_thirdparty Threads::Threads)
  if (BOJI_RUNTIME_LIB_DIRS)
    set_target_properties(boji_ragd PROPERTIES BUILD_RPATH "${BOJI_RUNTIME_LIB_DIRS}")
  endif()
endif()

# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
if (BOJI_BUILD_TESTS)
  enable_testing()
  add_executable(boji_tests tests/RagTests.cpp)
  target_link_libraries(boji_tests PRIVATE boji_core boji_thirdparty)
  if (BOJI_RUNTIME_LIB_DIRS)
    set_target_properties(boji_tests PROPERTIES BUILD_RPATH "${BOJI_RUNTIME_LIB_DIRS}")
  endif()
  add_test(NAME rag_tests COMMAND boji_tests)
endif()
