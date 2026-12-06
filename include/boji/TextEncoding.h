// 文本编码检测与转换（txt/md/csv 使用）。
//
// 策略（按用户决策）：
//   1. BOM：UTF-8 / UTF-16LE / UTF-16BE；
//   2. 无 BOM 时先严格校验 UTF-8；
//   3. 失败再用 uchardet 探测；
//   4. 用 iconv 转 UTF-8（glibc 自带；Windows 构建可只支持 UTF-8/UTF-16）；
//   5. 仍失败 → 明确报错，绝不静默乱码入库。
#pragma once

#include <string>
#include <string_view>

namespace boji {

// 严格 UTF-8 校验（拒绝 overlong、代理区、>U+10FFFF）。
bool IsValidUtf8(std::string_view text);

// 把原始字节转成 UTF-8。
// encoding 返回实际使用的编码（"UTF-8"/"UTF-16LE"/"GB18030"...）。
bool DecodeTextBytes(std::string_view bytes, std::string* out,
                     std::string* encoding, std::string* error = nullptr);

}  // namespace boji
