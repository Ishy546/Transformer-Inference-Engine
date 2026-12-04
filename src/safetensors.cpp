#include "safetensors.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

// ---- Minimal JSON parser (enough for safetensors headers) -------------------------

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> items;           // Array elements, or Object values
    std::vector<std::string> keys;     // Object keys (parallel to items)

    const Json* get(const std::string& key) const {
        for (size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == key) return &items[i];
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    Json parse() {
        Json v = value();
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("safetensors header JSON error at byte " + std::to_string(pos_) +
                                 ": " + msg);
    }
    void skip_ws() {
        while (pos_ < s_.size() && std::strchr(" \t\r\n", s_[pos_]) && s_[pos_] != '\0') ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) fail("unexpected end of input");
        return s_[pos_];
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++pos_;
    }

    Json value() {
        const char c = peek();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') {
            Json j;
            j.type = Json::Type::String;
            j.str = string();
            return j;
        }
        if (s_.compare(pos_, 4, "true") == 0) { pos_ += 4; Json j; j.type = Json::Type::Bool; j.boolean = true; return j; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; Json j; j.type = Json::Type::Bool; return j; }
        if (s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return Json{}; }
        return number();
    }

    Json object() {
        Json j;
        j.type = Json::Type::Object;
        expect('{');
        if (peek() == '}') { ++pos_; return j; }
        while (true) {
            if (peek() != '"') fail("expected object key");
            j.keys.push_back(string());
            expect(':');
            j.items.push_back(value());
            const char c = peek();
            ++pos_;
            if (c == '}') break;
            if (c != ',') fail("expected ',' or '}'");
        }
        return j;
    }

    Json array() {
        Json j;
        j.type = Json::Type::Array;
        expect('[');
        if (peek() == ']') { ++pos_; return j; }
        while (true) {
            j.items.push_back(value());
            const char c = peek();
            ++pos_;
            if (c == ']') break;
            if (c != ',') fail("expected ',' or ']'");
        }
        return j;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (c != '\\') { out.push_back(c); continue; }
            if (pos_ >= s_.size()) fail("bad escape");
            c = s_[pos_++];
            switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) fail("bad \\u escape");
                    const unsigned cp = std::stoul(s_.substr(pos_, 4), nullptr, 16);
                    pos_ += 4;
                    // Encode BMP code point as UTF-8 (surrogate pairs not needed for headers).
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: fail("unknown escape");
            }
        }
        return out;
    }

    Json number() {
        const char* begin = s_.c_str() + pos_;
        char* end = nullptr;
        const double d = std::strtod(begin, &end);
        if (end == begin) fail("unexpected character");
        pos_ += static_cast<size_t>(end - begin);
        Json j;
        j.type = Json::Type::Number;
        j.number = d;
        return j;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

}  // namespace

const Tensor<float>& SafeTensorsFile::at(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing tensor: " + name);
    return it->second;
}

SafeTensorsFile load_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);

    in.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);

    unsigned char len_bytes[8];
    if (file_size < 8 || !in.read(reinterpret_cast<char*>(len_bytes), 8))
        throw std::runtime_error(path + ": file too small to be safetensors");
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | len_bytes[i];  // little-endian
    if (header_len > file_size - 8) throw std::runtime_error(path + ": header length exceeds file");

    std::string header(header_len, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_len));
    const uint64_t data_start = 8 + header_len;
    const uint64_t data_size = file_size - data_start;

    const Json root = JsonParser(header).parse();
    if (root.type != Json::Type::Object) throw std::runtime_error(path + ": header is not an object");

    SafeTensorsFile out;
    for (size_t i = 0; i < root.keys.size(); ++i) {
        const std::string& name = root.keys[i];
        const Json& info = root.items[i];
        if (name == "__metadata__") {
            for (size_t m = 0; m < info.keys.size(); ++m) out.metadata[info.keys[m]] = info.items[m].str;
            continue;
        }
        const Json* dtype = info.get("dtype");
        const Json* shape = info.get("shape");
        const Json* offsets = info.get("data_offsets");
        if (!dtype || !shape || !offsets || offsets->items.size() != 2)
            throw std::runtime_error(path + ": malformed entry for " + name);
        if (dtype->str != "F32")
            throw std::runtime_error(path + ": tensor " + name + " has dtype " + dtype->str +
                                     " (only F32 is supported; export with float32)");

        std::vector<size_t> dims;
        for (const Json& d : shape->items) dims.push_back(static_cast<size_t>(d.number));
        const uint64_t begin = static_cast<uint64_t>(offsets->items[0].number);
        const uint64_t end = static_cast<uint64_t>(offsets->items[1].number);

        Tensor<float> t(dims);
        if (end < begin || end > data_size || (end - begin) != t.numel() * sizeof(float))
            throw std::runtime_error(path + ": bad data_offsets for " + name);
        in.seekg(static_cast<std::streamoff>(data_start + begin));
        in.read(reinterpret_cast<char*>(t.data), static_cast<std::streamsize>(end - begin));
        if (!in) throw std::runtime_error(path + ": truncated data for " + name);
        out.tensors.emplace(name, std::move(t));
    }
    return out;
}

void save_safetensors(const std::string& path, const SafeTensorsFile& file) {
    std::ostringstream h;
    h << "{";
    bool first = true;
    if (!file.metadata.empty()) {
        h << "\"__metadata__\":{";
        bool f2 = true;
        for (const auto& [k, v] : file.metadata) {
            h << (f2 ? "" : ",") << "\"" << json_escape(k) << "\":\"" << json_escape(v) << "\"";
            f2 = false;
        }
        h << "}";
        first = false;
    }
    uint64_t offset = 0;
    for (const auto& [name, t] : file.tensors) {
        if (!t.is_contiguous()) throw std::runtime_error("save_safetensors: non-contiguous " + name);
        const uint64_t nbytes = t.numel() * sizeof(float);
        h << (first ? "" : ",") << "\"" << json_escape(name) << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h << (i ? "," : "") << t.shape[i];
        h << "],\"data_offsets\":[" << offset << "," << offset + nbytes << "]}";
        offset += nbytes;
        first = false;
    }
    h << "}";
    std::string header = h.str();
    while (header.size() % 8 != 0) header.push_back(' ');  // align tensor data to 8 bytes

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    uint64_t len = header.size();
    unsigned char len_bytes[8];
    for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<unsigned char>((len >> (8 * i)) & 0xFF);
    out.write(reinterpret_cast<const char*>(len_bytes), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, t] : file.tensors)
        out.write(reinterpret_cast<const char*>(t.data),
                  static_cast<std::streamsize>(t.numel() * sizeof(float)));
}
