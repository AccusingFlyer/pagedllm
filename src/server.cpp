// pagedllm_server --model DIR [--host 127.0.0.1] [--port 8000] [--precision fp16]
//   [--tensor-core-rows N] [--max-sequences 32] [--max-rows N] [--max-length 4096] [--num-blocks N]
//
// OpenAI-style HTTP API:
//   POST /v1/completions        prompt is text or an array of token IDs
//   POST /v1/chat/completions   text messages
//   GET  /v1/models, /health
// Supported fields: max_tokens, temperature, seed, stream, ignore_eos. A field that would
// change the output but is not supported is an error, never silently ignored.
#include <httplib.h>

#include <chrono>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>

#include "pagedllm/json.h"
#include "pagedllm/service.h"
#include "pagedllm/tokenizer.h"

using namespace pagedllm;

namespace {

struct Options {
  std::string model, host = "127.0.0.1", precision = "fp16";
  int port = 8000, tensor_core_rows = -1;  // -1: fastest kernels, measured at startup
  SchedulerOptions scheduler;
};

Options parse(int argc, char** argv) {
  Options o;
  o.scheduler.max_sequences = 32;
  o.scheduler.num_blocks = 0;
  o.scheduler.max_rows = 0;
  for (int i = 1; i < argc; i += 2) {
    const std::string k = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
    const std::string v = argv[i + 1];
    if (k == "--model") o.model = v;
    else if (k == "--host") o.host = v;
    else if (k == "--port") o.port = std::stoi(v);
    else if (k == "--precision") o.precision = v;
    else if (k == "--tensor-core-rows") o.tensor_core_rows = std::stoi(v);
    else if (k == "--max-sequences") o.scheduler.max_sequences = std::stoi(v);
    else if (k == "--max-rows") o.scheduler.max_rows = std::stoi(v);
    else if (k == "--max-length") o.scheduler.max_length = std::stoi(v);
    else if (k == "--num-blocks") o.scheduler.num_blocks = std::stoi(v);
    else throw std::invalid_argument("unknown option " + k);
  }
  if (o.model.empty()) throw std::invalid_argument("--model is required");
  SchedulerOptions& s = o.scheduler;
  // By default a step has room for one token per running request plus 128 prompt
  // tokens. More would be faster overall but pause running requests longer.
  if (s.max_rows == 0) s.max_rows = s.max_sequences + 128;
  // Room for a quarter of the worst case by default: few requests use max_length.
  if (s.num_blocks == 0) s.num_blocks = (s.max_length / s.block_size + 1) * std::max(1, s.max_sequences / 4);
  return o;
}

std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += ch;
    } else if (c < 0x20) {
      char hex[8];
      std::snprintf(hex, sizeof hex, "\\u%04x", c);
      out += hex;
    } else {
      out += ch;
    }
  }
  return out + "\"";
}

void send_error(httplib::Response& res, int status, const std::string& message) {
  res.status = status;
  res.set_content("{\"error\": {\"message\": " + json_string(message) + ", \"type\": \"" +
                      (status < 500 ? "invalid_request_error" : "server_error") + "\"}}",
                  "application/json");
}

class Api {
 public:
  Api(const Options& o, Service& service, const Tokenizer& tokenizer)
      : service_(service), tokenizer_(tokenizer), max_length_(o.scheduler.max_length) {
    const std::size_t slash = o.model.find_last_of('/', o.model.size() - 2);
    name_ = o.model.substr(slash == std::string::npos ? 0 : slash + 1);
    for (const char* t : {"<|im_end|>", "<|endoftext|>"})
      if (tokenizer.special(t) >= 0) stop_.push_back(tokenizer.special(t));
  }

  void models(httplib::Response& res) const {
    res.set_content("{\"object\": \"list\", \"data\": [{\"id\": " + json_string(name_) + ", \"object\": \"model\", \"owned_by\": \"pagedllm\"}]}",
                    "application/json");
  }

  void complete(const httplib::Request& req, httplib::Response& res, bool chat) {
    Request r;
    bool stream = false;
    std::shared_ptr<Service::Stream> tokens;
    try {
      const Json body = Json::parse(req.body);
      r = to_request(body, chat);
      if (const Json* s = given(body, "stream")) stream = s->boolean();
      tokens = service_.submit(r);
    } catch (const std::invalid_argument& e) {
      return send_error(res, 400, e.what());
    } catch (const std::exception& e) {
      // JSON errors are the client's; a full or stopped service is not.
      return send_error(res, std::string(e.what()).rfind("JSON", 0) == 0 ? 400 : 503, e.what());
    }
    const std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++count_);
    const auto created = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string head = "{\"id\": \"" + id + "\", \"created\": " + std::to_string(created) + ", \"model\": " + json_string(name_);

    if (!stream) {
      std::string text;
      Utf8Stream utf8;
      int produced = 0;
      while (const auto e = tokens->next()) {
        ++produced;
        text += utf8.push(visible(*e));
      }
      if (!tokens->error().empty()) return send_error(res, 500, tokens->error());
      text += utf8.finish();
      const std::string prompt_count = std::to_string(r.prompt.size());
      res.set_content(head + ", \"object\": \"" + (chat ? "chat.completion" : "text_completion") + "\", \"choices\": [{\"index\": 0, " +
                          (chat ? "\"message\": {\"role\": \"assistant\", \"content\": " + json_string(text) + "}" : "\"text\": " + json_string(text)) +
                          ", \"finish_reason\": \"" + (tokens->stopped() ? "stop" : "length") + "\"}], \"usage\": {\"prompt_tokens\": " + prompt_count +
                          ", \"completion_tokens\": " + std::to_string(produced) + ", \"total_tokens\": " +
                          std::to_string(r.prompt.size() + produced) + "}}",
                      "application/json");
      return;
    }

    // Server-sent events: one "data:" line per piece of text, then [DONE].
    const std::string chunk_head = head + ", \"object\": \"" + (chat ? "chat.completion.chunk" : "text_completion") + "\", \"choices\": [{\"index\": 0, ";
    auto utf8 = std::make_shared<Utf8Stream>();
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, tokens, utf8, chunk_head, chat](std::size_t, httplib::DataSink& sink) {
          const auto piece = [&](const std::string& text, const std::string& reason) {
            const std::string s = "data: " + chunk_head + (chat ? "\"delta\": {\"content\": " + json_string(text) + "}" : "\"text\": " + json_string(text)) +
                                  ", \"finish_reason\": " + reason + "}]}\n\n";
            return sink.write(s.data(), s.size());
          };
          if (const auto e = tokens->next()) {
            const std::string text = utf8->push(visible(*e));
            // One event per token, even if it completes no character yet.
            // A failed write means the client is gone, which ends the request.
            if (!e->finished) return piece(text, "null");
            return piece(text + utf8->finish(), e->stopped ? "\"stop\"" : "\"length\"");
          }
          if (!tokens->error().empty()) {
            const std::string s = "data: {\"error\": {\"message\": " + json_string(tokens->error()) + "}}\n\n";
            sink.write(s.data(), s.size());
          }
          sink.write("data: [DONE]\n\n", 14);
          sink.done();
          return true;
        },
        [tokens](bool) { tokens->cancel(); });
  }

 private:
  static const Json* given(const Json& body, const char* key) {
    const Json* v = body.find(key);
    return v && !v->is_null() ? v : nullptr;
  }

  std::string_view visible(const TokenEvent& e) const {
    return e.stopped || tokenizer_.is_special(e.token) ? std::string_view() : tokenizer_.token_bytes(e.token);
  }

  Request to_request(const Json& body, bool chat) const {
    for (const char* key : {"stop", "tools", "functions", "response_format", "logprobs", "logit_bias", "suffix", "echo", "best_of", "top_k"})
      if (const Json* v = given(body, key); v && !(v->type() == Json::Type::Bool && !v->boolean()))
        throw std::invalid_argument(std::string("not supported: ") + key);
    for (const auto& [key, neutral] : {std::pair<const char*, double>{"top_p", 1}, {"n", 1}, {"presence_penalty", 0}, {"frequency_penalty", 0}})
      if (const Json* v = given(body, key); v && v->number() != neutral)
        throw std::invalid_argument(std::string("not supported: ") + key + " other than " + std::to_string(static_cast<int>(neutral)));

    Request r;
    if (chat) {
      std::vector<std::pair<std::string, std::string>> messages;
      for (const Json& m : body.at("messages").array()) {
        const std::string& role = m.at("role").string();
        if (role != "system" && role != "user" && role != "assistant") throw std::invalid_argument("not supported: role " + role);
        messages.emplace_back(role, m.at("content").string());
      }
      if (messages.empty()) throw std::invalid_argument("messages is empty");
      r.prompt = encode_chat(tokenizer_, messages);
    } else {
      const Json& prompt = body.at("prompt");
      if (prompt.type() == Json::Type::String) {
        r.prompt = tokenizer_.encode(prompt.string());
      } else {
        for (const Json& t : prompt.array()) {
          const std::int64_t id = t.integer();
          if (id < 0 || id > 0x7FFFFFFF) throw std::invalid_argument("token id out of range");
          r.prompt.push_back(static_cast<int>(id));
        }
      }
    }
    const Json* limit = given(body, "max_completion_tokens");
    if (!limit) limit = given(body, "max_tokens");
    const std::int64_t room = max_length_ - static_cast<std::int64_t>(r.prompt.size());
    // OpenAI's defaults: 16 for completions, whatever fits for chat.
    const std::int64_t tokens = limit ? limit->integer() : chat ? room : 16;
    if (tokens > 0x7FFFFFFF || tokens < 1) throw std::invalid_argument("max_tokens is out of range, or the prompt is too long");
    r.max_new_tokens = static_cast<int>(tokens);
    const Json* temperature = given(body, "temperature");
    r.temperature = temperature ? static_cast<float>(temperature->number()) : 1.0f;
    const Json* seed = given(body, "seed");
    r.seed = seed ? static_cast<std::uint64_t>(seed->integer()) : (std::uint64_t(std::random_device{}()) << 32 | std::random_device{}());
    const Json* ignore_eos = given(body, "ignore_eos");  // extension, also in vLLM and llama.cpp
    if (!ignore_eos || !ignore_eos->boolean()) r.stop_tokens = stop_;
    return r;
  }

  Service& service_;
  const Tokenizer& tokenizer_;
  int max_length_;
  std::string name_;
  std::vector<int> stop_;
  std::atomic<std::uint64_t> count_{0};
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse(argc, argv);
    if (cuda_device_count() == 0) throw std::runtime_error("no CUDA GPU found");
    const Tokenizer tokenizer(o.model + "/tokenizer.json");
    Engine engine(o.model, o.scheduler, parse_precision(o.precision), o.tensor_core_rows);
    std::printf("kernels by row count: %s\n", engine.model().tuning().c_str());
    Service service(engine);
    Api api(o, service, tokenizer);

    httplib::Server http;
    http.new_task_queue = [&] { return new httplib::ThreadPool(static_cast<std::size_t>(o.scheduler.max_sequences) * 2 + 8); };
    http.set_payload_max_length(16 << 20);
    http.set_tcp_nodelay(true);  // send each token at once instead of waiting to fill a packet
    http.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content("{\"status\": \"ok\"}", "application/json"); });
    http.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) { api.models(res); });
    http.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) { api.complete(req, res, false); });
    http.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) { api.complete(req, res, true); });
    if (!http.bind_to_port(o.host, o.port)) throw std::runtime_error("cannot listen on " + o.host + ":" + std::to_string(o.port));
    std::printf("listening on http://%s:%d\n", o.host.c_str(), o.port);
    std::fflush(stdout);
    http.listen_after_bind();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
