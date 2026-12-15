// test-tokenizer-qwen38 — processing.h and vai::utils::Tokenizer against the original tokenizer, from the
// cases tools/make_tokenizer_cases.py writes:
//
//   test-tokenizer-qwen38 <tokenizer.json> <cases.txt>
//
// prompt cases (the reference dumps): chatPrompt() renders the same text as transformers' chat template,
//   its expanded encode gives the ids the model ran, and the generated ids decode to the same text.
// text cases (stress strings): encode gives the same ids, decode gives back the same text.

#include "models/experimental/qwen38/processing.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace qwen = model::experimental::qwen38;

namespace {

std::string unhex(const std::string& h)
{
    std::string s;
    for (size_t i = 0; i + 1 < h.size(); i += 2)
        s += char(std::stoi(h.substr(i, 2), nullptr, 16));
    return s;
}

std::vector<int> readIds(std::istringstream& in)
{
    size_t n;
    in >> n;
    std::vector<int> ids(n);
    for (auto& id : ids)
        in >> id;
    return ids;
}

// Where two id lists first part, or -1.
long firstDiff(const std::vector<int>& a, const std::vector<int>& b)
{
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (a[i] != b[i])
            return long(i);
    return a.size() == b.size() ? -1 : long(std::min(a.size(), b.size()));
}

std::string show(const std::vector<int>& ids, long at)
{
    std::string s;
    for (long i = std::max(0L, at - 2); i < std::min(long(ids.size()), at + 3); ++i)
        s += (i == at ? "[" : "") + std::to_string(ids[i]) + (i == at ? "] " : " ");
    return s;
}

struct Case
{
    std::string kind, name;
    std::string user, chat, raw, dec, gentext;
    uint32_t images = 0, perImage = 0;
    std::vector<int> ids, gen;
};

}   // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <tokenizer.json> <cases.txt>\n", argv[0]);
        return 2;
    }
    vai::utils::Tokenizer tok(argv[1]);
    std::printf("vocab %d, stop ids:", tok.vocabSize());
    for (int id : qwen::stopTokenIds(tok))
        std::printf(" %d", id);
    std::printf("\n");

    std::vector<Case> cases;
    std::ifstream f(argv[2]);
    for (std::string line; std::getline(f, line);)
    {
        std::istringstream in(line);
        std::string key;
        in >> key;
        if (key == "prompt" || key == "text")
        {
            cases.push_back({ .kind = key });
            in >> cases.back().name;
            continue;
        }
        Case& c = cases.back();
        std::string v;
        if (key == "user") { in >> v; c.user = unhex(v); }
        else if (key == "chat") { in >> v; c.chat = unhex(v); }
        else if (key == "raw") { in >> v; c.raw = unhex(v); }
        else if (key == "dec") { in >> v; c.dec = unhex(v); }
        else if (key == "gentext") { in >> v; c.gentext = unhex(v); }
        else if (key == "images") in >> c.images >> c.perImage;
        else if (key == "ids") c.ids = readIds(in);
        else if (key == "gen") c.gen = readIds(in);
    }

    int failed = 0;
    for (const Case& c : cases)
    {
        std::vector<std::string> problems;
        if (c.kind == "prompt")
        {
            const std::string chat = qwen::chatPrompt(c.user, c.images);
            if (chat != c.chat)
                problems.push_back("chatPrompt() renders other text than the chat template");
            const auto ids = tok.encode(qwen::expandImagePlaceholders(c.chat, c.perImage));
            if (long d = firstDiff(ids, c.ids); d >= 0)
                problems.push_back("prompt ids part at " + std::to_string(d) + ": vAi " + show(ids, d) + "| ref " +
                                   show(c.ids, d));
            if (tok.decode(c.gen, true) != c.gentext)
                problems.push_back("generated ids decode to other text");
            std::printf("%-8s %-14s %4zu prompt ids, %3zu generated  %s\n", c.kind.c_str(), c.name.c_str(), c.ids.size(),
                        c.gen.size(), problems.empty() ? "OK" : "FAIL");
        }
        else
        {
            const auto ids = tok.encode(c.raw);
            if (long d = firstDiff(ids, c.ids); d >= 0)
                problems.push_back("ids part at " + std::to_string(d) + " of " + std::to_string(c.ids.size()) +
                                   ": vAi " + show(ids, d) + "| ref " + show(c.ids, d));
            if (tok.decode(c.ids, false) != c.dec)
                problems.push_back("decode gives other text");
            std::printf("%-8s %-14s %4zu ids  %s\n", c.kind.c_str(), c.name.c_str(), c.ids.size(),
                        problems.empty() ? "OK" : "FAIL");
        }
        for (const auto& p : problems)
            std::printf("    %s\n", p.c_str());
        failed += !problems.empty();
    }
    std::printf("%zu cases, %d failed\n", cases.size(), failed);
    return failed ? 1 : 0;
}
