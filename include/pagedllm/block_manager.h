#pragma once
#include <cstdint>
#include <list>
#include <map>
#include <utility>
#include <vector>

namespace pagedllm {

// Hands out fixed-size KV cache blocks and tracks who is using them.
//
// Blocks are reference counted so sequences with the same beginning can share
// them. Only full blocks are shared, and full blocks are never written again,
// so sharing never needs a copy.
//
// A full block can be published under its contents. When its last user leaves
// it is kept, least recently used first out, until the space is needed.
class BlockManager {
 public:
  BlockManager(int num_blocks, int block_size);

  // A block with one reference, or -1 if every block is in use.
  int allocate();
  void retain(int block);
  void release(int block);

  // Identifies everything up to and including a published block. 0 = empty.
  using PrefixId = std::uint64_t;
  // Publishes a full block holding `tokens` that follows the prefix `parent`.
  // If the same content is already published, that one is kept. Returns the
  // identity of the longer prefix.
  PrefixId publish(int block, PrefixId parent, const std::vector<int>& tokens);
  // Finds a published block and takes a reference to it. {-1, 0} if missing.
  std::pair<int, PrefixId> find(PrefixId parent, const std::vector<int>& tokens);

  int num_blocks() const { return static_cast<int>(blocks_.size()); }
  int block_size() const { return block_size_; }
  // Blocks allocate() can still hand out, including unused published ones.
  int available() const { return static_cast<int>(free_.size() + unused_.size()); }
  int references(int block) const { return blocks_.at(block).references; }

 private:
  // The exact tokens are the key, not a hash of them, so a collision can never
  // give one request another request's cache.
  using Key = std::pair<PrefixId, std::vector<int>>;
  struct Entry {
    int block;
    PrefixId id;
  };
  struct Block {
    int references = 0;
    bool published = false;
    std::map<Key, Entry>::iterator entry;  // valid while published
    std::list<int>::iterator unused;       // valid while published with no references
  };
  int block_size_;
  std::vector<Block> blocks_;
  std::vector<int> free_;
  std::list<int> unused_;  // published, no references; oldest first
  std::map<Key, Entry> published_;
  PrefixId next_id_ = 1;
};

}  // namespace pagedllm
