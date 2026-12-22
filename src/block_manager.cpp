#include "pagedllm/block_manager.h"

#include <stdexcept>

namespace pagedllm {

BlockManager::BlockManager(int num_blocks, int block_size) : block_size_(block_size) {
  if (num_blocks <= 0 || block_size <= 0) throw std::invalid_argument("BlockManager: sizes must be positive");
  blocks_.resize(num_blocks);
  for (int b = num_blocks - 1; b >= 0; --b) free_.push_back(b);
}

int BlockManager::allocate() {
  int b;
  if (!free_.empty()) {
    b = free_.back();
    free_.pop_back();
  } else if (!unused_.empty()) {
    b = unused_.front();
    unused_.pop_front();
    published_.erase(blocks_[b].entry);
    blocks_[b].published = false;
  } else {
    return -1;
  }
  blocks_[b].references = 1;
  return b;
}

void BlockManager::retain(int block) {
  Block& b = blocks_.at(block);
  if (b.references == 0) throw std::logic_error("retain of a block nobody holds");
  ++b.references;
}

void BlockManager::release(int block) {
  Block& b = blocks_.at(block);
  if (b.references == 0) throw std::logic_error("release of a block nobody holds");
  if (--b.references) return;
  if (b.published) {
    b.unused = unused_.insert(unused_.end(), block);
  } else {
    free_.push_back(block);
  }
}

BlockManager::PrefixId BlockManager::publish(int block, PrefixId parent, const std::vector<int>& tokens) {
  Block& b = blocks_.at(block);
  if (b.references == 0 || static_cast<int>(tokens.size()) != block_size_)
    throw std::logic_error("publish needs a held, full block");
  if (b.published) return b.entry->second.id;
  const auto [it, inserted] = published_.try_emplace(Key(parent, tokens), Entry{block, next_id_});
  if (inserted) {
    ++next_id_;
    b.published = true;
    b.entry = it;
  }
  return it->second.id;
}

std::pair<int, BlockManager::PrefixId> BlockManager::find(PrefixId parent, const std::vector<int>& tokens) {
  const auto it = published_.find(Key(parent, tokens));
  if (it == published_.end()) return {-1, 0};
  Block& b = blocks_[it->second.block];
  if (b.references++ == 0) unused_.erase(b.unused);
  return {it->second.block, it->second.id};
}

}  // namespace pagedllm
