# Milestone 6: the same HTTP benchmark against pagedllm, vLLM and llama.cpp on
# one T4. Used in place of steps.sh when it is time for the final comparison.
# Can take three hours, most of it installing vLLM and compiling llama.cpp.
BUDGET_S=12600

source "$REPO/kaggle/steps_common.sh"
source "$REPO/kaggle/compare_common.sh"

if ready_to_run && step download 300 bash -c download; then
  compare_pagedllm
  compare_vllm
  compare_llama
fi
