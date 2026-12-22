# Second half of the final comparison, run by the second cell of colab.ipynb.
# Compiling llama.cpp for CUDA takes most of the time.
BUDGET_S=10000
source "$REPO/kaggle/steps_common.sh"
source "$REPO/kaggle/compare_common.sh"
if step check_gpu 60 bash -c check_gpu && step download 300 bash -c download; then
  compare_llama
fi
