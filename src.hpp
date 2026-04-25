#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();
    /*
     * Implement your calculation logic here.
     * You can use the GpuSimulator instance to perform matrix operations.
     * For example:
     * gpu_sim.MoveMatrixToGpuHbm(keys[i]);
     * When your need a new matrix, to avoid memory leak, you should use
     * Matrix* new_matrix =
     * matrix_memory_allocator.Allocate(YOUR_MATRIX_NAME(string, which is
     * helpful for debugging)); It can manage the memory of matrices
     * automatically.
     */

    /*
     *
     *
     *
     *
     *
     *
     * YOUR CODE HERE
     *
     *
     *
     *
     *
     *
    */

    // 1) Build K_stack (0..i) in HBM by vertical concatenation
    Matrix *k_accum = matrix_memory_allocator.Allocate("K_accum");
    gpu_sim.Copy(keys[0], k_accum, Position::kInGpuHbm);
    for (size_t j = 1; j <= i; ++j) {
      Matrix *k_next = matrix_memory_allocator.Allocate("K_concat_tmp");
      gpu_sim.Concat(k_accum, keys[j], k_next, /*axis=*/0, Position::kInGpuHbm);
      gpu_sim.ReleaseMatrix(k_accum);
      k_accum = k_next;
    }

    // 2) Build V_stack (0..i) in HBM by vertical concatenation
    Matrix *v_accum = matrix_memory_allocator.Allocate("V_accum");
    gpu_sim.Copy(values[0], v_accum, Position::kInGpuHbm);
    for (size_t j = 1; j <= i; ++j) {
      Matrix *v_next = matrix_memory_allocator.Allocate("V_concat_tmp");
      gpu_sim.Concat(v_accum, values[j], v_next, /*axis=*/0, Position::kInGpuHbm);
      gpu_sim.ReleaseMatrix(v_accum);
      v_accum = v_next;
    }

    // 3) Move Q, K_stack, V_stack to SRAM for computations
    gpu_sim.MoveMatrixToSharedMem(current_query);
    gpu_sim.MoveMatrixToSharedMem(k_accum);
    gpu_sim.MoveMatrixToSharedMem(v_accum);

    // 4) Transpose K_stack in SRAM to get shape (d, i+1)
    gpu_sim.Transpose(k_accum, Position::kInSharedMemory);

    // 5) scores = Q * K^T  (SRAM)
    Matrix *scores = matrix_memory_allocator.Allocate("scores");
    gpu_sim.MatMul(current_query, k_accum, scores);

    // 6) exp_scores = exp(scores)
    Matrix *exp_scores = matrix_memory_allocator.Allocate("exp_scores");
    gpu_sim.MatExp(scores, exp_scores);

    // 7) Row-wise softmax: normalize each row
    Matrix *softmax_acc = nullptr;
    for (size_t r = 0; r <= i; ++r) {
      Matrix *row_r = matrix_memory_allocator.Allocate("row_r");
      gpu_sim.GetRow(exp_scores, r, row_r, Position::kInSharedMemory);
      Matrix *sum_r = matrix_memory_allocator.Allocate("sum_r");
      gpu_sim.Sum(row_r, sum_r);
      Matrix *norm_r = matrix_memory_allocator.Allocate("norm_r");
      gpu_sim.MatDiv(row_r, sum_r, norm_r);

      if (softmax_acc == nullptr) {
        softmax_acc = matrix_memory_allocator.Allocate("softmax_acc");
        gpu_sim.Copy(norm_r, softmax_acc, Position::kInSharedMemory);
      } else {
        Matrix *softmax_next = matrix_memory_allocator.Allocate("softmax_next");
        gpu_sim.Concat(softmax_acc, norm_r, softmax_next, /*axis=*/0,
                       Position::kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_acc);
        softmax_acc = softmax_next;
      }
      gpu_sim.ReleaseMatrix(row_r);
      gpu_sim.ReleaseMatrix(sum_r);
      gpu_sim.ReleaseMatrix(norm_r);
    }

    // Clean up temporary score matrices we no longer need
    gpu_sim.ReleaseMatrix(scores);
    gpu_sim.ReleaseMatrix(exp_scores);

    // 8) out = softmax * V_stack  (both in SRAM)
    Matrix *out_sram = matrix_memory_allocator.Allocate("out_sram");
    gpu_sim.MatMul(softmax_acc, v_accum, out_sram);

    // Move output to HBM for committing
    gpu_sim.MoveMatrixToGpuHbm(out_sram);

    // Release intermediates no longer needed
    gpu_sim.ReleaseMatrix(softmax_acc);
    gpu_sim.ReleaseMatrix(k_accum);
    gpu_sim.ReleaseMatrix(v_accum);

    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*out_sram);
    /*********************  End of your code *********************/
  
    /*
     * If you want to print debug information, you can use:
     * gpu_sim.Run(true, &matrix_memory_allocator);
     * At the end of your calculation, you should commit the answer:
     * rater.CommitAnswer(YOUR_ANSWER_MATRIX) in each iteration.
     * Your answer matrix should be in GPU HBM.
     * After the answer is committed, the answer matrix will be released
     * automatically.
     */
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
