GKYL_CU_DH static inline void
ser_3x_p1_inv(const double *A, double *A_inv)
{
  // A:     Input DG field (3x serendipity p=1: 0:1, 1:x, 2:y, 3:z, 4:xy, 5:xz, 6:yz, 7:xyz).
  // A_inv: Output DG field (exact weak expansion of 1/A).
  //
  // The 3x p=1 weak-multiplication matrix M(A) is exactly diagonalized by the
  // 8-point Walsh-Hadamard transform H_8 in tensor order {0,1,2,4,3,5,6,7}:
  //   (1/8) H_8 M(A) H_8 = diag((H_8 A) / sqrt(8))
  // so M(A)^{-1} e_0 = H_8 (1 / (H_8 A)). This is algebraically identical to
  // the expanded Cramer's-rule inverse while avoiding degree-8 cancellation
  // and register/stack spilling on both CPU and GPU (alias-safe for A == A_inv).

  const double t0 = A[0], t1 = A[1], t2 = A[2], t3 = A[4];
  const double t4 = A[3], t5 = A[5], t6 = A[6], t7 = A[7];

  const double a0 = t0 + t1, a1 = t0 - t1;
  const double a2 = t2 + t3, a3 = t2 - t3;
  const double a4 = t4 + t5, a5 = t4 - t5;
  const double a6 = t6 + t7, a7 = t6 - t7;

  const double b0 = a0 + a2, b2 = a0 - a2;
  const double b1 = a1 + a3, b3 = a1 - a3;
  const double b4 = a4 + a6, b6 = a4 - a6;
  const double b5 = a5 + a7, b7 = a5 - a7;

  const double c0 = 1.0 / (b0 + b4), c4 = 1.0 / (b0 - b4);
  const double c1 = 1.0 / (b1 + b5), c5 = 1.0 / (b1 - b5);
  const double c2 = 1.0 / (b2 + b6), c6 = 1.0 / (b2 - b6);
  const double c3 = 1.0 / (b3 + b7), c7 = 1.0 / (b3 - b7);

  const double d0 = c0 + c1, d1 = c0 - c1;
  const double d2 = c2 + c3, d3 = c2 - c3;
  const double d4 = c4 + c5, d5 = c4 - c5;
  const double d6 = c6 + c7, d7 = c6 - c7;

  const double e0 = d0 + d2, e2 = d0 - d2;
  const double e1 = d1 + d3, e3 = d1 - d3;
  const double e4 = d4 + d6, e6 = d4 - d6;
  const double e5 = d5 + d7, e7 = d5 - d7;

  A_inv[0] = e0 + e4;
  A_inv[1] = e1 + e5;
  A_inv[2] = e2 + e6;
  A_inv[4] = e3 + e7;
  A_inv[3] = e0 - e4;
  A_inv[5] = e1 - e5;
  A_inv[6] = e2 - e6;
  A_inv[7] = e3 - e7;
}
