package de.nordakademie.pdse;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.*;

/**
 * Parallel matrix multiplication C = A * B for square matrices (n x n).
 * Storage: row-major double[] of length n*n.
 *
 * Usage:
 *   double[] C = ParallelMatrixMultiply.multiply(A, B, n, threads);
 *
 *   @author miloschfuerstenberg
 */
public final class ParallelMatrixMultiply {

    private ParallelMatrixMultiply() {}

    public static double[] multiply(double[] A, double[] B, int n, int threads) throws InterruptedException {
        if (A.length != n * n || B.length != n * n) {
            throw new IllegalArgumentException("A and B must be length n*n.");
        }
        if (threads <= 0) threads = Runtime.getRuntime().availableProcessors();

        // Transpose B once for better cache locality: B_T[j*n + k] = B[k*n + j]
        final double[] BT = transpose(B, n);
        final double[] C = new double[n * n];

        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            int chunk = Math.max(1, n / (threads * 4)); // heuristic: more tasks than threads
            List<Future<?>> futures = new ArrayList<>();

            for (int r0 = 0; r0 < n; r0 += chunk) {
                final int startRow = r0;
                final int endRow = Math.min(n, r0 + chunk);

                futures.add(pool.submit(() -> {
                    // Compute C rows [startRow, endRow)
                    for (int i = startRow; i < endRow; i++) {
                        int iBase = i * n;
                        for (int j = 0; j < n; j++) {
                            // Dot(A[i,*], B[*,j]) but using BT[j,*]
                            double sum = 0.0;
                            int btBase = j * n;
                            for (int k = 0; k < n; k++) {
                                sum += A[iBase + k] * BT[btBase + k];
                            }
                            C[iBase + j] = sum;
                        }
                    }
                }));
            }

            for (Future<?> f : futures) {
                try {
                    f.get();
                } catch (ExecutionException e) {
                    throw new RuntimeException("Parallel multiply failed", e.getCause());
                }
            }
        } finally {
            pool.shutdownNow();
        }
        return C;
    }

    public static double[] transpose(double[] M, int n) {
        if (M.length != n * n) throw new IllegalArgumentException("M must be length n*n.");
        double[] T = new double[n * n];
        for (int i = 0; i < n; i++) {
            int iBase = i * n;
            for (int j = 0; j < n; j++) {
                T[j * n + i] = M[iBase + j];
            }
        }
        return T;
    }
}
