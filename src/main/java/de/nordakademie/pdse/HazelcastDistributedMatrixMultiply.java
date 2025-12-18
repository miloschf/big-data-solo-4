package de.nordakademie.pdse;

import com.hazelcast.core.HazelcastInstance;
import com.hazelcast.core.HazelcastInstanceAware;
import com.hazelcast.map.IMap;
import com.hazelcast.core.IExecutorService;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.*;

/**
 * Distributed matrix multiplication C = A * B for square matrices (n x n).
 * Storage: row-major double[].
 *
 * Strategy: row-block partitioning of A, broadcast/store BT once in Hazelcast IMap.
 *
 * Usage:
 *   HazelcastDistributedMatrixMultiply.Result res =
 *        HazelcastDistributedMatrixMultiply.multiply(hz, A, B, n, blockRows);
 *   double[] C = res.C;
 *
 *   @author miloschfuerstenberg
 */
public final class HazelcastDistributedMatrixMultiply {

    private HazelcastDistributedMatrixMultiply() {}

    public static final class Result {
        public final double[] C;
        public final long broadcastNanos;
        public final long computeNanos; // includes task submit + remote compute + gather

        public Result(double[] C, long broadcastNanos, long computeNanos) {
            this.C = C;
            this.broadcastNanos = broadcastNanos;
            this.computeNanos = computeNanos;
        }
    }

    /**
     * @param hz Hazelcast instance (member or client)
     * @param A row-major A
     * @param B row-major B
     * @param n matrix size
     * @param blockRows number of rows per task (e.g., 64..256)
     */
    public static Result multiply(HazelcastInstance hz, double[] A, double[] B, int n, int blockRows) {
        if (A.length != n * n || B.length != n * n) {
            throw new IllegalArgumentException("A and B must be length n*n.");
        }
        if (blockRows <= 0) blockRows = 128;

        // Shared storage for BT (broadcast-like)
        IMap<String, BTData> shared = hz.getMap("matrix-shared");
        String btKey = "BT:n=" + n;

        long t0 = System.nanoTime();
        // Put BT once (idempotent-ish: overwrite is fine for benchmarking)
        double[] BT = transpose(B, n);
        shared.put(btKey, new BTData(n, BT));
        long broadcastNanos = System.nanoTime() - t0;

        IExecutorService exec = hz.getExecutorService("matrix-exec");

        long t1 = System.nanoTime();

        // Submit tasks for row blocks
        List<Future<BlockResult>> futures = new ArrayList<>();
        for (int r0 = 0; r0 < n; r0 += blockRows) {
            int r1 = Math.min(n, r0 + blockRows);
            // Copy the A block rows to ship to a worker (keeps task self-contained)
            double[] aBlock = sliceRows(A, n, r0, r1);
            futures.add(exec.submit(new RowBlockTask(btKey, r0, r1, n, aBlock)));
        }

        // Gather results
        double[] C = new double[n * n];
        for (Future<BlockResult> f : futures) {
            try {
                BlockResult br = f.get();
                // write rows [br.r0, br.r1) from br.cBlock into C
                int rows = br.r1 - br.r0;
                int offset = 0;
                for (int i = 0; i < rows; i++) {
                    int cBase = (br.r0 + i) * n;
                    System.arraycopy(br.cBlock, offset, C, cBase, n);
                    offset += n;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for distributed tasks", e);
            } catch (ExecutionException e) {
                throw new RuntimeException("Distributed multiply failed", e.getCause());
            }
        }

        long computeNanos = System.nanoTime() - t1;
        return new Result(C, broadcastNanos, computeNanos);
    }

    // ====== Task + DTOs ======

    /** Stored in Hazelcast map */
    public static final class BTData implements Serializable {
        public final int n;
        public final double[] bt;
        public BTData(int n, double[] bt) { this.n = n; this.bt = bt; }
    }

    /** Returned from workers */
    public static final class BlockResult implements Serializable {
        public final int r0, r1, n;
        public final double[] cBlock; // row-major for the block, length (r1-r0)*n
        public BlockResult(int r0, int r1, int n, double[] cBlock) {
            this.r0 = r0; this.r1 = r1; this.n = n; this.cBlock = cBlock;
        }
    }

    /**
     * Computes C rows [r0, r1) using the shared BT in Hazelcast map.
     * Ships only A-block rows to the worker.
     */
    public static final class RowBlockTask implements Callable<BlockResult>, Serializable, HazelcastInstanceAware {
        private final String btKey;
        private final int r0, r1, n;
        private final double[] aBlock;

        // injected by Hazelcast (not serialized)
        private transient HazelcastInstance hz;

        public RowBlockTask(String btKey, int r0, int r1, int n, double[] aBlock) {
            this.btKey = btKey;
            this.r0 = r0;
            this.r1 = r1;
            this.n = n;
            this.aBlock = aBlock;
        }

        @Override
        public void setHazelcastInstance(HazelcastInstance hazelcastInstance) {
            this.hz = hazelcastInstance;
        }

        @Override
        public BlockResult call() {
            if (hz == null) {
                throw new IllegalStateException("HazelcastInstance was not injected into task.");
            }

            IMap<String, BTData> shared = hz.getMap("matrix-shared");
            BTData btData = shared.get(btKey);
            if (btData == null || btData.bt == null || btData.n != n) {
                throw new IllegalStateException("Missing/invalid BT in shared map for key=" + btKey);
            }
            double[] BT = btData.bt;

            int rows = r1 - r0;
            double[] cBlock = new double[rows * n];

            for (int bi = 0; bi < rows; bi++) {
                int aBase = bi * n;
                int cBase = bi * n;
                for (int j = 0; j < n; j++) {
                    double sum = 0.0;
                    int btBase = j * n;
                    for (int k = 0; k < n; k++) {
                        sum += aBlock[aBase + k] * BT[btBase + k];
                    }
                    cBlock[cBase + j] = sum;
                }
            }

            return new BlockResult(r0, r1, n, cBlock);
        }
    }


    // ====== Helpers ======

    private static double[] sliceRows(double[] A, int n, int r0, int r1) {
        int rows = r1 - r0;
        double[] out = new double[rows * n];
        int src = r0 * n;
        System.arraycopy(A, src, out, 0, rows * n);
        return out;
    }

    private static double[] transpose(double[] M, int n) {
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

