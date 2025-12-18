package de.nordakademie.pdse;

import com.hazelcast.core.Hazelcast;
import com.hazelcast.core.HazelcastInstance;

import java.util.Random;

/**
 * Benchmarks parallel (shared-memory) vs distributed (Hazelcast) matrix multiplication.
 * Outputs CSV to stdout.
 *
 * Memory metric:
 *  - JVM heap usage approximation: usedHeapBytes = totalMemory - freeMemory
 *  - measured immediately before and after each run (outside/around timed region)
 *
 * @author miloschfuerstenberg
 * Paula ist cool
 */
public final class BenchmarkRunner {

    // -------- Defaults --------
    private static final int[] DEFAULT_SIZES = {512, 1024, 2048, 3072, 4096};
    private static final int DEFAULT_RUNS = 5;
    private static final int DEFAULT_WARMUP = 2;
    private static final int DEFAULT_THREADS = Runtime.getRuntime().availableProcessors();
    private static final int DEFAULT_BLOCK_ROWS = 128;

    public static void main(String[] args) throws Exception {
        Args a = Args.parse(args);

        if ("member".equalsIgnoreCase(a.role)) {
            HazelcastInstance hz = Hazelcast.newHazelcastInstance();
            System.out.println("Hazelcast MEMBER started. Cluster size now: "
                    + hz.getCluster().getMembers().size());
            // Keep process alive
            Thread.currentThread().join();
            return;
        }

        if (!"benchmark".equalsIgnoreCase(a.role)) {
            System.err.println("Usage:");
            System.err.println("  --role=member");
            System.err.println("  --role=benchmark [--sizes=512,1024,...] [--runs=5] [--warmup=2] [--threads=8] [--blockRows=128]");
            System.exit(2);
        }

        // Benchmark role (this JVM is also a Hazelcast member)
        HazelcastInstance hz = Hazelcast.newHazelcastInstance();
        int clusterSize = hz.getCluster().getMembers().size();

        int[] sizes = a.sizes != null ? a.sizes : DEFAULT_SIZES;
        int runs = a.runs != null ? a.runs : DEFAULT_RUNS;
        int warmup = a.warmup != null ? a.warmup : DEFAULT_WARMUP;
        int threads = a.threads != null ? a.threads : DEFAULT_THREADS;
        int blockRows = a.blockRows != null ? a.blockRows : DEFAULT_BLOCK_ROWS;

        // CSV header
        System.out.println(String.join(",",
                "mode", "n", "cluster_members", "threads", "block_rows",
                "phase", "run", "time_total_ns", "broadcast_ns", "compute_ns",
                "heap_used_before_bytes", "heap_used_after_bytes", "heap_delta_bytes"));

        for (int n : sizes) {
            // Deterministic matrices for each n
            long seed = 12345L + n;
            double[] A = randomMatrix(n, seed);
            double[] B = randomMatrix(n, seed + 999);

            // ---- PARALLEL ----
            for (int i = 1; i <= warmup; i++) {
                ParallelMatrixMultiply.multiply(A, B, n, threads);
            }
            for (int r = 1; r <= runs; r++) {
                // If you want slightly less noisy heap readings (costs time), uncomment:
                // maybeGcForMoreStableNumbers();

                long heapBefore = usedHeapBytes();

                long t0 = System.nanoTime();
                double[] C = ParallelMatrixMultiply.multiply(A, B, n, threads);
                long t1 = System.nanoTime();

                long heapAfter = usedHeapBytes();

                // prevent dead-code elimination-ish (very light checksum)
                double checksum = C[(n * n) / 2] + C[(n * n) - 1];
                if (Double.isNaN(checksum)) System.err.println("checksum nan (ignore)");

                printCsv("parallel", n, clusterSize, threads, blockRows,
                        "total", r, (t1 - t0), 0L, 0L,
                        heapBefore, heapAfter);
            }

            // DISTRIBUTED (Hazelcast)
            // Warmup
            for (int i = 1; i <= warmup; i++) {
                HazelcastDistributedMatrixMultiply.multiply(hz, A, B, n, blockRows);
            }
            for (int r = 1; r <= runs; r++) {
                // maybeGcForMoreStableNumbers();

                long heapBefore = usedHeapBytes();

                long t0 = System.nanoTime();
                HazelcastDistributedMatrixMultiply.Result res =
                        HazelcastDistributedMatrixMultiply.multiply(hz, A, B, n, blockRows);
                long t1 = System.nanoTime();

                long heapAfter = usedHeapBytes();

                // checksum
                double[] C = res.C;
                double checksum = C[(n * n) / 2] + C[(n * n) - 1];
                if (Double.isNaN(checksum)) System.err.println("checksum nan (ignore)");

                long total = (t1 - t0);

                // total row
                printCsv("distributed", n, clusterSize, threads, blockRows,
                        "total", r, total, res.broadcastNanos, res.computeNanos,
                        heapBefore, heapAfter);

                // split phases as separate rows (handy for plots)
                printCsv("distributed", n, clusterSize, threads, blockRows,
                        "broadcast", r, res.broadcastNanos, res.broadcastNanos, 0L,
                        heapBefore, heapAfter);

                printCsv("distributed", n, clusterSize, threads, blockRows,
                        "compute_gather", r, res.computeNanos, 0L, res.computeNanos,
                        heapBefore, heapAfter);
            }
        }

        hz.shutdown();
    }

    // Helpers

    private static void printCsv(String mode, int n, int members, int threads, int blockRows,
                                 String phase, int run,
                                 long totalNs, long broadcastNs, long computeNs,
                                 long heapBefore, long heapAfter) {

        long heapDelta = heapAfter - heapBefore;

        System.out.println(String.join(",",
                mode,
                Integer.toString(n),
                Integer.toString(members),
                Integer.toString(threads),
                Integer.toString(blockRows),
                phase,
                Integer.toString(run),
                Long.toString(totalNs),
                Long.toString(broadcastNs),
                Long.toString(computeNs),
                Long.toString(heapBefore),
                Long.toString(heapAfter),
                Long.toString(heapDelta)
        ));
    }

    private static double[] randomMatrix(int n, long seed) {
        Random rnd = new Random(seed);
        double[] M = new double[n * n];
        for (int i = 0; i < M.length; i++) {
            // smallish values to keep sums reasonable
            M[i] = rnd.nextDouble() - 0.5;
        }
        return M;
    }

    private static long usedHeapBytes() {
        Runtime rt = Runtime.getRuntime();
        return rt.totalMemory() - rt.freeMemory();
    }

    /**
     * reduce noise in heap readings with Garbage collection control.
     * This will slow down benchmarks, so keep it commented unless you need it.
     */
    @SuppressWarnings("unused")
    private static void maybeGcForMoreStableNumbers() {
        System.gc();
        try {
            Thread.sleep(50);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }

    //Minimal arg parser
    private static final class Args {
        String role = "benchmark";
        int[] sizes;
        Integer runs;
        Integer warmup;
        Integer threads;
        Integer blockRows;

        static Args parse(String[] argv) {
            Args a = new Args();
            for (String s : argv) {
                if (s.startsWith("--role=")) a.role = s.substring("--role=".length()).trim();
                else if (s.startsWith("--sizes=")) a.sizes = parseIntList(s.substring("--sizes=".length()));
                else if (s.startsWith("--runs=")) a.runs = Integer.parseInt(s.substring("--runs=".length()).trim());
                else if (s.startsWith("--warmup=")) a.warmup = Integer.parseInt(s.substring("--warmup=".length()).trim());
                else if (s.startsWith("--threads=")) a.threads = Integer.parseInt(s.substring("--threads=".length()).trim());
                else if (s.startsWith("--blockRows=")) a.blockRows = Integer.parseInt(s.substring("--blockRows=".length()).trim());
            }
            return a;
        }

        private static int[] parseIntList(String csv) {
            String[] parts = csv.split(",");
            int[] out = new int[parts.length];
            for (int i = 0; i < parts.length; i++) out[i] = Integer.parseInt(parts[i].trim());
            return out;
        }
    }
}
