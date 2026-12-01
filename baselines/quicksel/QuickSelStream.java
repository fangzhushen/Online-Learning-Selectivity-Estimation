import edu.illinois.quicksel.Assertion;
import edu.illinois.quicksel.Hyperrectangle;
import edu.illinois.quicksel.Query;
import edu.illinois.quicksel.quicksel.QuickSel;
import org.apache.commons.lang3.tuple.Pair;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.OutputStream;
import java.io.PrintStream;
import java.lang.management.ManagementFactory;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Online (predict, then observe) driver around the released QuickSel implementation.
 *
 * Input: CSV, one row per round, columns lo_1..lo_d,hi_1..hi_d,label (boxes in [0,1]^d, label = true
 * selectivity). An optional header line is skipped.
 *
 * Rounds are 1..T. The first W rounds only feed the initial fit. For every round r > W the current model
 * answers the query of round r, and only afterwards the label of round r becomes available:
 *
 *   frozen    one fit on rounds 1..W, never refitted
 *   periodic  same initial fit; after the label of round r is revealed, if (r - W) % P == 0 and r < T the
 *             model is refitted from scratch on rounds 1..r (window 0) or r-N+1..r (window N)
 *   every     periodic with P = 1
 *
 * Every fit builds a fresh QuickSel object exactly as the authors' experiment drivers do
 * (test/java/edu/illinois/quicksel/experiments/*.java): domain [0,1]^d, one permanent assertion
 * "whole domain = 1", addAssertion per training query, prepareOptimization(), assignOptimalWeights().
 * Nothing in the library is overridden except the number of subpopulations when --max-vars is positive
 * (setEnforcedVarCount(M) once 4 * n_train exceeds M) and the seed of the library's static sampler.
 *
 * Answers are written raw: no clipping and no renormalisation here.
 */
public final class QuickSelStream {

  /** QuickSel.getAdaptiveVarCountLimit(): min(4 * #assertions, 100000) subpopulations unless enforced. */
  private static final int VARS_PER_QUERY = 4;
  private static final double BOUND_TOL = 1e-9;

  private static final PrintStream REAL_OUT = System.out;
  private static final PrintStream NULL_OUT = new PrintStream(new OutputStream() {
    @Override public void write(int b) { }
    @Override public void write(byte[] b, int off, int len) { }
  });

  private static int dim, rounds, warmup, period, window, maxVars;
  private static long seed;
  private static boolean verbose;
  private static Hyperrectangle domain;
  private static Query[] queries;
  private static double[] labels;
  private static boolean[] degenerate;

  /** Labels of rounds 1..revealed are available to the policy that is running; fit() refuses anything later. */
  private static int revealed;

  /** edu.illinois.quicksel.quicksel.Kernel.rand, the only source of randomness in the sampling mode. */
  private static Random kernelRand;

  private static long startNanos;
  private static long lastProgressNanos;

  /** CPU time of the whole JVM (all threads, native BLAS included); wall-clock alone misleads on a busy machine. */
  private static final com.sun.management.OperatingSystemMXBean OS =
      (com.sun.management.OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

  private static final class Fit {
    QuickSel model;
    int nTrain;
    int nParams;
    int skippedDegenerate;
    long nanos;
    long cpuNanos;
  }

  private static final class Diag {
    double weightSum, minWeight, domainMass;
    int negativeWeights, kernelsOutside, kernels;
  }

  private static final class PolicyResult {
    final String name;
    final double[] predictions;
    int fits, skippedFits, failedFits, nonfinite, degeneratePredictions, degenerateTrainingSkipped;
    int finalParams, finalTrain, maxParams, fitsWithNegativeWeights, fitsWithKernelsOutside;
    long fitNanos, fitCpuNanos, predictionNanos, lastFitNanos, maxFitNanos, totalNanos;
    double domainMassMin = Double.POSITIVE_INFINITY, domainMassMax = Double.NEGATIVE_INFINITY;
    double minWeight = Double.POSITIVE_INFINITY;
    Diag finalDiag;

    PolicyResult(String name, int scored) {
      this.name = name;
      this.predictions = new double[scored];
    }
  }

  private static Object field(Object owner, String name) throws Exception {
    Field f = owner.getClass().getDeclaredField(name);
    f.setAccessible(true);
    return f.get(owner);
  }

  private static Random libraryRandom() throws Exception {
    Field f = Class.forName("edu.illinois.quicksel.quicksel.Kernel").getDeclaredField("rand");
    f.setAccessible(true);
    return (Random) f.get(null);
  }

  /** One seed per fit, a function of the run seed and the last training round only (not of the policy). */
  private static long fitSeed(int lastRound) {
    return seed + 1009L * lastRound;
  }

  private static QuickSel solve(List<Assertion> train, int enforcedVars, long sampleSeed) {
    kernelRand.setSeed(sampleSeed);
    QuickSel qs = new QuickSel(domain);
    qs.addPermanentAssertion(new Assertion(domain.toQuery(), 1.0));
    for (Assertion a : train) {
      qs.addAssertion(a);
    }
    if (enforcedVars > 0) {
      qs.setEnforcedVarCount(enforcedVars);
    }
    if (!verbose) {
      System.setOut(NULL_OUT);   // the library prints several timestamp lines per fit
    }
    try {
      qs.prepareOptimization();
      qs.assignOptimalWeights();
    } finally {
      if (!verbose) {
        System.setOut(REAL_OUT);
      }
    }
    return qs;
  }

  /** Fit on rounds from..to (1-based, inclusive). Returns null if no box in that range has positive volume. */
  private static Fit fit(int from, int to) {
    if (from < 1 || from > to || to > revealed) {
      // an Error on purpose: the refit loop tolerates RuntimeExceptions of the library, never this
      throw new AssertionError("causality violation: fit on rounds " + from + ".." + to
          + " while only " + revealed + " labels are revealed");
    }
    long begin = System.nanoTime();
    long cpuBegin = OS.getProcessCpuTime();
    List<Assertion> train = new ArrayList<>();
    int skipped = 0;
    for (int r = from; r <= to; r++) {
      if (degenerate[r - 1]) {
        skipped++;
      } else {
        train.add(new Assertion(queries[r - 1], labels[r - 1]));
      }
    }
    if (train.isEmpty()) {
      return null;
    }
    int enforced = (maxVars > 0 && (long) VARS_PER_QUERY * train.size() > maxVars) ? maxVars : -1;
    Fit f = new Fit();
    f.model = solve(train, enforced, fitSeed(to));
    f.nTrain = train.size();
    f.skippedDegenerate = skipped;
    f.nParams = f.model.getVariableCount();
    f.nanos = System.nanoTime() - begin;
    f.cpuNanos = OS.getProcessCpuTime() - cpuBegin;
    release(f.model);
    return f;
  }

  /**
   * Drops the dense training matrices of a solved model (answer() only reads kernelMat and
   * normalizedWeightsMat), so that the model kept for predictions does not hold m-by-m arrays while the
   * next one is being fitted.
   */
  private static void release(QuickSel qs) {
    for (String name : new String[] {"A", "P", "vv"}) {
      try {
        Field f = QuickSel.class.getDeclaredField(name);
        f.setAccessible(true);
        f.set(qs, null);
      } catch (Exception e) {
        // memory only; predictions do not depend on it
      }
    }
  }

  @SuppressWarnings("unchecked")
  private static Diag diagnose(QuickSel qs) {
    try {
      List<Double> weights = (List<Double>) field(qs, "weights");
      List<? extends Hyperrectangle> kernels = (List<? extends Hyperrectangle>) field(qs, "kernels");
      Diag d = new Diag();
      d.minWeight = Double.POSITIVE_INFINITY;
      for (double w : weights) {
        d.weightSum += w;
        d.minWeight = Math.min(d.minWeight, w);
        if (w < 0) {
          d.negativeWeights++;
        }
      }
      d.kernels = kernels.size();
      for (Hyperrectangle k : kernels) {
        for (Pair<Double, Double> side : k.intervals) {
          if (side.getLeft() < 0.0 || side.getRight() > 1.0) {
            d.kernelsOutside++;
            break;
          }
        }
      }
      d.domainMass = qs.answer(domain.toQuery());
      return d;
    } catch (Exception e) {
      return null;
    }
  }

  private static void record(PolicyResult res, Fit f) {
    res.fits++;
    res.fitNanos += f.nanos;
    res.fitCpuNanos += f.cpuNanos;
    res.lastFitNanos = f.nanos;
    res.maxFitNanos = Math.max(res.maxFitNanos, f.nanos);
    res.degenerateTrainingSkipped += f.skippedDegenerate;
    res.finalParams = f.nParams;
    res.finalTrain = f.nTrain;
    res.maxParams = Math.max(res.maxParams, f.nParams);
    Diag d = diagnose(f.model);
    res.finalDiag = d;
    if (d != null) {
      res.domainMassMin = Math.min(res.domainMassMin, d.domainMass);
      res.domainMassMax = Math.max(res.domainMassMax, d.domainMass);
      res.minWeight = Math.min(res.minWeight, d.minWeight);
      if (d.negativeWeights > 0) {
        res.fitsWithNegativeWeights++;
      }
      if (d.kernelsOutside > 0) {
        res.fitsWithKernelsOutside++;
      }
    }
  }

  private static void progress(PolicyResult res, int round, boolean force) {
    long now = System.nanoTime();
    if (!force && now - lastProgressNanos < 5_000_000_000L) {
      return;
    }
    lastProgressNanos = now;
    System.err.println(String.format(
        "PROGRESS policy=%s round=%d/%d fits=%d n_train=%d n_params=%d fit_seconds=%.3f last_fit_seconds=%.3f elapsed=%.1f",
        res.name, round, rounds, res.fits, res.finalTrain, res.finalParams, res.fitNanos / 1e9,
        res.lastFitNanos / 1e9, (now - startNanos) / 1e9));
    System.err.flush();
  }

  private static PolicyResult run(String policy) {
    PolicyResult res = new PolicyResult(policy, rounds - warmup);
    long begin = System.nanoTime();
    boolean refits = !policy.equals("frozen");
    int every = policy.equals("every") ? 1 : period;

    revealed = warmup;                       // the warmup labels are the only ones available at the start
    Fit current = fit(1, warmup);
    if (current == null) {
      throw new IllegalStateException("no box with positive volume in the warmup rounds 1.." + warmup);
    }
    record(res, current);
    progress(res, warmup, true);

    for (int r = warmup + 1; r <= rounds; r++) {
      // 1. predict round r; the current model was fitted on rounds <= revealed = r - 1
      if (revealed != r - 1) {
        throw new AssertionError("protocol error at round " + r);
      }
      double p;
      if (degenerate[r - 1]) {
        p = 0.0;
        res.degeneratePredictions++;
      } else {
        long t0 = System.nanoTime();
        p = current.model.answer(queries[r - 1]);
        res.predictionNanos += System.nanoTime() - t0;
        if (Double.isNaN(p) || Double.isInfinite(p)) {
          res.nonfinite++;
          p = 0.0;
        }
      }
      res.predictions[r - warmup - 1] = p;

      // 2. the label of round r is revealed
      revealed = r;

      // 3. scheduled refit; the new model is first used at round r + 1
      if (refits && r < rounds && (r - warmup) % every == 0) {
        int from = window == 0 ? 1 : Math.max(1, r - window + 1);
        try {
          Fit next = fit(from, r);
          if (next == null) {
            res.skippedFits++;               // every box in the window is degenerate: keep the old model
          } else {
            current = next;
            record(res, next);
          }
        } catch (RuntimeException e) {
          res.failedFits++;                  // keep the old model, but never silently
          System.err.println("WARNING policy=" + policy + " refit after round " + r + " failed: " + e);
        }
        progress(res, r, false);
      }
    }
    res.totalNanos = System.nanoTime() - begin;
    progress(res, rounds, true);
    return res;
  }

  /**
   * Two fits of a tiny problem with the same seed must agree bit for bit. They do not if the classes on
   * the classpath were built without deterministic-sampling.patch. The call also loads the native BLAS.
   */
  private static void checkSeededBuild() {
    Random gen = new Random(20260913L);
    List<Assertion> train = new ArrayList<>();
    List<Query> probes = new ArrayList<>();
    for (int i = 0; i < 12; i++) {
      HashMap<Integer, Pair<Double, Double>> box = new HashMap<>();
      double volume = 1.0;
      for (int j = 0; j < dim; j++) {
        double a = 0.7 * gen.nextDouble();
        double b = a + 0.05 + 0.25 * gen.nextDouble();
        box.put(j, Pair.of(a, b));
        volume *= b - a;
      }
      if (i < 8) {
        train.add(new Assertion(new Query(box), volume));
      } else {
        probes.add(new Query(box));
      }
    }
    QuickSel first = solve(train, -1, 7L);
    QuickSel second = solve(train, -1, 7L);
    for (Query q : probes) {
      if (Double.doubleToLongBits(first.answer(q)) != Double.doubleToLongBits(second.answer(q))) {
        throw new IllegalStateException("QuickSel is not reproducible under a fixed seed; the classpath must "
            + "contain the classes built with deterministic-sampling.patch (see baselines/setup.sh)");
      }
    }
  }

  private static boolean numeric(String token) {
    try {
      Double.parseDouble(token.trim());
      return true;
    } catch (NumberFormatException e) {
      return false;
    }
  }

  private static double unit(double v, String what, int line) {
    if (Double.isNaN(v) || v < -BOUND_TOL || v > 1.0 + BOUND_TOL) {
      throw new IllegalArgumentException(what + " outside [0,1] on input line " + line + ": " + v);
    }
    return Math.min(1.0, Math.max(0.0, v));
  }

  private static void read(Path input) throws Exception {
    List<double[]> rows = new ArrayList<>();
    try (BufferedReader reader = Files.newBufferedReader(input, StandardCharsets.UTF_8)) {
      String line;
      int lineNo = 0;
      boolean first = true;
      while ((line = reader.readLine()) != null) {
        lineNo++;
        if (line.trim().isEmpty()) {
          continue;
        }
        String[] parts = line.split(",");
        if (first) {
          first = false;
          if (!numeric(parts[0])) {
            continue;                       // header
          }
        }
        if (parts.length != 2 * dim + 1) {
          throw new IllegalArgumentException("input line " + lineNo + ": expected " + (2 * dim + 1)
              + " columns (lo_1..lo_d,hi_1..hi_d,label) for --dim " + dim + ", found " + parts.length);
        }
        double[] v = new double[2 * dim + 1];
        for (int j = 0; j < v.length; j++) {
          v[j] = unit(Double.parseDouble(parts[j].trim()), j < 2 * dim ? "bound" : "label", lineNo);
        }
        rows.add(v);
      }
    }
    rounds = rows.size();
    queries = new Query[rounds];
    labels = new double[rounds];
    degenerate = new boolean[rounds];
    for (int t = 0; t < rounds; t++) {
      double[] v = rows.get(t);
      HashMap<Integer, Pair<Double, Double>> box = new HashMap<>();
      for (int j = 0; j < dim; j++) {
        double lo = v[j], hi = v[dim + j];
        if (!(hi > lo)) {
          degenerate[t] = true;             // zero (or negative) extent: no volume
        }
        box.put(j, Pair.of(lo, hi));
      }
      queries[t] = new Query(box);
      labels[t] = v[2 * dim];
    }
  }

  private static String num(double v) {
    return Double.isNaN(v) || Double.isInfinite(v) ? "null" : Double.toString(v);
  }

  private static String json(Map<String, Object> map, String indent) {
    StringBuilder sb = new StringBuilder("{\n");
    int i = 0;
    for (Map.Entry<String, Object> e : map.entrySet()) {
      sb.append(indent).append("  \"").append(e.getKey()).append("\": ");
      Object v = e.getValue();
      if (v == null) {
        sb.append("null");
      } else if (v instanceof Map) {
        @SuppressWarnings("unchecked")
        Map<String, Object> inner = (Map<String, Object>) v;
        sb.append(json(inner, indent + "  "));
      } else if (v instanceof Double) {
        sb.append(num((Double) v));
      } else if (v instanceof Number || v instanceof Boolean) {
        sb.append(v);
      } else {
        sb.append('"').append(v.toString().replace("\\", "\\\\").replace("\"", "\\\"")).append('"');
      }
      sb.append(++i < map.size() ? ",\n" : "\n");
    }
    return sb.append(indent).append("}").toString();
  }

  private static Map<String, Object> describe(PolicyResult r) {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("n_fits", r.fits);
    m.put("fit_seconds", r.fitNanos / 1e9);
    m.put("fit_cpu_seconds", r.fitCpuNanos / 1e9);
    m.put("prediction_seconds", r.predictionNanos / 1e9);
    m.put("nonfinite", r.nonfinite);
    m.put("n_params", r.finalParams);
    m.put("n_train_final", r.finalTrain);
    m.put("max_params", r.maxParams);
    m.put("last_fit_seconds", r.lastFitNanos / 1e9);
    m.put("max_fit_seconds", r.maxFitNanos / 1e9);
    m.put("total_seconds", r.totalNanos / 1e9);
    m.put("skipped_fits", r.skippedFits);
    m.put("failed_fits", r.failedFits);
    m.put("degenerate_predictions", r.degeneratePredictions);
    m.put("degenerate_training_skipped", r.degenerateTrainingSkipped);
    m.put("fits_with_negative_weights", r.fitsWithNegativeWeights);
    m.put("fits_with_kernels_outside_domain", r.fitsWithKernelsOutside);
    m.put("min_weight_over_fits", r.minWeight);
    m.put("domain_mass_min_over_fits", r.domainMassMin);
    m.put("domain_mass_max_over_fits", r.domainMassMax);
    if (r.finalDiag != null) {
      m.put("final_weight_sum", r.finalDiag.weightSum);
      m.put("final_min_weight", r.finalDiag.minWeight);
      m.put("final_negative_weights", r.finalDiag.negativeWeights);
      m.put("final_kernels_outside_domain", r.finalDiag.kernelsOutside);
      m.put("final_domain_mass", r.finalDiag.domainMass);
    }
    return m;
  }

  /**
   * With --watch-stdin the process ends as soon as its standard input reaches end-of-file. The Python
   * adapter holds the other end of that pipe, so a long run does not survive a caller that was killed.
   */
  private static void exitAtEndOfInput() {
    Thread watcher = new Thread(() -> {
      try {
        while (System.in.read() != -1) {
          // ignore anything written to the pipe
        }
      } catch (java.io.IOException e) {
        // treated like end-of-file
      }
      System.err.println("QuickSelStream: standard input closed, the calling process is gone; exiting");
      Runtime.getRuntime().halt(4);
    }, "stdin-watch");
    watcher.setDaemon(true);
    watcher.start();
  }

  private static void usage() {
    System.err.println("usage: QuickSelStream --in rounds.csv --dim d --warmup W [--period P] [--window N] "
        + "[--max-vars M] [--seed S] [--policies frozen,periodic,every] --out predictions.csv "
        + "--timing timing.json [--verbose] [--watch-stdin]");
  }

  public static void main(String[] args) {
    try {
      execute(args);
    } catch (OutOfMemoryError e) {
      System.err.println("QuickSelStream ERROR: " + e + " (the solver builds several dense m-by-m matrices, "
          + "m = number of subpopulations; raise -Xmx or lower --max-vars)");
      System.exit(3);
    } catch (Throwable t) {
      System.err.println("QuickSelStream ERROR: " + t);
      t.printStackTrace();
      System.exit(1);
    }
    System.exit(0);
  }

  private static void execute(String[] args) throws Exception {
    Map<String, String> opt = new HashMap<>();
    for (int i = 0; i < args.length; i++) {
      String a = args[i];
      if (a.equals("--verbose")) {
        verbose = true;
      } else if (a.equals("--watch-stdin")) {
        exitAtEndOfInput();
      } else if (a.startsWith("--")) {
        if (i + 1 >= args.length) {
          usage();
          throw new IllegalArgumentException("missing value for " + a);
        }
        opt.put(a.substring(2), args[++i]);
      } else if (!opt.containsKey("in")) {
        opt.put("in", a);
      } else {
        usage();
        throw new IllegalArgumentException("unexpected argument " + a);
      }
    }
    for (String required : new String[] {"in", "dim", "warmup", "out", "timing"}) {
      if (!opt.containsKey(required)) {
        usage();
        throw new IllegalArgumentException("missing --" + required);
      }
    }
    dim = Integer.parseInt(opt.get("dim"));
    warmup = Integer.parseInt(opt.get("warmup"));
    period = Integer.parseInt(opt.getOrDefault("period", "20"));
    window = Integer.parseInt(opt.getOrDefault("window", "0"));
    maxVars = Integer.parseInt(opt.getOrDefault("max-vars", "0"));
    seed = Long.parseLong(opt.getOrDefault("seed", "0"));
    List<String> policies = new ArrayList<>();
    for (String p : opt.getOrDefault("policies", "frozen,periodic,every").split(",")) {
      p = p.trim();
      if (!Arrays.asList("frozen", "periodic", "every").contains(p) || policies.contains(p)) {
        throw new IllegalArgumentException("--policies takes distinct names out of frozen,periodic,every: " + p);
      }
      policies.add(p);
    }
    if (dim < 1) {
      throw new IllegalArgumentException("--dim must be positive");
    }
    if (period < 1 || window < 0) {
      throw new IllegalArgumentException("--period must be >= 1 and --window >= 0");
    }
    if (maxVars == 1) {
      throw new IllegalArgumentException("--max-vars must be <= 0 (authors' rule) or >= 2");
    }

    read(Paths.get(opt.get("in")));
    if (warmup < 1 || warmup >= rounds) {
      throw new IllegalArgumentException("need 1 <= warmup < rounds, got warmup " + warmup + " and " + rounds + " rounds");
    }
    List<Pair<Double, Double>> sides = new ArrayList<>();
    for (int j = 0; j < dim; j++) {
      sides.add(Pair.of(0.0, 1.0));
    }
    domain = new Hyperrectangle(sides);
    kernelRand = libraryRandom();

    startNanos = System.nanoTime();
    checkSeededBuild();

    List<PolicyResult> results = new ArrayList<>();
    for (String p : policies) {
      results.add(run(p));
    }

    Path out = Paths.get(opt.get("out"));
    try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
      w.write("round");
      for (PolicyResult r : results) {
        w.write("," + r.name);
      }
      w.write("\n");
      for (int i = 0; i < rounds - warmup; i++) {
        StringBuilder sb = new StringBuilder(Integer.toString(warmup + 1 + i));
        for (PolicyResult r : results) {
          sb.append(',').append(Double.toString(r.predictions[i]));
        }
        w.write(sb.append('\n').toString());
      }
    }

    int degenerateBoxes = 0;
    for (boolean b : degenerate) {
      if (b) {
        degenerateBoxes++;
      }
    }
    Map<String, Object> top = new LinkedHashMap<>();
    top.put("driver", "QuickSelStream");
    top.put("dim", dim);
    top.put("rounds", rounds);
    top.put("warmup", warmup);
    top.put("period", period);
    top.put("window", window);
    top.put("max_vars", maxVars);
    top.put("seed", seed);
    top.put("scored_rounds", rounds - warmup);
    top.put("degenerate_boxes", degenerateBoxes);
    top.put("subpopulation_model", "sampling");
    top.put("var_rule", maxVars > 0 ? "min(4 * n_train, " + maxVars + ")" : "min(4 * n_train, 100000)");
    top.put("penalty_lambda", 1e6);
    top.put("active_processors", Runtime.getRuntime().availableProcessors());
    top.put("max_heap_bytes", Runtime.getRuntime().maxMemory());
    top.put("elapsed_seconds", (System.nanoTime() - startNanos) / 1e9);
    Map<String, Object> perPolicy = new LinkedHashMap<>();
    for (PolicyResult r : results) {
      perPolicy.put(r.name, describe(r));
    }
    top.put("policies", perPolicy);
    Files.write(Paths.get(opt.get("timing")), (json(top, "") + "\n").getBytes(StandardCharsets.UTF_8));
  }
}
