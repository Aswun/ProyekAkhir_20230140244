import csv
import gc
import json
import os
import time
from pyspark.storagelevel import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit
from pyspark.sql.column import Column, _to_java_column
from pyspark.ml import PipelineModel
from pyspark.ml.util import JavaMLReader
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator


def vector_to_array(c, dtype="float64"):
    sc = spark.sparkContext
    return Column(sc._jvm.org.apache.spark.ml.functions.vector_to_array(_to_java_column(c), dtype))


# Gunakan local[4], driver memory 2200m, dan maxMemoryInMB=64 per task
# agar agregasi histogram pohon mendalam (D=14, T=50..100) tidak melebihi Java heap
spark = (
    SparkSession.builder
    .appName("Tahap 6 - Eksperimen Parameter Random Forest Bertahap")
    .master("local[4]")
    .config("spark.driver.memory", "2200m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap5_class_weights.json") as f:
    t5 = json.load(f)

w0 = float(t5["selected_calibrated"]["w0"])
w1 = float(t5["selected_calibrated"]["w1"])
weight_name = t5["selected_calibrated"]["config_name"]
print(f"Menggunakan bobot terbaik dari Tahap 5: {weight_name} (w0={w0:.5f}, w1={w1:.5f}, rasio={w1/w0:.2f}:1)")

features = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]
assembler = VectorAssembler(inputCols=features, outputCol="features")

train_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/train")
val_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/val")
test_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/test")

train_vec = (
    assembler.transform(train_raw)
    .withColumn("trainWeight", when(col("label_bin") == 1, lit(w1)).otherwise(lit(w0)))
    .select("features", "label_bin", "trainWeight")
    .persist(StorageLevel.MEMORY_AND_DISK)
)
val_vec = assembler.transform(val_raw).select("features", "label_bin")
train_vec.count()

# Grid threshold rapat (resolusi 0.01 dari 0.10 s.d. 0.90) dievaluasi pada validation
candidate_thresholds = [round(0.10 + 0.01 * i, 2) for i in range(81)]


def get_jvm_mem_mb():
    rt = spark._jvm.Runtime.getRuntime()
    used = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
    total = rt.totalMemory() / (1024.0 * 1024.0)
    max_m = rt.maxMemory() / (1024.0 * 1024.0)
    return round(used, 1), round(total, 1), round(max_m, 1)


os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
ckpt_path = "/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap6_checkpoint.json"
all_runs = {}
if os.path.exists(ckpt_path):
    with open(ckpt_path) as f:
        saved = json.load(f)
    for k_str, v in saved.items():
        all_runs[tuple(map(int, k_str.split("_")))] = v


def save_ckpt():
    serializable = {f"{k[0]}_{k[1]}_{k[2]}_{k[3]}": v for k, v in all_runs.items()}
    with open(ckpt_path, "w") as f:
        json.dump(serializable, f, indent=2)


def run_rf_config(stage_label, num_trees, max_depth, max_bins, min_inst):
    key = (num_trees, max_depth, max_bins, min_inst)
    if key in all_runs:
        print(f"  [Reuse] T={num_trees}, D={max_depth}, Bins={max_bins}, MinInst={min_inst}")
        return all_runs[key]

    gc.collect()
    spark._jvm.System.gc()

    rf = RandomForestClassifier(
        labelCol="label_bin",
        featuresCol="features",
        weightCol="trainWeight",
        numTrees=num_trees,
        maxDepth=max_depth,
        maxBins=max_bins,
        minInstancesPerNode=min_inst,
        featureSubsetStrategy="sqrt",
        maxMemoryInMB=64,
        seed=42,
    )
    t0 = time.time()
    rf_model = rf.fit(train_vec)
    train_sec = time.time() - t0
    used_mb, total_mb, max_mb = get_jvm_mem_mb()

    model_hdfs_path = (
        f"hdfs:///user/aswin/bitcoin-heist/experiments/tahap6_rf_params/models/"
        f"T{num_trees}_D{max_depth}_B{max_bins}_M{min_inst}"
    )
    PipelineModel(stages=[assembler, rf_model]).write().overwrite().save(model_hdfs_path)

    t_eval0 = time.time()
    val_pred = rf_model.transform(val_vec).persist(StorageLevel.MEMORY_AND_DISK)
    val_pred.count()
    pr_auc = BinaryClassificationEvaluator(
        labelCol="label_bin", rawPredictionCol="probability", metricName="areaUnderPR"
    ).evaluate(val_pred)

    scores = val_pred.select(
        col("label_bin"),
        vector_to_array(col("probability")).getItem(0).alias("p0"),
        vector_to_array(col("probability")).getItem(1).alias("p1"),
    )
    agg_exprs = []
    for idx, t in enumerate(candidate_thresholds):
        t0_c = 1.0 - t
        pred_pos = (col("p1") / lit(t)) > (col("p0") / lit(t0_c))
        agg_exprs.extend([
            spark_sum(when((col("label_bin") == 0) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"tn_{idx}"),
            spark_sum(when((col("label_bin") == 0) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"fp_{idx}"),
            spark_sum(when((col("label_bin") == 1) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"fn_{idx}"),
            spark_sum(when((col("label_bin") == 1) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"tp_{idx}"),
        ])
    row = scores.agg(*agg_exprs).collect()[0]
    val_pred.unpersist()
    eval_sec = time.time() - t_eval0

    # Lepaskan referensi model dari memori JVM segera setelah disimpan ke HDFS
    del rf_model
    gc.collect()
    spark._jvm.System.gc()

    grid = []
    for idx, t in enumerate(candidate_thresholds):
        tn, fp = int(row[f"tn_{idx}"]), int(row[f"fp_{idx}"])
        fn, tp = int(row[f"fn_{idx}"]), int(row[f"tp_{idx}"])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        bal = (rec + tnr) / 2.0
        grid.append({
            "threshold": t,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "f2": f2,
            "pr_auc": float(pr_auc),
            "balanced_accuracy": bal,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    m_def = next(r for r in grid if abs(r["threshold"] - 0.50) < 1e-9)
    elig = [r for r in grid if r["recall"] >= 0.75]
    m_cal = max(elig, key=lambda r: (r["precision"], r["pr_auc"])) if elig else max(grid, key=lambda r: r["f2"])
    m_best_f1 = max(grid, key=lambda r: r["f1"])

    record = {
        "stage": stage_label,
        "numTrees": num_trees,
        "maxDepth": max_depth,
        "maxBins": max_bins,
        "minInstancesPerNode": min_inst,
        "weight_ratio": round(w1 / w0, 4),
        "train_seconds": round(train_sec, 3),
        "eval_seconds": round(eval_sec, 3),
        "jvm_used_mb": used_mb,
        "jvm_total_mb": total_mb,
        "jvm_max_mb": max_mb,
        "model_hdfs_path": model_hdfs_path,
        "pr_auc": float(pr_auc),
        "val_thr050": m_def,
        "val_calibrated": m_cal,
        "val_best_f1": m_best_f1,
    }
    all_runs[key] = record
    save_ckpt()
    print(
        f"  [{stage_label}] T={num_trees}, D={max_depth}, Bins={max_bins}, MinInst={min_inst} | "
        f"train={train_sec:.2f}s, JVM={used_mb}/{max_mb}MB | PR-AUC={pr_auc:.5f} | "
        f"@0.50(P={m_def['precision']:.5f}, R={m_def['recall']:.5f}, F1={m_def['f1']:.5f}) | "
        f"@cal_t={m_cal['threshold']:.2f}(P={m_cal['precision']:.5f}, R={m_cal['recall']:.5f}, F1={m_cal['f1']:.5f}, FP={m_cal['fp']}, FN={m_cal['fn']})"
    )
    return record


def score_candidate(rec):
    # Pilih struktur pohon berdasarkan validation: syarat Recall >= 0.75 tercapai, maksimalkan Precision & PR-AUC
    cal = rec["val_calibrated"]
    meets = 1 if cal["recall"] >= 0.75 else 0
    return (meets, round(cal["precision"], 6), round(rec["pr_auc"], 6))


print("\n=== TAHAP 6.1: UJI maxBins (32 vs 128) ===")
c_bins = [run_rf_config("6.1_maxBins", 20, 10, b, 1) for b in [32, 128]]
best_bins = max(c_bins, key=score_candidate)["maxBins"]
print("-> maxBins terpilih:", best_bins)

print("\n=== TAHAP 6.2: UJI maxDepth (10, 12, 14) ===")
c_depth = [run_rf_config("6.2_maxDepth", 20, d, best_bins, 1) for d in [10, 12, 14]]
best_depth = max(c_depth, key=score_candidate)["maxDepth"]
print("-> maxDepth terpilih:", best_depth)

print("\n=== TAHAP 6.3: UJI minInstancesPerNode (1 vs 10) ===")
c_mininst = [run_rf_config("6.3_minInstances", 20, best_depth, best_bins, m) for m in [1, 10]]
best_mininst = max(c_mininst, key=score_candidate)["minInstancesPerNode"]
print("-> minInstancesPerNode terpilih:", best_mininst)

print("\n=== TAHAP 6.4: UJI numTrees (20, 50, 100) ===")
c_trees = [run_rf_config("6.4_numTrees", t_n, best_depth, best_bins, best_mininst) for t_n in [20, 50, 100]]
best_overall = max(all_runs.values(), key=score_candidate)

print("\n=== KONFIGURASI PARAMETER RF TERBAIK DI VALIDATION ===")
print(json.dumps(best_overall, indent=2))

train_vec.unpersist()

# Muat ulang hanya model pemenang dari HDFS via JavaMLReader dan evaluasi SATU KALI pada test set
best_pipe = JavaMLReader(PipelineModel).load(best_overall["model_hdfs_path"])
best_thr = best_overall["val_calibrated"]["threshold"]
best_pipe.stages[-1].setThresholds([round(1.0 - best_thr, 6), round(best_thr, 6)])

pred_test = best_pipe.transform(test_raw).persist(StorageLevel.MEMORY_AND_DISK)
pred_test.count()
me = MulticlassClassificationEvaluator(labelCol="label_bin", predictionCol="prediction")
t_prec = me.evaluate(pred_test, {me.metricName: "precisionByLabel", me.metricLabel: 1.0})
t_rec = me.evaluate(pred_test, {me.metricName: "recallByLabel", me.metricLabel: 1.0})
t_f1 = me.evaluate(pred_test, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0})
t_prauc = BinaryClassificationEvaluator(
    labelCol="label_bin", rawPredictionCol="probability", metricName="areaUnderPR"
).evaluate(pred_test)

cm_t = {
    (int(r["label_bin"]), int(r["prediction"])): int(r["count"])
    for r in pred_test.groupBy("label_bin", "prediction").count().collect()
}
tn_t, fp_t = cm_t.get((0, 0), 0), cm_t.get((0, 1), 0)
fn_t, tp_t = cm_t.get((1, 0), 0), cm_t.get((1, 1), 0)
bal_t = ((tn_t / (tn_t + fp_t)) + (tp_t / (tp_t + fn_t))) / 2.0
f2_t = (5.0 * t_prec * t_rec / (4.0 * t_prec + t_rec)) if (4.0 * t_prec + t_rec) else 0.0
pred_test.unpersist()

test_metrics = {
    "numTrees": best_overall["numTrees"],
    "maxDepth": best_overall["maxDepth"],
    "maxBins": best_overall["maxBins"],
    "minInstancesPerNode": best_overall["minInstancesPerNode"],
    "w0": w0,
    "w1": w1,
    "threshold": best_thr,
    "precision": float(t_prec),
    "recall": float(t_rec),
    "f1": float(t_f1),
    "f2": float(f2_t),
    "pr_auc": float(t_prauc),
    "balanced_accuracy": float(bal_t),
    "tn": tn_t,
    "fp": fp_t,
    "fn": fn_t,
    "tp": tp_t,
}
print("\n=== EVALUASI PEMENANG TAHAP 6 PADA TEST SET ===")
print(json.dumps(test_metrics, indent=2))

best_pipe.write().overwrite().save(
    "hdfs:///user/aswin/bitcoin-heist/experiments/models/tahap6_rf_best_params"
)

flat_rows = []
for rec in all_runs.values():
    cal = rec["val_calibrated"]
    def50 = rec["val_thr050"]
    bf1 = rec["val_best_f1"]
    flat_rows.append({
        "stage": rec["stage"],
        "numTrees": rec["numTrees"],
        "maxDepth": rec["maxDepth"],
        "maxBins": rec["maxBins"],
        "minInstancesPerNode": rec["minInstancesPerNode"],
        "weight_ratio": rec["weight_ratio"],
        "train_seconds": rec["train_seconds"],
        "eval_seconds": rec["eval_seconds"],
        "jvm_used_mb": rec["jvm_used_mb"],
        "pr_auc_val": rec["pr_auc"],
        "prec_val_thr050": def50["precision"],
        "rec_val_thr050": def50["recall"],
        "f1_val_thr050": def50["f1"],
        "cal_threshold": cal["threshold"],
        "prec_val_cal": cal["precision"],
        "rec_val_cal": cal["recall"],
        "f1_val_cal": cal["f1"],
        "f2_val_cal": cal["f2"],
        "bal_acc_val_cal": cal["balanced_accuracy"],
        "tn_val_cal": cal["tn"],
        "fp_val_cal": cal["fp"],
        "fn_val_cal": cal["fn"],
        "tp_val_cal": cal["tp"],
        "best_f1_thr_val": bf1["threshold"],
        "best_f1_prec_val": bf1["precision"],
        "best_f1_rec_val": bf1["recall"],
        "best_f1_val": bf1["f1"],
    })

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap6_rf_params.json", "w") as f:
    json.dump(
        {
            "adopted_weights": {"config_name": weight_name, "w0": w0, "w1": w1},
            "runs": flat_rows,
            "best_validation": best_overall,
            "test_evaluation": test_metrics,
        },
        f,
        indent=2,
    )

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap6_rf_params_validation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
    w.writeheader()
    w.writerows(flat_rows)

stack_rows = ", ".join(
    f"'{r['stage']}', CAST({r['numTrees']} AS INT), CAST({r['maxDepth']} AS INT), CAST({r['maxBins']} AS INT), "
    f"CAST({r['minInstancesPerNode']} AS INT), CAST({r['train_seconds']!r} AS DOUBLE), CAST({r['jvm_used_mb']!r} AS DOUBLE), "
    f"CAST({r['pr_auc_val']!r} AS DOUBLE), CAST({r['cal_threshold']!r} AS DOUBLE), CAST({r['prec_val_cal']!r} AS DOUBLE), "
    f"CAST({r['rec_val_cal']!r} AS DOUBLE), CAST({r['f1_val_cal']!r} AS DOUBLE), CAST({r['bal_acc_val_cal']!r} AS DOUBLE), "
    f"CAST({r['fp_val_cal']} AS BIGINT), CAST({r['fn_val_cal']} AS BIGINT)"
    for r in flat_rows
)
spark.sql(
    f"SELECT stack({len(flat_rows)}, {stack_rows}) AS "
    "(stage, numTrees, maxDepth, maxBins, minInstancesPerNode, train_seconds, jvm_used_mb, "
    "pr_auc_val, cal_threshold, prec_val_cal, rec_val_cal, f1_val_cal, bal_acc_val_cal, fp_val_cal, fn_val_cal)"
).coalesce(1).write.mode("overwrite").option("header", True).csv(
    "hdfs:///user/aswin/bitcoin-heist/experiments/tahap6_rf_params/validation_runs"
)

spark.stop()
