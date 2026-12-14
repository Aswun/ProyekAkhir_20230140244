import csv
import json
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit
from pyspark.sql.column import Column, _to_java_column
from pyspark.ml import PipelineModel
from pyspark.ml.util import JavaMLReader
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator


def vector_to_array(c, dtype="float64"):
    sc = spark.sparkContext
    return Column(sc._jvm.org.apache.spark.ml.functions.vector_to_array(_to_java_column(c), dtype))

spark = (
    SparkSession.builder
    .appName("Tahap 4 - Eksperimen Threshold pada Validation")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

val_df = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/val")
test_df = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/test")

# Gunakan JavaMLReader langsung agar tidak memicu sc.textFile / cloudpickle pada Python 3.15
model = JavaMLReader(PipelineModel).load(
    "hdfs:///user/aswin/bitcoin-heist/experiments/models/tahap3_rf_baseline_pipeline_64"
)

val_pred = model.transform(val_df)
pr_auc_val = BinaryClassificationEvaluator(
    labelCol="label_bin",
    rawPredictionCol="probability",
    metricName="areaUnderPR",
).evaluate(val_pred)

val_scores = (
    val_pred.select(
        col("label_bin"),
        vector_to_array(col("probability")).getItem(0).alias("p0"),
        vector_to_array(col("probability")).getItem(1).alias("p1"),
    )
    .cache()
)
val_scores.count()

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

# Hitung TP, FP, TN, FN untuk ke-9 threshold sekaligus dalam 1 scan JVM
agg_exprs = []
for idx, t in enumerate(thresholds):
    t0 = 1.0 - t
    pred_pos = (col("p1") / lit(t)) > (col("p0") / lit(t0))
    agg_exprs.extend([
        spark_sum(when((col("label_bin") == 0) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"tn_{idx}"),
        spark_sum(when((col("label_bin") == 0) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"fp_{idx}"),
        spark_sum(when((col("label_bin") == 1) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"fn_{idx}"),
        spark_sum(when((col("label_bin") == 1) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"tp_{idx}"),
    ])

agg_row = val_scores.agg(*agg_exprs).collect()[0]

sweep_results = []
print("=== HASIL SWEEP THRESHOLD PADA VALIDATION SET ===")
print(f"PR-AUC Validation (tetap lintas threshold): {pr_auc_val:.6f}")
header_fmt = "{:>6} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>9} | {:>7}"
print(header_fmt.format("Thr", "Precision", "Recall", "F1", "F2", "BalAcc", "TN", "FP", "FN", "TP"))
print("-" * 108)

for idx, t in enumerate(thresholds):
    tn = int(agg_row[f"tn_{idx}"])
    fp = int(agg_row[f"fp_{idx}"])
    fn = int(agg_row[f"fn_{idx}"])
    tp = int(agg_row[f"tp_{idx}"])

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = (rec + tnr) / 2.0

    entry = {
        "threshold": t,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "f2": f2,
        "pr_auc": float(pr_auc_val),
        "balanced_accuracy": bal_acc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    sweep_results.append(entry)
    print(
        f"{t:6.2f} | {prec:9.5f} | {rec:9.5f} | {f1:9.5f} | {f2:9.5f} | {bal_acc:9.5f} | "
        f"{tn:9d} | {fp:7d} | {fn:9d} | {tp:7d}"
    )

# Kriteria pemilihan eksplisit:
# Precision maksimum dengan syarat Recall validation >= 0.75
eligible = [r for r in sweep_results if r["recall"] >= 0.75]
if not eligible:
    raise RuntimeError("Tidak ada threshold yang memenuhi syarat Recall validation >= 0.75!")

selected = max(eligible, key=lambda r: (r["precision"], r["f2"]))
best_t = selected["threshold"]
print("\n=== PEMILIHAN THRESHOLD PADA VALIDATION ===")
print("Kriteria eksplisit : Precision maksimum dengan syarat Recall validation >= 0.75")
print(f"Threshold terpilih : {best_t:.2f}")
print("Metrik Validation terpilih:", json.dumps(selected, indent=2))

# Terapkan threshold terpilih pada stage RandomForestClassificationModel
rf_stage = model.stages[-1]
rf_stage.setThresholds([round(1.0 - best_t, 6), round(best_t, 6)])

# Evaluasi SATU KALI pada test set menggunakan threshold yang dipilih dari validation
test_pred = model.transform(test_df).cache()
test_pred.count()

me = MulticlassClassificationEvaluator(labelCol="label_bin", predictionCol="prediction")
test_prec = me.evaluate(test_pred, {me.metricName: "precisionByLabel", me.metricLabel: 1.0})
test_rec = me.evaluate(test_pred, {me.metricName: "recallByLabel", me.metricLabel: 1.0})
test_f1 = me.evaluate(test_pred, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0})
test_pr_auc = BinaryClassificationEvaluator(
    labelCol="label_bin",
    rawPredictionCol="probability",
    metricName="areaUnderPR",
).evaluate(test_pred)

cm_test = {
    (int(r["label_bin"]), int(r["prediction"])): int(r["count"])
    for r in test_pred.groupBy("label_bin", "prediction").count().collect()
}
tn_t = cm_test.get((0, 0), 0)
fp_t = cm_test.get((0, 1), 0)
fn_t = cm_test.get((1, 0), 0)
tp_t = cm_test.get((1, 1), 0)
tnr_t = tn_t / (tn_t + fp_t) if (tn_t + fp_t) else 0.0
tpr_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0.0
bal_t = (tnr_t + tpr_t) / 2.0
f2_t = (5.0 * test_prec * test_rec / (4.0 * test_prec + test_rec)) if (4.0 * test_prec + test_rec) else 0.0

test_result = {
    "selected_threshold": best_t,
    "selection_criterion": "precision_max_with_val_recall_ge_0.75",
    "precision": float(test_prec),
    "recall": float(test_rec),
    "f1": float(test_f1),
    "f2": float(f2_t),
    "pr_auc": float(test_pr_auc),
    "balanced_accuracy": float(bal_t),
    "tn": tn_t,
    "fp": fp_t,
    "fn": fn_t,
    "tp": tp_t,
}

print("\n=== EVALUASI SATU KALI PADA TEST SET (THRESHOLD TERPILIH) ===")
print(json.dumps(test_result, indent=2))

# Simpan hasil lokal dan ke HDFS
os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap4_threshold_sweep.json", "w") as f:
    json.dump({"validation_sweep": sweep_results, "selected_validation": selected, "test_evaluation": test_result}, f, indent=2)

csv_cols = ["threshold", "precision", "recall", "f1", "f2", "pr_auc", "balanced_accuracy", "tn", "fp", "fn", "tp"]
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap4_threshold_validation.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_cols)
    writer.writeheader()
    writer.writerows(sweep_results)

# Simpan tabel sweep ke HDFS via pure-JVM SQL stack
stack_rows = ", ".join(
    f"CAST({r['threshold']!r} AS DOUBLE), CAST({r['precision']!r} AS DOUBLE), CAST({r['recall']!r} AS DOUBLE), "
    f"CAST({r['f1']!r} AS DOUBLE), CAST({r['f2']!r} AS DOUBLE), CAST({r['pr_auc']!r} AS DOUBLE), "
    f"CAST({r['balanced_accuracy']!r} AS DOUBLE), CAST({r['tn']} AS BIGINT), CAST({r['fp']} AS BIGINT), "
    f"CAST({r['fn']} AS BIGINT), CAST({r['tp']} AS BIGINT)"
    for r in sweep_results
)
hdfs_df = spark.sql(
    f"SELECT stack({len(sweep_results)}, {stack_rows}) AS "
    "(threshold, precision, recall, f1, f2, pr_auc, balanced_accuracy, tn, fp, fn, tp)"
)
hdfs_df.coalesce(1).write.mode("overwrite").option("header", True).csv(
    "hdfs:///user/aswin/bitcoin-heist/experiments/tahap4_threshold/validation_sweep"
)

val_scores.unpersist()
test_pred.unpersist()
spark.stop()
