import csv
import json
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit
from pyspark.sql.column import Column, _to_java_column
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator


def vector_to_array(c, dtype="float64"):
    sc = spark.sparkContext
    return Column(sc._jvm.org.apache.spark.ml.functions.vector_to_array(_to_java_column(c), dtype))

spark = (
    SparkSession.builder
    .appName("Tahap 5 - Eksperimen Bobot Kelas")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

features = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]

train_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/train")
val_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/val")
test_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/test")

counts = {
    int(r["label_bin"]): int(r["count"])
    for r in train_raw.groupBy("label_bin").count().collect()
}
n_train = sum(counts.values())
n_0, n_1 = counts[0], counts[1]
w0_bal = n_train / (2.0 * n_0)
w1_bal = n_train / (2.0 * n_1)

assembler = VectorAssembler(inputCols=features, outputCol="features")
assembler_model = assembler.fit(train_raw) if hasattr(assembler, "fit") else assembler

train_vec_base = assembler.transform(train_raw).select("features", "label_bin").cache()
val_vec = assembler.transform(val_raw).select("features", "label_bin").cache()
train_vec_base.count()
val_vec.count()

weight_configs = [
    {"name": "1_unweighted_1_1", "label": "Tanpa pembobotan (1:1)", "w0": 1.0, "w1": 1.0},
    {"name": "2_balanced_full", "label": f"Seimbang penuh ({w1_bal/w0_bal:.2f}:1)", "w0": w0_bal, "w1": w1_bal},
    {"name": "3_ratio_8_1", "label": "Rasio bobot 8:1", "w0": 1.0, "w1": 8.0},
    {"name": "4_ratio_10_1", "label": "Rasio bobot 10:1", "w0": 1.0, "w1": 10.0},
    {"name": "5_ratio_12_1", "label": "Rasio bobot 12:1", "w0": 1.0, "w1": 12.0},
]

candidate_thresholds = [round(0.15 + 0.05 * i, 2) for i in range(16)]  # 0.15 s.d. 0.90


def eval_threshold_grid(pred_df, pr_auc_value):
    scores = pred_df.select(
        col("label_bin"),
        vector_to_array(col("probability")).getItem(0).alias("p0"),
        vector_to_array(col("probability")).getItem(1).alias("p1"),
    )
    agg_exprs = []
    for idx, t in enumerate(candidate_thresholds):
        t0 = 1.0 - t
        pred_pos = (col("p1") / lit(t)) > (col("p0") / lit(t0))
        agg_exprs.extend([
            spark_sum(when((col("label_bin") == 0) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"tn_{idx}"),
            spark_sum(when((col("label_bin") == 0) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"fp_{idx}"),
            spark_sum(when((col("label_bin") == 1) & (~pred_pos), lit(1)).otherwise(lit(0))).alias(f"fn_{idx}"),
            spark_sum(when((col("label_bin") == 1) & pred_pos, lit(1)).otherwise(lit(0))).alias(f"tp_{idx}"),
        ])
    row = scores.agg(*agg_exprs).collect()[0]
    grid = []
    for idx, t in enumerate(candidate_thresholds):
        tn = int(row[f"tn_{idx}"])
        fp = int(row[f"fp_{idx}"])
        fn = int(row[f"fn_{idx}"])
        tp = int(row[f"tp_{idx}"])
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
            "pr_auc": float(pr_auc_value),
            "balanced_accuracy": bal,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })
    return grid


val_default_results = []
val_calibrated_results = []
trained_models = {}

print("=== EKSPERIMEN BOBOT KELAS PADA VALIDATION ===")
for cfg in weight_configs:
    train_weighted = train_vec_base.withColumn(
        "trainWeight",
        when(col("label_bin") == 1, lit(float(cfg["w1"]))).otherwise(lit(float(cfg["w0"]))),
    )
    rf = RandomForestClassifier(
        labelCol="label_bin",
        featuresCol="features",
        weightCol="trainWeight",
        numTrees=20,
        maxDepth=10,
        featureSubsetStrategy="sqrt",
        seed=42,
    )
    t0 = time.time()
    rf_model = rf.fit(train_weighted)
    elapsed = time.time() - t0

    val_pred = rf_model.transform(val_vec).cache()
    val_pred.count()

    pr_auc_val = BinaryClassificationEvaluator(
        labelCol="label_bin",
        rawPredictionCol="probability",
        metricName="areaUnderPR",
    ).evaluate(val_pred)

    grid = eval_threshold_grid(val_pred, pr_auc_val)
    val_pred.unpersist()

    default_m = next(r for r in grid if abs(r["threshold"] - 0.50) < 1e-9)
    default_entry = {
        "config_name": cfg["name"],
        "config_label": cfg["label"],
        "w0": cfg["w0"],
        "w1": cfg["w1"],
        "weight_ratio": cfg["w1"] / cfg["w0"],
        "train_seconds": round(elapsed, 3),
        **default_m,
    }
    val_default_results.append(default_entry)

    # Juga catat titik operasi terkalibrasi (Recall_val >= 0.75, maksimalkan Precision)
    elig = [r for r in grid if r["recall"] >= 0.75]
    best_cal = max(elig, key=lambda r: (r["precision"], r["f2"])) if elig else max(grid, key=lambda r: r["f2"])
    cal_entry = {
        "config_name": cfg["name"],
        "config_label": cfg["label"],
        "w0": cfg["w0"],
        "w1": cfg["w1"],
        "weight_ratio": cfg["w1"] / cfg["w0"],
        "train_seconds": round(elapsed, 3),
        **best_cal,
    }
    val_calibrated_results.append(cal_entry)
    trained_models[cfg["name"]] = rf_model

    print(
        f"[{cfg['name']}] time={elapsed:.2f}s | PR-AUC={pr_auc_val:.5f} | "
        f"@thr=0.50: Prec={default_m['precision']:.5f}, Rec={default_m['recall']:.5f}, "
        f"F1={default_m['f1']:.5f}, BalAcc={default_m['balanced_accuracy']:.5f}, FP={default_m['fp']}, FN={default_m['fn']} | "
        f"@cal(thr={best_cal['threshold']:.2f}): Prec={best_cal['precision']:.5f}, Rec={best_cal['recall']:.5f}, F1={best_cal['f1']:.5f}"
    )

# Kriteria pemilihan eksplisit pada validation:
# 1) Kandidat yang memenuhi Recall_val >= 0.75 (baik pada threshold default 0.50 maupun terkalibrasi di validation),
#    dipilih yang memaksimalkan Precision (dan F2/PR-AUC sebagai pemutus seri).
# Pertama periksa pemilihan murni pada threshold default 0.50 vs dengan kalibrasi threshold validation:
elig_default = [r for r in val_default_results if r["recall"] >= 0.75]
best_default_only = (
    max(elig_default, key=lambda r: (r["precision"], r["pr_auc"]))
    if elig_default
    else max(val_default_results, key=lambda r: r["f2"])
)

elig_cal = [r for r in val_calibrated_results if r["recall"] >= 0.75]
best_overall_val = max(elig_cal, key=lambda r: (r["precision"], r["pr_auc"]))

print("\n=== RINGKASAN PEMILIHAN BOBOT KELAS (HANYA DARI VALIDATION) ===")
print("Terbaik pada threshold default 0.50 :", json.dumps(best_default_only, indent=2))
print("Terbaik dengan threshold validation :", json.dumps(best_overall_val, indent=2))

# Evaluasi pilihan akhir pada test set (satu kali untuk skema terpilih pada thr=0.50 dan thr terkalibrasi)
chosen_name = best_overall_val["config_name"]
chosen_thr = best_overall_val["threshold"]
chosen_rf = trained_models[chosen_name]

# Bungkus dalam PipelineModel utuh untuk dievaluasi pada test_raw
chosen_rf.setThresholds([0.5, 0.5])
pipe_default = PipelineModel(stages=[assembler, chosen_rf])


def evaluate_on_test(pipeline_model, tag_threshold):
    pred_t = pipeline_model.transform(test_raw).cache()
    pred_t.count()
    me = MulticlassClassificationEvaluator(labelCol="label_bin", predictionCol="prediction")
    prec = me.evaluate(pred_t, {me.metricName: "precisionByLabel", me.metricLabel: 1.0})
    rec = me.evaluate(pred_t, {me.metricName: "recallByLabel", me.metricLabel: 1.0})
    f1 = me.evaluate(pred_t, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0})
    pr_auc = BinaryClassificationEvaluator(
        labelCol="label_bin", rawPredictionCol="probability", metricName="areaUnderPR"
    ).evaluate(pred_t)
    cm = {
        (int(r["label_bin"]), int(r["prediction"])): int(r["count"])
        for r in pred_t.groupBy("label_bin", "prediction").count().collect()
    }
    tn, fp = cm.get((0, 0), 0), cm.get((0, 1), 0)
    fn, tp = cm.get((1, 0), 0), cm.get((1, 1), 0)
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    bal = (tnr + tpr) / 2.0
    f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) else 0.0
    pred_t.unpersist()
    return {
        "config_name": chosen_name,
        "threshold": tag_threshold,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f2": float(f2),
        "pr_auc": float(pr_auc),
        "balanced_accuracy": float(bal),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# Evaluasi satu kali model bobot terpilih dengan threshold terkalibrasi validation pada test set
chosen_rf.setThresholds([round(1.0 - chosen_thr, 6), round(chosen_thr, 6)])
pipe_chosen = PipelineModel(stages=[assembler, chosen_rf])
test_eval_chosen = evaluate_on_test(pipe_chosen, chosen_thr)

# Jika skema terbaik pada thr=0.50 berbeda atau thr != 0.50, catat juga skema terbaik murni thr=0.50 jika sama modelnya
test_eval_default50 = None
if best_default_only["config_name"] == chosen_name and abs(chosen_thr - 0.50) < 1e-9:
    test_eval_default50 = test_eval_chosen
else:
    rf_def = trained_models[best_default_only["config_name"]]
    rf_def.setThresholds([0.5, 0.5])
    pipe_def50 = PipelineModel(stages=[assembler, rf_def])
    test_eval_default50 = evaluate_on_test(pipe_def50, 0.50)
    test_eval_default50["config_name"] = best_default_only["config_name"]

pipe_chosen.write().overwrite().save(
    "hdfs:///user/aswin/bitcoin-heist/experiments/models/tahap5_rf_best_weight"
)

print("\n=== EVALUASI PILIHAN AKHIR TAHAP 5 PADA TEST SET ===")
print("Pilihan murni thr=0.50 pada Test     :", json.dumps(test_eval_default50, indent=2))
print("Pilihan terkalibrasi val pada Test   :", json.dumps(test_eval_chosen, indent=2))

os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap5_class_weights.json", "w") as f:
    json.dump(
        {
            "validation_at_thr_0.50": val_default_results,
            "validation_at_calibrated_thr": val_calibrated_results,
            "selected_default_0.50": best_default_only,
            "selected_calibrated": best_overall_val,
            "test_eval_default_0.50": test_eval_default50,
            "test_eval_calibrated": test_eval_chosen,
        },
        f,
        indent=2,
    )

csv_fields = [
    "config_name", "config_label", "w0", "w1", "weight_ratio", "train_seconds",
    "threshold", "precision", "recall", "f1", "f2", "pr_auc", "balanced_accuracy", "tn", "fp", "fn", "tp"
]
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap5_weights_validation_thr050.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    w.writerows(val_default_results)

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap5_weights_validation_calibrated.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    w.writerows(val_calibrated_results)

stack_rows = ", ".join(
    f"'{r['config_name']}', CAST({r['weight_ratio']!r} AS DOUBLE), CAST({r['threshold']!r} AS DOUBLE), "
    f"CAST({r['precision']!r} AS DOUBLE), CAST({r['recall']!r} AS DOUBLE), CAST({r['f1']!r} AS DOUBLE), "
    f"CAST({r['pr_auc']!r} AS DOUBLE), CAST({r['balanced_accuracy']!r} AS DOUBLE), "
    f"CAST({r['tn']} AS BIGINT), CAST({r['fp']} AS BIGINT), CAST({r['fn']} AS BIGINT), CAST({r['tp']} AS BIGINT)"
    for r in val_default_results
)
spark.sql(
    f"SELECT stack({len(val_default_results)}, {stack_rows}) AS "
    "(config_name, weight_ratio, threshold, precision, recall, f1, pr_auc, balanced_accuracy, tn, fp, fn, tp)"
).coalesce(1).write.mode("overwrite").option("header", True).csv(
    "hdfs:///user/aswin/bitcoin-heist/experiments/tahap5_weights/validation_thr050"
)

train_vec_base.unpersist()
val_vec.unpersist()
spark.stop()
