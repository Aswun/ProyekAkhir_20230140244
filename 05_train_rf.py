import json
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

spark = (
    SparkSession.builder
    .appName("Reproduksi Baseline Random Forest Pipeline")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

features = [
    "year",
    "day",
    "length",
    "weight",
    "count",
    "looped",
    "neighbors",
    "income",
]


def add_balanced_weights(df):
    counts = {
        int(row["label_bin"]): int(row["count"])
        for row in df.groupBy("label_bin").count().collect()
    }
    n_rows = sum(counts.values())
    n_0 = counts.get(0, 0)
    n_1 = counts.get(1, 0)
    if n_0 == 0 or n_1 == 0:
        raise ValueError(f"Salah satu kelas kosong pada data pelatihan: {counts}")
    w0 = n_rows / (2.0 * n_0)
    w1 = n_rows / (2.0 * n_1)
    weighted_df = df.withColumn(
        "trainWeight",
        when(col("label_bin") == 1, lit(w1)).otherwise(lit(w0)),
    )
    return weighted_df, w0, w1


def evaluate_predictions(pred_df):
    pred_cached = pred_df.cache()
    pred_cached.count()

    me = MulticlassClassificationEvaluator(
        labelCol="label_bin",
        predictionCol="prediction",
    )
    precision = me.evaluate(
        pred_cached, {me.metricName: "precisionByLabel", me.metricLabel: 1.0}
    )
    recall = me.evaluate(
        pred_cached, {me.metricName: "recallByLabel", me.metricLabel: 1.0}
    )
    f1 = me.evaluate(
        pred_cached, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0}
    )
    pr_auc = BinaryClassificationEvaluator(
        labelCol="label_bin",
        rawPredictionCol="probability",
        metricName="areaUnderPR",
    ).evaluate(pred_cached)

    cm = {
        (int(row["label_bin"]), int(row["prediction"])): int(row["count"])
        for row in pred_cached.groupBy("label_bin", "prediction").count().collect()
    }
    tn = cm.get((0, 0), 0)
    fp = cm.get((0, 1), 0)
    fn = cm.get((1, 0), 0)
    tp = cm.get((1, 1), 0)

    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0
    balanced_acc = (recall_pos + recall_neg) / 2.0

    pred_cached.unpersist()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "balanced_accuracy": float(balanced_acc),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def build_baseline_pipeline():
    assembler = VectorAssembler(inputCols=features, outputCol="features")
    rf = RandomForestClassifier(
        labelCol="label_bin",
        featuresCol="features",
        weightCol="trainWeight",
        numTrees=20,
        maxDepth=10,
        featureSubsetStrategy="sqrt",
        seed=42,
    )
    return Pipeline(stages=[assembler, rf])


# 1. Verifikasi reproduksi eksak pada split baseline 80% (processed/train -> processed/test)
print("=== [3A] VERIFIKASI REPRODUKSI EKSAK PADA TRAIN BASELINE 80% ===")
train_80_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/train").drop("classWeight")
test_base = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/test").cache()
test_base.count()

train_80, w0_80, w1_80 = add_balanced_weights(train_80_raw)
print(f"Bobot train 80% -> kelas 0: {w0_80:.6f}, kelas 1: {w1_80:.6f}")

t0 = time.time()
model_80 = build_baseline_pipeline().fit(train_80)
time_80 = time.time() - t0
metrics_80_test = evaluate_predictions(model_80.transform(test_base))
print(f"Waktu latih (80%): {time_80:.2f}s")
print("Metrik Test (Reproduksi 80%):", json.dumps(metrics_80_test, indent=2))

model_80.write().overwrite().save(
    "hdfs:///user/aswin/bitcoin-heist/experiments/models/tahap3_rf_baseline_pipeline_80"
)

# 2. Pelatihan baseline bebas-bocor pada split 3-arah (train 64% -> val 16% & test 20%)
print("\n=== [3B] BASELINE PIPELINE PADA SPLIT 3-ARAH (TRAIN 64%) ===")
train_64_raw = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/train")
val_16 = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/val").cache()
val_16.count()

train_64, w0_64, w1_64 = add_balanced_weights(train_64_raw)
print(f"Bobot train 64% -> kelas 0: {w0_64:.6f}, kelas 1: {w1_64:.6f}")

t0 = time.time()
model_64 = build_baseline_pipeline().fit(train_64)
time_64 = time.time() - t0

metrics_64_val = evaluate_predictions(model_64.transform(val_16))
metrics_64_test = evaluate_predictions(model_64.transform(test_base))

print(f"Waktu latih (64%): {time_64:.2f}s")
print("Metrik Validation (Train 64%):", json.dumps(metrics_64_val, indent=2))
print("Metrik Test       (Train 64%):", json.dumps(metrics_64_test, indent=2))

model_64.write().overwrite().save(
    "hdfs:///user/aswin/bitcoin-heist/experiments/models/tahap3_rf_baseline_pipeline_64"
)

os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
summary_tahap3 = {
    "repro_80_split": {
        "weights": {"w0": w0_80, "w1": w1_80},
        "train_seconds": round(time_80, 3),
        "test_metrics": metrics_80_test,
    },
    "split_v2_64_baseline": {
        "weights": {"w0": w0_64, "w1": w1_64},
        "train_seconds": round(time_64, 3),
        "val_metrics": metrics_64_val,
        "test_metrics": metrics_64_test,
    },
}
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap3_baseline_repro.json", "w") as f:
    json.dump(summary_tahap3, f, indent=2)

val_16.unpersist()
test_base.unpersist()
spark.stop()
