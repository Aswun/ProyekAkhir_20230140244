from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

spark = (
    SparkSession.builder
    .appName("Ekspor Hasil Baseline Bersih")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

test = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/test")
features = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]

vec = VectorAssembler(inputCols=features, outputCol="features")
# Perbaikan: hapus "year" eksplisit karena "year" sudah ada di dalam *features
test_vec = vec.transform(test).select("address", "label_bin", *features, "features")

model = RandomForestClassificationModel.load(
    "hdfs:///user/aswin/bitcoin-heist/models/random_forest_baseline"
)
pred = model.transform(test_vec).cache()
pred.count()

# Simpan ke direktori ekspor baru agar hasil baseline asli di /exports tetap utuh
export_base = "hdfs:///user/aswin/bitcoin-heist/experiments/tahap1_export_baseline_clean"

cm = (
    pred.groupBy("label_bin", "prediction")
    .count()
    .orderBy("label_bin", "prediction")
)
cm.coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{export_base}/confusion_matrix"
)

me = MulticlassClassificationEvaluator(labelCol="label_bin", predictionCol="prediction")
precision = me.evaluate(pred, {me.metricName: "precisionByLabel", me.metricLabel: 1.0})
recall = me.evaluate(pred, {me.metricName: "recallByLabel", me.metricLabel: 1.0})
f1 = me.evaluate(pred, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0})
pr_auc = BinaryClassificationEvaluator(
    labelCol="label_bin",
    rawPredictionCol="probability",
    metricName="areaUnderPR",
).evaluate(pred)

cm_dict = {
    (int(r["label_bin"]), int(r["prediction"])): int(r["count"])
    for r in cm.collect()
}
tn = cm_dict.get((0, 0), 0)
fp = cm_dict.get((0, 1), 0)
fn = cm_dict.get((1, 0), 0)
tp = cm_dict.get((1, 1), 0)

# Perbaikan: perlindungan pembagian nol pada recall negatif (TNR) dan positif (TPR)
recall_negative = (tn / (tn + fp)) if (tn + fp) else 0.0
recall_positive = (tp / (tp + fn)) if (tp + fn) else 0.0
balanced = (recall_negative + recall_positive) / 2.0

metrics_rows = [
    ("precision_ransomware", float(precision)),
    ("recall_ransomware", float(recall)),
    ("f1_ransomware", float(f1)),
    ("pr_auc", float(pr_auc)),
    ("balanced_accuracy", float(balanced)),
    ("true_negative", float(tn)),
    ("false_positive", float(fp)),
    ("false_negative", float(fn)),
    ("true_positive", float(tp)),
]
# Gunakan ekspresi SQL murni di JVM (stack) agar tidak memicu cloudpickle pada Python 3.15
stack_args = ", ".join(
    f"'{name}', CAST({float(val)!r} AS DOUBLE)" for name, val in metrics_rows
)
metrics = spark.sql(
    f"SELECT stack({len(metrics_rows)}, {stack_args}) AS (metric, value)"
)
metrics.coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{export_base}/metrics"
)

# Perbaikan: prediction_summary tidak lagi menduplikasi confusion_matrix,
# melainkan merangkum TP, FP, TN, FN per tahun tanpa kolom ambigu
prediction_summary = (
    pred.groupBy("year")
    .agg(
        spark_sum(when((col("label_bin") == 0) & (col("prediction") == 0.0), lit(1)).otherwise(lit(0))).alias("true_negative"),
        spark_sum(when((col("label_bin") == 0) & (col("prediction") == 1.0), lit(1)).otherwise(lit(0))).alias("false_positive"),
        spark_sum(when((col("label_bin") == 1) & (col("prediction") == 0.0), lit(1)).otherwise(lit(0))).alias("false_negative"),
        spark_sum(when((col("label_bin") == 1) & (col("prediction") == 1.0), lit(1)).otherwise(lit(0))).alias("true_positive"),
    )
    .orderBy("year")
)
prediction_summary.coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{export_base}/prediction_summary_by_year"
)

(
    test.groupBy("year", "label_bin")
    .count()
    .orderBy("year", "label_bin")
    .coalesce(1)
    .write.mode("overwrite")
    .option("header", True)
    .csv(f"{export_base}/activity_by_year")
)

print("=== HASIL EKSPOR BERSIH ===")
print("Precision        :", precision)
print("Recall           :", recall)
print("F1               :", f1)
print("PR-AUC           :", pr_auc)
print("Balanced accuracy:", balanced)
print("=== RINGKASAN PREDIKSI PER TAHUN ===")
prediction_summary.show(20, truncate=False)

pred.unpersist()
spark.stop()
