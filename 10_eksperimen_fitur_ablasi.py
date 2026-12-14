import csv
import gc
import json
import os
import time
from pyspark.storagelevel import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit
from pyspark.sql.column import Column, _to_java_column
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.util import JavaMLReader
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator


def vector_to_array(c, dtype="float64"):
    sc = spark.sparkContext
    return Column(sc._jvm.org.apache.spark.ml.functions.vector_to_array(_to_java_column(c), dtype))


spark = (
    SparkSession.builder
    .appName("Tahap 7 - Rekayasa Fitur dan Ablasi Waktu")
    .master("local[4]")
    .config("spark.driver.memory", "2200m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap6_rf_params.json") as f:
    t6 = json.load(f)

w0 = float(t6["adopted_weights"]["w0"])
w1 = float(t6["adopted_weights"]["w1"])
best_p = t6["best_validation"]
num_trees = int(best_p["numTrees"])
max_depth = int(best_p["maxDepth"])
max_bins = int(best_p["maxBins"])
min_inst = int(best_p["minInstancesPerNode"])

print(
    f"Menggunakan parameter terbaik Tahap 6: T={num_trees}, D={max_depth}, "
    f"Bins={max_bins}, MinInst={min_inst}, w1/w0={w1/w0:.2f}"
)

train_df = (
    spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/train")
    .withColumn("trainWeight", when(col("label_bin") == 1, lit(w1)).otherwise(lit(w0)))
    .persist(StorageLevel.MEMORY_AND_DISK)
)
val_df = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/val")
test_df = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/split_v2/test")
train_df.count()

# SQLTransformer melindungi pembagian dengan nol secara eksplisit (CASE WHEN ... > 0 ... ELSE 0.0)
fe_sql = (
    "SELECT *, "
    "CASE WHEN neighbors IS NOT NULL AND neighbors > 0 "
    "THEN CAST(income AS DOUBLE) / CAST(neighbors AS DOUBLE) ELSE 0.0 END AS income_per_neighbor, "
    "CASE WHEN count IS NOT NULL AND count > 0 "
    "THEN CAST(looped AS DOUBLE) / CAST(count AS DOUBLE) ELSE 0.0 END AS loop_ratio, "
    "CASE WHEN count IS NOT NULL AND count > 0 "
    "THEN CAST(length AS DOUBLE) / CAST(count AS DOUBLE) ELSE 0.0 END AS length_per_count "
    "FROM __THIS__"
)

feature_experiments = [
    {
        "exp_id": "1_fitur_asli_8",
        "description": "Fitur asli (8 fitur: termasuk year & day)",
        "use_fe": False,
        "cols": ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"],
    },
    {
        "exp_id": "2_tanpa_year_day_6",
        "description": "Ablasi waktu (6 fitur perilaku: tanpa year & day)",
        "use_fe": False,
        "cols": ["length", "weight", "count", "looped", "neighbors", "income"],
    },
    {
        "exp_id": "3_fitur_tambahan_dengan_waktu_11",
        "description": "Fitur asli + 3 rasio graf (11 fitur)",
        "use_fe": True,
        "cols": [
            "year", "day", "length", "weight", "count", "looped", "neighbors", "income",
            "income_per_neighbor", "loop_ratio", "length_per_count",
        ],
    },
    {
        "exp_id": "4_fitur_tambahan_tanpa_waktu_9",
        "description": "6 fitur perilaku + 3 rasio graf tanpa year & day (9 fitur)",
        "use_fe": True,
        "cols": [
            "length", "weight", "count", "looped", "neighbors", "income",
            "income_per_neighbor", "loop_ratio", "length_per_count",
        ],
    },
]

candidate_thresholds = [round(0.10 + 0.01 * i, 2) for i in range(81)]


def eval_predictions_grid(pred_df):
    pred_c = pred_df.persist(StorageLevel.MEMORY_AND_DISK)
    pred_c.count()
    pr_auc = BinaryClassificationEvaluator(
        labelCol="label_bin", rawPredictionCol="probability", metricName="areaUnderPR"
    ).evaluate(pred_c)
    scores = pred_c.select(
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
    pred_c.unpersist()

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
    return float(pr_auc), grid


def eval_single_test(pipe_model, test_data):
    p_df = pipe_model.transform(test_data).persist(StorageLevel.MEMORY_AND_DISK)
    p_df.count()
    me = MulticlassClassificationEvaluator(labelCol="label_bin", predictionCol="prediction")
    prec = me.evaluate(p_df, {me.metricName: "precisionByLabel", me.metricLabel: 1.0})
    rec = me.evaluate(p_df, {me.metricName: "recallByLabel", me.metricLabel: 1.0})
    f1 = me.evaluate(p_df, {me.metricName: "fMeasureByLabel", me.metricLabel: 1.0})
    pr_auc = BinaryClassificationEvaluator(
        labelCol="label_bin", rawPredictionCol="probability", metricName="areaUnderPR"
    ).evaluate(p_df)
    cm = {
        (int(r["label_bin"]), int(r["prediction"])): int(r["count"])
        for r in p_df.groupBy("label_bin", "prediction").count().collect()
    }
    tn, fp = cm.get((0, 0), 0), cm.get((0, 1), 0)
    fn, tp = cm.get((1, 0), 0), cm.get((1, 1), 0)
    bal = ((tn / (tn + fp)) + (tp / (tp + fn))) / 2.0
    f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) else 0.0
    p_df.unpersist()
    return {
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


os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
ckpt7 = "/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap7_checkpoint.json"
val_records_map = {}
if os.path.exists(ckpt7):
    with open(ckpt7) as f:
        val_records_map = json.load(f)

print("\n=== EKSPERIMEN TAHAP 7: REKAYASA FITUR & ABLASI WAKTU ===")
for exp in feature_experiments:
    eid = exp["exp_id"]
    if eid in val_records_map:
        print(f"[Reuse] {eid}")
        continue

    gc.collect()
    spark._jvm.System.gc()
    stages = []
    if exp["use_fe"]:
        stages.append(SQLTransformer(statement=fe_sql))
    stages.append(VectorAssembler(inputCols=exp["cols"], outputCol="features"))
    stages.append(
        RandomForestClassifier(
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
    )
    pipe = Pipeline(stages=stages)
    t0 = time.time()
    fitted = pipe.fit(train_df)
    train_sec = time.time() - t0

    model_path = f"hdfs:///user/aswin/bitcoin-heist/experiments/tahap7_feature_ablation/models/{eid}"
    fitted.write().overwrite().save(model_path)

    pr_auc_val, grid = eval_predictions_grid(fitted.transform(val_df))
    del fitted
    gc.collect()
    spark._jvm.System.gc()

    m_def = next(r for r in grid if abs(r["threshold"] - 0.50) < 1e-9)
    elig = [r for r in grid if r["recall"] >= 0.75]
    m_cal = max(elig, key=lambda r: (r["precision"], r["pr_auc"])) if elig else max(grid, key=lambda r: r["f2"])
    m_best_f1 = max(grid, key=lambda r: r["f1"])

    rec_item = {
        "exp_id": eid,
        "description": exp["description"],
        "num_features": len(exp["cols"]),
        "features": exp["cols"],
        "train_seconds": round(train_sec, 3),
        "model_hdfs_path": model_path,
        "pr_auc_val": pr_auc_val,
        "val_thr050": m_def,
        "val_calibrated": m_cal,
        "val_best_f1": m_best_f1,
    }
    val_records_map[eid] = rec_item
    with open(ckpt7, "w") as f:
        json.dump(val_records_map, f, indent=2)

    print(
        f"[{eid}] ({len(exp['cols'])} fitur) train={train_sec:.2f}s | PR-AUC_val={pr_auc_val:.5f} | "
        f"@0.50(P={m_def['precision']:.5f}, R={m_def['recall']:.5f}, F1={m_def['f1']:.5f}, Bal={m_def['balanced_accuracy']:.5f}) | "
        f"@cal_t={m_cal['threshold']:.2f}(P={m_cal['precision']:.5f}, R={m_cal['recall']:.5f}, F1={m_cal['f1']:.5f}, Bal={m_cal['balanced_accuracy']:.5f}, FP={m_cal['fp']}, FN={m_cal['fn']})"
    )

train_df.unpersist()
val_records = [val_records_map[e["exp_id"]] for e in feature_experiments]

best_fe_val = max(
    val_records,
    key=lambda r: (
        1 if r["val_calibrated"]["recall"] >= 0.75 else 0,
        round(r["val_calibrated"]["precision"], 6),
        round(r["pr_auc_val"], 6),
    ),
)
print("\n=== PEMENANG TAHAP 7 BERDASARKAN VALIDATION ===")
print(json.dumps(best_fe_val, indent=2))

test_comparisons = []
test_best_f1_comparisons = []
for rec_item in val_records:
    eid = rec_item["exp_id"]
    cal_t = rec_item["val_calibrated"]["threshold"]
    m_pipe = JavaMLReader(PipelineModel).load(rec_item["model_hdfs_path"])
    m_pipe.stages[-1].setThresholds([round(1.0 - cal_t, 6), round(cal_t, 6)])
    t_m = eval_single_test(m_pipe, test_df)
    test_entry = {
        "exp_id": eid,
        "description": rec_item["description"],
        "num_features": rec_item["num_features"],
        "train_seconds": rec_item["train_seconds"],
        "locked_val_threshold": cal_t,
        **t_m,
    }
    test_comparisons.append(test_entry)
    print(
        f"Test [{eid}] @cal_thr={cal_t:.2f}: Prec={t_m['precision']:.5f}, Rec={t_m['recall']:.5f}, "
        f"F1={t_m['f1']:.5f}, PR-AUC={t_m['pr_auc']:.5f}, Bal={t_m['balanced_accuracy']:.5f}, FP={t_m['fp']}, FN={t_m['fn']}"
    )

    # Jika ini adalah model pemenang validation, evaluasi juga titik operasi Max-F1 validation sebagai referensi laporan
    if eid == best_fe_val["exp_id"]:
        f1_t = rec_item["val_best_f1"]["threshold"]
        m_pipe.stages[-1].setThresholds([round(1.0 - f1_t, 6), round(f1_t, 6)])
        t_mf1 = eval_single_test(m_pipe, test_df)
        test_best_f1_comparisons.append({
            "exp_id": f"{eid}_at_val_max_f1",
            "description": f"{rec_item['description']} (Titik Operasi Max-F1 Validation)",
            "num_features": rec_item["num_features"],
            "train_seconds": rec_item["train_seconds"],
            "locked_val_threshold": f1_t,
            **t_mf1,
        })
        # Kembalikan ke threshold utama (Recall_val >= 0.75) dan simpan ke best_rf_model
        m_pipe.stages[-1].setThresholds([round(1.0 - cal_t, 6), round(cal_t, 6)])
        m_pipe.write().overwrite().save("hdfs:///user/aswin/bitcoin-heist/experiments/models/best_rf_model")

    if eid == "4_fitur_tambahan_tanpa_waktu_9":
        m_pipe.stages[-1].setThresholds([round(1.0 - cal_t, 6), round(cal_t, 6)])
        m_pipe.write().overwrite().save("hdfs:///user/aswin/bitcoin-heist/experiments/models/best_rf_behavioral_notime")

    del m_pipe
    gc.collect()
    spark._jvm.System.gc()

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap7_feature_ablation.json", "w") as f:
    json.dump(
        {
            "rf_params": {
                "numTrees": num_trees,
                "maxDepth": max_depth,
                "maxBins": max_bins,
                "minInstancesPerNode": min_inst,
                "w0": w0,
                "w1": w1,
            },
            "validation_results": val_records,
            "selected_best_validation": best_fe_val,
            "test_results_locked_from_val": test_comparisons,
            "winner_test_at_val_max_f1": test_best_f1_comparisons,
        },
        f,
        indent=2,
    )

flat_val_csv = []
for r in val_records:
    c = r["val_calibrated"]
    d = r["val_thr050"]
    bf1 = r["val_best_f1"]
    flat_val_csv.append({
        "exp_id": r["exp_id"],
        "description": r["description"],
        "num_features": r["num_features"],
        "train_seconds": r["train_seconds"],
        "pr_auc_val": r["pr_auc_val"],
        "prec_val_thr050": d["precision"],
        "rec_val_thr050": d["recall"],
        "f1_val_thr050": d["f1"],
        "bal_val_thr050": d["balanced_accuracy"],
        "cal_threshold": c["threshold"],
        "prec_val_cal": c["precision"],
        "rec_val_cal": c["recall"],
        "f1_val_cal": c["f1"],
        "f2_val_cal": c["f2"],
        "bal_val_cal": c["balanced_accuracy"],
        "tn_val_cal": c["tn"],
        "fp_val_cal": c["fp"],
        "fn_val_cal": c["fn"],
        "tp_val_cal": c["tp"],
        "best_f1_thr_val": bf1["threshold"],
        "best_f1_prec_val": bf1["precision"],
        "best_f1_rec_val": bf1["recall"],
        "best_f1_val": bf1["f1"],
    })

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap7_feature_ablation_validation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(flat_val_csv[0].keys()))
    w.writeheader()
    w.writerows(flat_val_csv)

with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap7_feature_ablation_test.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(test_comparisons[0].keys()))
    w.writeheader()
    w.writerows(test_comparisons)

stack_rows = ", ".join(
    f"'{r['exp_id']}', CAST({r['num_features']} AS INT), CAST({r['train_seconds']!r} AS DOUBLE), "
    f"CAST({r['locked_val_threshold']!r} AS DOUBLE), CAST({r['precision']!r} AS DOUBLE), CAST({r['recall']!r} AS DOUBLE), "
    f"CAST({r['f1']!r} AS DOUBLE), CAST({r['pr_auc']!r} AS DOUBLE), CAST({r['balanced_accuracy']!r} AS DOUBLE), "
    f"CAST({r['tn']} AS BIGINT), CAST({r['fp']} AS BIGINT), CAST({r['fn']} AS BIGINT), CAST({r['tp']} AS BIGINT)"
    for r in test_comparisons
)
spark.sql(
    f"SELECT stack({len(test_comparisons)}, {stack_rows}) AS "
    "(exp_id, num_features, train_seconds, threshold, precision, recall, f1, pr_auc, balanced_accuracy, tn, fp, fn, tp)"
).coalesce(1).write.mode("overwrite").option("header", True).csv(
    "hdfs:///user/aswin/bitcoin-heist/experiments/tahap7_feature_ablation/test_comparison"
)

spark.stop()
