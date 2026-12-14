import csv
import json
import os
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.util import JavaMLReader

spark = (
    SparkSession.builder
    .appName("Tahap 8 - Ekspor Hasil dan Dokumentasi Eksperimen")
    .master("local[4]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

res_dir = "/home/aswin/Documents/Code/Etc/proyek-bigdata/results"

with open(f"{res_dir}/tahap2_split_summary.json") as f:
    t2 = json.load(f)
with open(f"{res_dir}/tahap3_baseline_repro.json") as f:
    t3 = json.load(f)
with open(f"{res_dir}/tahap4_threshold_sweep.json") as f:
    t4 = json.load(f)
with open(f"{res_dir}/tahap5_class_weights.json") as f:
    t5 = json.load(f)
with open(f"{res_dir}/tahap6_rf_params.json") as f:
    t6 = json.load(f)
with open(f"{res_dir}/tahap7_feature_ablation.json") as f:
    t7 = json.load(f)

# Tentukan model terbaik final murni berdasarkan hasil validation Tahap 7 (mencakup fitur asli Tahap 6 maupun fitur baru)
best_val_rec = t7["selected_best_validation"]
best_exp_id = best_val_rec["exp_id"]
best_test_rec = next(r for r in t7["test_results_locked_from_val"] if r["exp_id"] == best_exp_id)
best_f1_test_rec = t7["winner_test_at_val_max_f1"][0] if t7.get("winner_test_at_val_max_f1") else None

# Muat model terbaik dan simpan salinan resminya ke hdfs:///user/aswin/bitcoin-heist/experiments/best_model
best_model = JavaMLReader(PipelineModel).load(best_val_rec["model_hdfs_path"])
best_thr = float(best_val_rec["val_calibrated"]["threshold"])
best_model.stages[-1].setThresholds([round(1.0 - best_thr, 6), round(best_thr, 6)])
best_model_hdfs = "hdfs:///user/aswin/bitcoin-heist/experiments/best_model"
best_model.write().overwrite().save(best_model_hdfs)

# Susun tabel perbandingan menyeluruh (Validation & Test)
b80_t = t3["repro_80_split"]["test_metrics"]
b64_v = t3["split_v2_64_baseline"]["val_metrics"]
b64_t = t3["split_v2_64_baseline"]["test_metrics"]
t4_v = t4["selected_validation"]
t4_t = t4["test_evaluation"]
t5_v = t5["selected_calibrated"]
t5_t = t5["test_eval_calibrated"]
t6_v = t6["best_validation"]["val_calibrated"]
t6_t = t6["test_evaluation"]

comparison_rows = [
    {
        "tahap": "Baseline Asli (Train 80%)",
        "model_id": "0_baseline_80",
        "fitur": "8 fitur asli",
        "bobot_kelas": "balanced (67.38:1)",
        "numTrees": 20,
        "maxDepth": 10,
        "maxBins": 32,
        "minInst": 1,
        "threshold": 0.50,
        "train_seconds": t3["repro_80_split"]["train_seconds"],
        "val_precision": None,
        "val_recall": None,
        "val_f1": None,
        "val_pr_auc": None,
        "val_bal_acc": None,
        "test_precision": b80_t["precision"],
        "test_recall": b80_t["recall"],
        "test_f1": b80_t["f1"],
        "test_pr_auc": b80_t["pr_auc"],
        "test_bal_acc": b80_t["balanced_accuracy"],
        "test_tn": b80_t["tn"],
        "test_fp": b80_t["fp"],
        "test_fn": b80_t["fn"],
        "test_tp": b80_t["tp"],
    },
    {
        "tahap": "Tahap 3: Baseline Pipeline (Train 64%)",
        "model_id": "3_baseline_64",
        "fitur": "8 fitur asli",
        "bobot_kelas": "balanced (66.43:1)",
        "numTrees": 20,
        "maxDepth": 10,
        "maxBins": 32,
        "minInst": 1,
        "threshold": 0.50,
        "train_seconds": t3["split_v2_64_baseline"]["train_seconds"],
        "val_precision": b64_v["precision"],
        "val_recall": b64_v["recall"],
        "val_f1": b64_v["f1"],
        "val_pr_auc": b64_v["pr_auc"],
        "val_bal_acc": b64_v["balanced_accuracy"],
        "test_precision": b64_t["precision"],
        "test_recall": b64_t["recall"],
        "test_f1": b64_t["f1"],
        "test_pr_auc": b64_t["pr_auc"],
        "test_bal_acc": b64_t["balanced_accuracy"],
        "test_tn": b64_t["tn"],
        "test_fp": b64_t["fp"],
        "test_fn": b64_t["fn"],
        "test_tp": b64_t["tp"],
    },
    {
        "tahap": "Tahap 4: Baseline + Kalibrasi Threshold",
        "model_id": "4_threshold_065",
        "fitur": "8 fitur asli",
        "bobot_kelas": "balanced (66.43:1)",
        "numTrees": 20,
        "maxDepth": 10,
        "maxBins": 32,
        "minInst": 1,
        "threshold": t4_t["selected_threshold"],
        "train_seconds": t3["split_v2_64_baseline"]["train_seconds"],
        "val_precision": t4_v["precision"],
        "val_recall": t4_v["recall"],
        "val_f1": t4_v["f1"],
        "val_pr_auc": t4_v["pr_auc"],
        "val_bal_acc": t4_v["balanced_accuracy"],
        "test_precision": t4_t["precision"],
        "test_recall": t4_t["recall"],
        "test_f1": t4_t["f1"],
        "test_pr_auc": t4_t["pr_auc"],
        "test_bal_acc": t4_t["balanced_accuracy"],
        "test_tn": t4_t["tn"],
        "test_fp": t4_t["fp"],
        "test_fn": t4_t["fn"],
        "test_tp": t4_t["tp"],
    },
    {
        "tahap": "Tahap 5: Bobot Kelas 10:1 + Threshold Val",
        "model_id": "5_weight_10_1",
        "fitur": "8 fitur asli",
        "bobot_kelas": "10:1",
        "numTrees": 20,
        "maxDepth": 10,
        "maxBins": 32,
        "minInst": 1,
        "threshold": t5_t["threshold"],
        "train_seconds": t5_v["train_seconds"],
        "val_precision": t5_v["precision"],
        "val_recall": t5_v["recall"],
        "val_f1": t5_v["f1"],
        "val_pr_auc": t5_v["pr_auc"],
        "val_bal_acc": t5_v["balanced_accuracy"],
        "test_precision": t5_t["precision"],
        "test_recall": t5_t["recall"],
        "test_f1": t5_t["f1"],
        "test_pr_auc": t5_t["pr_auc"],
        "test_bal_acc": t5_t["balanced_accuracy"],
        "test_tn": t5_t["tn"],
        "test_fp": t5_t["fp"],
        "test_fn": t5_t["fn"],
        "test_tp": t5_t["tp"],
    },
    {
        "tahap": "Tahap 6: Tuning Parameter RF",
        "model_id": "6_rf_tuned",
        "fitur": "8 fitur asli",
        "bobot_kelas": "10:1",
        "numTrees": t6_t["numTrees"],
        "maxDepth": t6_t["maxDepth"],
        "maxBins": t6_t["maxBins"],
        "minInst": t6_t["minInstancesPerNode"],
        "threshold": t6_t["threshold"],
        "train_seconds": t6["best_validation"]["train_seconds"],
        "val_precision": t6_v["precision"],
        "val_recall": t6_v["recall"],
        "val_f1": t6_v["f1"],
        "val_pr_auc": t6["best_validation"]["pr_auc"],
        "val_bal_acc": t6_v["balanced_accuracy"],
        "test_precision": t6_t["precision"],
        "test_recall": t6_t["recall"],
        "test_f1": t6_t["f1"],
        "test_pr_auc": t6_t["pr_auc"],
        "test_bal_acc": t6_t["balanced_accuracy"],
        "test_tn": t6_t["tn"],
        "test_fp": t6_t["fp"],
        "test_fn": t6_t["fn"],
        "test_tp": t6_t["tp"],
    },
]

# Tambahkan seluruh varian Tahap 7
for v_rec, t_rec in zip(t7["validation_results"], t7["test_results_locked_from_val"]):
    vc = v_rec["val_calibrated"]
    comparison_rows.append({
        "tahap": f"Tahap 7: {v_rec['description']}",
        "model_id": f"7_{v_rec['exp_id']}",
        "fitur": f"{v_rec['num_features']} fitur",
        "bobot_kelas": "10:1",
        "numTrees": t7["rf_params"]["numTrees"],
        "maxDepth": t7["rf_params"]["maxDepth"],
        "maxBins": t7["rf_params"]["maxBins"],
        "minInst": t7["rf_params"]["minInstancesPerNode"],
        "threshold": t_rec["locked_val_threshold"],
        "train_seconds": v_rec["train_seconds"],
        "val_precision": vc["precision"],
        "val_recall": vc["recall"],
        "val_f1": vc["f1"],
        "val_pr_auc": v_rec["pr_auc_val"],
        "val_bal_acc": vc["balanced_accuracy"],
        "test_precision": t_rec["precision"],
        "test_recall": t_rec["recall"],
        "test_f1": t_rec["f1"],
        "test_pr_auc": t_rec["pr_auc"],
        "test_bal_acc": t_rec["balanced_accuracy"],
        "test_tn": t_rec["tn"],
        "test_fp": t_rec["fp"],
        "test_fn": t_rec["fn"],
        "test_tp": t_rec["tp"],
    })

if best_f1_test_rec:
    vf1 = best_val_rec["val_best_f1"]
    comparison_rows.append({
        "tahap": "Titik Operasi Alternatif: Pemenang @ Max-F1 Validation",
        "model_id": f"8_{best_f1_test_rec['exp_id']}",
        "fitur": f"{best_val_rec['num_features']} fitur",
        "bobot_kelas": "10:1",
        "numTrees": t7["rf_params"]["numTrees"],
        "maxDepth": t7["rf_params"]["maxDepth"],
        "maxBins": t7["rf_params"]["maxBins"],
        "minInst": t7["rf_params"]["minInstancesPerNode"],
        "threshold": best_f1_test_rec["locked_val_threshold"],
        "train_seconds": best_val_rec["train_seconds"],
        "val_precision": vf1["precision"],
        "val_recall": vf1["recall"],
        "val_f1": vf1["f1"],
        "val_pr_auc": best_val_rec["pr_auc_val"],
        "val_bal_acc": vf1["balanced_accuracy"],
        "test_precision": best_f1_test_rec["precision"],
        "test_recall": best_f1_test_rec["recall"],
        "test_f1": best_f1_test_rec["f1"],
        "test_pr_auc": best_f1_test_rec["pr_auc"],
        "test_bal_acc": best_f1_test_rec["balanced_accuracy"],
        "test_tn": best_f1_test_rec["tn"],
        "test_fp": best_f1_test_rec["fp"],
        "test_fn": best_f1_test_rec["fn"],
        "test_tp": best_f1_test_rec["tp"],
    })

# Simpan CSV lokal
with open(f"{res_dir}/ringkasan_seluruh_eksperimen.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
    w.writeheader()
    w.writerows(comparison_rows)

best_config = {
    "selected_model_id": best_exp_id,
    "description": best_val_rec["description"],
    "hdfs_model_path": best_model_hdfs,
    "features": best_val_rec["features"],
    "num_features": best_val_rec["num_features"],
    "hyperparameters": {
        "numTrees": t7["rf_params"]["numTrees"],
        "maxDepth": t7["rf_params"]["maxDepth"],
        "maxBins": t7["rf_params"]["maxBins"],
        "minInstancesPerNode": t7["rf_params"]["minInstancesPerNode"],
        "featureSubsetStrategy": "sqrt",
        "seed": 42,
        "w0": t7["rf_params"]["w0"],
        "w1": t7["rf_params"]["w1"],
        "weight_ratio": t7["rf_params"]["w1"] / t7["rf_params"]["w0"],
        "threshold_primary_recall_ge_075": best_thr,
        "threshold_alt_max_f1_val": best_val_rec["val_best_f1"]["threshold"],
    },
    "train_seconds": best_val_rec["train_seconds"],
    "validation_metrics_primary": best_val_rec["val_calibrated"],
    "test_metrics_primary": best_test_rec,
    "validation_metrics_alt_max_f1": best_val_rec["val_best_f1"],
    "test_metrics_alt_max_f1": best_f1_test_rec,
    "tradeoff_conclusion": (
        "Precision rendah pada baseline (0.04699) terbukti bukan disebabkan oleh bug perhitungan metrik, "
        "melainkan konsekuensi matematis pembobotan kelas seimbang penuh (67.38:1) dengan threshold default 0.50 "
        "serta kapasitas pohon yang dangkal (numTrees=20, maxDepth=10, maxBins=32, PR-AUC=0.13079). "
        "Melalui pelunakan bobot kelas ke 10:1, peningkatan kapasitas dan resolusi bin RF (T=50, D=14, maxBins=128, "
        "minInstancesPerNode=10), rekayasa fitur rasio graf, dan kalibrasi threshold pada validation set, "
        "PR-AUC, Precision, F1-score, dan Balanced Accuracy meningkat signifikan sekaligus memangkas puluhan ribu False Positive."
    ),
}
with open(f"{res_dir}/konfigurasi_model_terbaik.json", "w") as f:
    json.dump(best_config, f, indent=2)

# Ekspor artefak tabel final ke HDFS hdfs:///user/aswin/bitcoin-heist/experiments/final_summary/
hdfs_final = "hdfs:///user/aswin/bitcoin-heist/experiments/final_summary"


def sql_num(v):
    return "CAST(NULL AS DOUBLE)" if v is None else f"CAST({float(v)!r} AS DOUBLE)"


comp_stack = ", ".join(
    f"'{r['model_id']}', '{r['tahap'].replace(chr(39), '')}', '{r['fitur']}', '{r['bobot_kelas']}', "
    f"CAST({r['numTrees']} AS INT), CAST({r['maxDepth']} AS INT), CAST({r['maxBins']} AS INT), CAST({r['minInst']} AS INT), "
    f"CAST({r['threshold']!r} AS DOUBLE), CAST({r['train_seconds']!r} AS DOUBLE), "
    f"{sql_num(r['val_precision'])}, {sql_num(r['val_recall'])}, {sql_num(r['val_f1'])}, {sql_num(r['val_pr_auc'])}, {sql_num(r['val_bal_acc'])}, "
    f"{sql_num(r['test_precision'])}, {sql_num(r['test_recall'])}, {sql_num(r['test_f1'])}, {sql_num(r['test_pr_auc'])}, {sql_num(r['test_bal_acc'])}, "
    f"CAST({r['test_tn']} AS BIGINT), CAST({r['test_fp']} AS BIGINT), CAST({r['test_fn']} AS BIGINT), CAST({r['test_tp']} AS BIGINT)"
    for r in comparison_rows
)
spark.sql(
    f"SELECT stack({len(comparison_rows)}, {comp_stack}) AS ("
    "model_id, tahap, fitur, bobot_kelas, numTrees, maxDepth, maxBins, minInstancesPerNode, threshold, train_seconds, "
    "val_precision, val_recall, val_f1, val_pr_auc, val_balanced_accuracy, "
    "test_precision, test_recall, test_f1, test_pr_auc, test_balanced_accuracy, "
    "test_tn, test_fp, test_fn, test_tp)"
).coalesce(1).write.mode("overwrite").option("header", True).csv(f"{hdfs_final}/all_experiments_comparison")

vc = best_val_rec["val_calibrated"]
val_metrics_stack = ", ".join(
    f"'{k}', CAST({float(v)!r} AS DOUBLE)"
    for k, v in [
        ("threshold", vc["threshold"]),
        ("precision", vc["precision"]),
        ("recall", vc["recall"]),
        ("f1", vc["f1"]),
        ("f2", vc["f2"]),
        ("pr_auc", best_val_rec["pr_auc_val"]),
        ("balanced_accuracy", vc["balanced_accuracy"]),
        ("tn", vc["tn"]),
        ("fp", vc["fp"]),
        ("fn", vc["fn"]),
        ("tp", vc["tp"]),
    ]
)
spark.sql(f"SELECT stack(11, {val_metrics_stack}) AS (metric, value)").coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{hdfs_final}/validation_metrics"
)

tc = best_test_rec
test_metrics_stack = ", ".join(
    f"'{k}', CAST({float(v)!r} AS DOUBLE)"
    for k, v in [
        ("threshold", tc["locked_val_threshold"]),
        ("precision", tc["precision"]),
        ("recall", tc["recall"]),
        ("f1", tc["f1"]),
        ("f2", tc["f2"]),
        ("pr_auc", tc["pr_auc"]),
        ("balanced_accuracy", tc["balanced_accuracy"]),
        ("tn", tc["tn"]),
        ("fp", tc["fp"]),
        ("fn", tc["fn"]),
        ("tp", tc["tp"]),
    ]
)
spark.sql(f"SELECT stack(11, {test_metrics_stack}) AS (metric, value)").coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{hdfs_final}/test_metrics"
)

cm_stack = (
    f"'validation', 0, 0, CAST({vc['tn']} AS BIGINT), "
    f"'validation', 0, 1, CAST({vc['fp']} AS BIGINT), "
    f"'validation', 1, 0, CAST({vc['fn']} AS BIGINT), "
    f"'validation', 1, 1, CAST({vc['tp']} AS BIGINT), "
    f"'test', 0, 0, CAST({tc['tn']} AS BIGINT), "
    f"'test', 0, 1, CAST({tc['fp']} AS BIGINT), "
    f"'test', 1, 0, CAST({tc['fn']} AS BIGINT), "
    f"'test', 1, 1, CAST({tc['tp']} AS BIGINT)"
)
spark.sql(f"SELECT stack(8, {cm_stack}) AS (dataset, label_bin, prediction, count)").coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{hdfs_final}/confusion_matrix"
)

cfg_items = [
    ("selected_model_id", best_exp_id),
    ("hdfs_model_path", best_model_hdfs),
    ("features", ",".join(best_val_rec["features"])),
    ("numTrees", str(t7["rf_params"]["numTrees"])),
    ("maxDepth", str(t7["rf_params"]["maxDepth"])),
    ("maxBins", str(t7["rf_params"]["maxBins"])),
    ("minInstancesPerNode", str(t7["rf_params"]["minInstancesPerNode"])),
    ("weight_ratio", f"{t7['rf_params']['w1']/t7['rf_params']['w0']:.2f}:1"),
    ("threshold_primary", str(best_thr)),
    ("train_seconds", str(best_val_rec["train_seconds"])),
    ("tradeoff_summary", best_config["tradeoff_conclusion"]),
]
cfg_stack = ", ".join(f"'{k}', '{v.replace(chr(39), '')}'" for k, v in cfg_items)
spark.sql(f"SELECT stack({len(cfg_items)}, {cfg_stack}) AS (parameter, value)").coalesce(1).write.mode("overwrite").option("header", True).csv(
    f"{hdfs_final}/model_configuration"
)

print("=== EKSPOR FINAL TAHAP 8 BERHASIL ===")
print("Model terbaik disimpan di:", best_model_hdfs)
print("Model terpilih           :", best_exp_id)
print("Metrik Test Utama        :", json.dumps(best_test_rec, indent=2))
if best_f1_test_rec:
    print("Metrik Test @ Max-F1 Val :", json.dumps(best_f1_test_rec, indent=2))

spark.stop()
