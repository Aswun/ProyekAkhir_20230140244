import json
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, xxhash64, pmod, lit, concat

spark = (
    SparkSession.builder
    .appName("Split Deterministik Tiga Bagian Berdasarkan Alamat")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

path = "hdfs:///user/aswin/bitcoin-heist/processed/binary_clean"
df = spark.read.parquet(path).cache()

# Kunci primer identik dengan baseline: split_key >= 8 (20%) menjadi test set baseline
# Kunci sekunder independen pada address membagi 80% sisanya menjadi:
#   - val_key == 0 -> validation (1/5 dari 80% = 16%)
#   - val_key  > 0 -> train      (4/5 dari 80% = 64%)
df_split = (
    df.withColumn("split_key", pmod(xxhash64(col("address")), lit(10)))
    .withColumn("val_key", pmod(xxhash64(concat(lit("val_v1:"), col("address"))), lit(5)))
)

train = df_split.filter((col("split_key") < 8) & (col("val_key") > 0)).drop("split_key", "val_key").cache()
val = df_split.filter((col("split_key") < 8) & (col("val_key") == 0)).drop("split_key", "val_key").cache()
test = df_split.filter(col("split_key") >= 8).drop("split_key", "val_key").cache()

n_total = df.count()
n_train = train.count()
n_val = val.count()
n_test = test.count()

print("=== JUMLAH BARIS SETIAP BAGIAN ===")
print(f"Total      : {n_total:,} (100.00%)")
print(f"Train      : {n_train:,} ({n_train / n_total * 100:.4f}%)")
print(f"Validation : {n_val:,} ({n_val / n_total * 100:.4f}%)")
print(f"Test       : {n_test:,} ({n_test / n_total * 100:.4f}%)")
assert n_train + n_val + n_test == n_total, "Total baris split tidak sama dengan total data!"

train_addr = train.select("address").distinct().cache()
val_addr = val.select("address").distinct().cache()
test_addr = test.select("address").distinct().cache()

u_train = train_addr.count()
u_val = val_addr.count()
u_test = test_addr.count()
u_total = u_train + u_val + u_test

print("=== JUMLAH ALAMAT UNIK ===")
print(f"Train      : {u_train:,} ({u_train / u_total * 100:.4f}%)")
print(f"Validation : {u_val:,} ({u_val / u_total * 100:.4f}%)")
print(f"Test       : {u_test:,} ({u_test / u_total * 100:.4f}%)")
print(f"Total Unik : {u_total:,}")

def get_label_dist(sub_df):
    return {
        int(r["label_bin"]): int(r["count"])
        for r in sub_df.groupBy("label_bin").count().collect()
    }

dist_train = get_label_dist(train)
dist_val = get_label_dist(val)
dist_test = get_label_dist(test)

print("=== DISTRIBUSI LABEL TRAIN ===")
train.groupBy("label_bin").count().orderBy("label_bin").show()

print("=== DISTRIBUSI LABEL VALIDATION ===")
val.groupBy("label_bin").count().orderBy("label_bin").show()

print("=== DISTRIBUSI LABEL TEST ===")
test.groupBy("label_bin").count().orderBy("label_bin").show()

print("=== PEMERIKSAAN OVERLAP ALAMAT ===")
overlap_train_val = train_addr.intersect(val_addr).count()
overlap_train_test = train_addr.intersect(test_addr).count()
overlap_val_test = val_addr.intersect(test_addr).count()

print("Overlap train-validation :", overlap_train_val)
print("Overlap train-test       :", overlap_train_test)
print("Overlap validation-test  :", overlap_val_test)

assert overlap_train_val == 0, "Ditemukan overlap train-validation!"
assert overlap_train_test == 0, "Ditemukan overlap train-test!"
assert overlap_val_test == 0, "Ditemukan overlap validation-test!"

# Verifikasi kesamaan test set terhadap test set baseline asli
baseline_test = spark.read.parquet("hdfs:///user/aswin/bitcoin-heist/processed/test")
n_baseline_test = baseline_test.count()
diff_test_addr = test_addr.subtract(baseline_test.select("address").distinct()).count()
diff_base_addr = baseline_test.select("address").distinct().subtract(test_addr).count()
print("=== VERIFIKASI KONSISTENSI TEST SET BASELINE ===")
print("Baris baseline test asli :", n_baseline_test)
print("Baris test baru          :", n_test)
print("Selisih alamat unik      :", diff_test_addr + diff_base_addr)
assert n_test == n_baseline_test and (diff_test_addr + diff_base_addr) == 0, "Test set berbeda dari baseline!"

# Simpan ke direktori split_v2 agar processed/train dan processed/test baseline tetap utuh
out_base = "hdfs:///user/aswin/bitcoin-heist/processed/split_v2"
train.write.mode("overwrite").parquet(f"{out_base}/train")
val.write.mode("overwrite").parquet(f"{out_base}/val")
test.write.mode("overwrite").parquet(f"{out_base}/test")

os.makedirs("/home/aswin/Documents/Code/Etc/proyek-bigdata/results", exist_ok=True)
summary = {
    "rows": {"total": n_total, "train": n_train, "validation": n_val, "test": n_test},
    "unique_addresses": {"total": u_total, "train": u_train, "validation": u_val, "test": u_test},
    "label_distribution": {"train": dist_train, "validation": dist_val, "test": dist_test},
    "overlaps": {
        "train_validation": overlap_train_val,
        "train_test": overlap_train_test,
        "validation_test": overlap_val_test,
    },
    "baseline_test_identical": True,
}
with open("/home/aswin/Documents/Code/Etc/proyek-bigdata/results/tahap2_split_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

train_addr.unpersist()
val_addr.unpersist()
test_addr.unpersist()
train.unpersist()
val.unpersist()
test.unpersist()
df.unpersist()
spark.stop()
