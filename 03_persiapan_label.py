from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit

spark = (
    SparkSession.builder
    .appName("Persiapan Label Bitcoin Heist")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

path = "hdfs:///user/aswin/bitcoin-heist/raw/BitcoinHeistData.csv"

df_raw = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(path)
)

# Validasi dan filter baris dengan label atau address null
null_label_count = df_raw.filter(col("label").isNull()).count()
null_address_count = df_raw.filter(col("address").isNull()).count()
print("=== VALIDASI NULL PADA LABEL DAN ADDRESS ===")
print("Baris dengan label null  :", null_label_count)
print("Baris dengan address null:", null_address_count)

df = df_raw.filter(col("label").isNotNull() & col("address").isNotNull())

# white = 0, seluruh label ransomware = 1
# Catatan metodologis: classWeight TIDAK dihitung sebelum split untuk mencegah data leakage;
# bobot kelas dihitung hanya dari data pelatihan pada tahap pelatihan model.
df = df.withColumn(
    "label_bin",
    when(col("label") == "white", lit(0)).otherwise(lit(1))
)

print("=== DISTRIBUSI LABEL BINER ===")
df.groupBy("label_bin").count().orderBy("label_bin").show()

print("=== CONTOH DATA ===")
df.select("address", "label", "label_bin").show(10, truncate=False)

# Simpan ke direktori baru agar artefak baseline processed/binary tetap utuh
output = "hdfs:///user/aswin/bitcoin-heist/processed/binary_clean"
df.write.mode("overwrite").parquet(output)
print("Data bersih berhasil disimpan ke:", output)

spark.stop()
