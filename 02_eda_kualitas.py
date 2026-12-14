from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, isnan, lit
from pyspark.sql.types import DoubleType, FloatType

spark = (
    SparkSession.builder
    .appName("EDA Bitcoin Heist")
    .master("local[*]")
    .config("spark.driver.memory", "1500m")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

path = "hdfs:///user/aswin/bitcoin-heist/raw/BitcoinHeistData.csv"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(path)
    .cache()
)

print("=== JUMLAH BARIS DAN KOLOM ===")
print("Baris :", df.count())
print("Kolom :", len(df.columns))

# Batasi isnan() hanya pada kolom floating point (FloatType/DoubleType)
# agar tidak melakukan cast implisit terhadap kolom string maupun integer
float_cols = {
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, (DoubleType, FloatType))
}
print("Kolom floating point yang diperiksa isnan():", sorted(float_cols))

print("=== NILAI NULL / NaN ===")
null_expr = [
    count(
        when(
            col(c).isNull() | isnan(col(c)) if c in float_cols else col(c).isNull(),
            lit(1),
        )
    ).alias(c)
    for c in df.columns
]
df.select(null_expr).show()

print("=== LABEL ASLI ===")
df.groupBy("label").count().orderBy(col("count").desc()).show(100, truncate=False)

print("=== JUMLAH ALAMAT UNIK ===")
print(df.select("address").distinct().count())

print("=== JUMLAH AKTIVITAS PER TAHUN ===")
df.groupBy("year", "label").count().orderBy("year", "label").show(100)

print("=== RINGKASAN FITUR NUMERIK ===")
df.select(
    "year", "day", "length", "weight",
    "count", "looped", "neighbors", "income"
).describe().show()

df.unpersist()
spark.stop()
