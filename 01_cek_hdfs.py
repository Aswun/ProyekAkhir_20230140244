from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("CekBitcoinHeistHDFS")
    .master("local[*]")
    .getOrCreate()
)

path = "hdfs:///user/aswin/bitcoin-heist/raw/BitcoinHeistData.csv"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(path)
)

print("=== SCHEMA ===")
df.printSchema()

print("=== JUMLAH BARIS ===")
print(df.count())

print("=== CONTOH DATA ===")
df.show(5, truncate=False)

spark.stop()
