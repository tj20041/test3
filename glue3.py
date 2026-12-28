import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, ArrayType, DoubleType

args = getResolvedOptions(sys.argv, ['JOB_NAME'])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args['JOB_NAME'], args)

# Define schema for input invoices
schema = StructType([
    StructField("invoice_id", StringType(), True),
    StructField("item_amounts", ArrayType(DoubleType()), True),
])

data = [
    ("INV-9001", [120.50, 45.00, 19.99]),
    ("INV-9002", [500.00, 150.25]),
]

invoices_df = spark.createDataFrame(data, schema)

# Validate schema: item_amounts must be ArrayType(DoubleType()) before transformation
actual_item_amounts_type = dict(invoices_df.dtypes).get("item_amounts")
if actual_item_amounts_type != "array<double>":
    raise ValueError(
        f"Schema validation failed: expected item_amounts to be array<double>, "
        f"got {actual_item_amounts_type}. Aborting job to prevent silent type-mismatch."
    )

# Calculate total invoice amount across line items.
# F.sum() is a cross-row aggregate and cannot operate on ARRAY<DOUBLE>.
# F.aggregate() performs a per-row intra-array reduction, producing a scalar
# DoubleType result per row — the correct operation for withColumn().
# Null elements within the array are filtered out first for null safety.
processed_invoices = invoices_df.withColumn(
    "total_invoice_amount",
    F.aggregate(
        F.filter(F.col("item_amounts"), lambda x: x.isNotNull()),
        F.lit(0.0).cast(DoubleType()),
        lambda acc, x: acc + x
    )
)

# Process invoice dataset
processed_invoices.collect()

job.commit()
