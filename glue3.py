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

# Defensive schema validation: assert item_amounts is ArrayType(DoubleType())
actual_type = invoices_df.schema["item_amounts"].dataType
expected_type = ArrayType(DoubleType())
if actual_type != expected_type:
    raise ValueError(
        f"Schema drift detected: expected item_amounts to be {expected_type}, "
        f"but found {actual_type}. Aborting job to prevent downstream corruption."
    )

# Calculate total invoice amount across line items.
# F.sum() is a cross-row aggregate and cannot accept an ARRAY<DOUBLE> column.
# F.aggregate() is the correct higher-order array function (Spark 2.4+, AWS Glue 3.0+/4.0+)
# that folds the elements within each row's array into a single scalar DOUBLE value.
# F.filter() strips null elements from the array before aggregation for null-safe behaviour.
processed_invoices = invoices_df.withColumn(
    "total_invoice_amount",
    F.when(
        F.col("item_amounts").isNotNull() & (F.size(F.col("item_amounts")) > 0),
        F.aggregate(
            F.filter(F.col("item_amounts"), lambda x: x.isNotNull()),
            F.lit(0.0).cast(DoubleType()),
            lambda acc, x: acc + x
        )
    ).otherwise(F.lit(0.0).cast(DoubleType()))
)

# Process invoice dataset
processed_invoices.collect()

job.commit()
