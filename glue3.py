import sys
import logging
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, ArrayType, DoubleType
from pyspark.sql.utils import AnalysisException

# Setup logger - explicit handler-based setup to avoid basicConfig conflicts
# with GlueContext's internal logging initialisation (prevents duplicate log entries)
logger = logging.getLogger("glue_invoice_pipeline")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(_handler)
logger.propagate = False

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

# Defensive type check: ensure item_amounts is ArrayType(DoubleType()) before
# attempting any array-aware aggregation. This protects against silent
# mismatches if an upstream change alters this column to a scalar type.
item_amounts_field = invoices_df.schema["item_amounts"]
if not isinstance(item_amounts_field.dataType, ArrayType):
    error_msg = (
        f"Expected 'item_amounts' to be ArrayType, but found "
        f"{item_amounts_field.dataType}. Aborting job to avoid silent data corruption."
    )
    logger.error(error_msg)
    raise TypeError(error_msg)

# Calculate total invoice amount across line items.
# NOTE: F.sum() is a row-wise aggregate function over a numeric column and
# cannot be applied directly to an ARRAY<DOUBLE> cell value (this previously
# caused DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE). Use the higher-order
# function F.aggregate() to sum the elements within each array per row.
try:
    processed_invoices = invoices_df.withColumn(
        "total_invoice_amount",
        F.aggregate(
            F.col("item_amounts"),
            F.lit(0.0).cast(DoubleType()),
            lambda acc, x: acc + x,
        ),
    )

    # Process invoice dataset
    result_rows = processed_invoices.collect()
    for row in result_rows:
        logger.info(
            "Invoice %s total_invoice_amount=%s",
            row["invoice_id"],
            row["total_invoice_amount"],
        )
except AnalysisException as e:
    logger.error(
        "AnalysisException while aggregating item_amounts (dataType=%s): %s",
        invoices_df.schema["item_amounts"].dataType,
        str(e),
    )
    raise

job.commit()
