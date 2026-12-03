from pyspark import pipelines as dp
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ---------------------------------------------------------------------------
# Shared cleaning / validation helpers (self-contained, no cross-file imports)
# ---------------------------------------------------------------------------

def clean_text(df, columns):
    return df.withColumns({name: F.trim(F.col(name)) for name in columns})


def to_date_safe(df, column_name, date_format):
    return df.withColumn(
        column_name,
        F.expr(f"try_to_timestamp({column_name}, '{date_format}')").cast("date")
    )


def to_timestamp_safe(df, column_name, timestamp_format):
    return df.withColumn(
        column_name,
        F.expr(f"try_to_timestamp({column_name}, '{timestamp_format}')")
    )


def to_number_safe(df, column_name, data_type):
    return df.withColumn(
        column_name,
        F.expr(f"try_cast({column_name} AS {data_type})")
    )


def add_duplicate_rule(df, key_column):
    duplicate_window = Window.partitionBy(key_column)
    return df.withColumn("duplicate_count", F.count("*").over(duplicate_window))


def add_validation(df, rules):
    rejection_reasons = [
        F.when(~F.coalesce(condition, F.lit(False)), F.lit(reason))
        for condition, reason in rules
    ]
    return (
        df
        .withColumn("validation_reason", F.concat_ws("; ", *rejection_reasons))
        .withColumn(
            "record_status",
            F.when(F.col("validation_reason") == "", F.lit("VALID"))
            .otherwise(F.lit("REJECTED"))
        )
    )


def add_rejection_metadata(df):
    return df.withColumn("rejected_timestamp", F.current_timestamp())


# ---------------------------------------------------------------------------
# SILVER LAYER - Deliveries
#   silver_deliveries_validated : cleaned + validated bronze_deliveries (all rows)
#   silver_deliveries           : VALID rows only
#   silver_deliveries_rejected  : REJECTED rows only
# ---------------------------------------------------------------------------

@dp.materialized_view(name="silver_deliveries_validated")
def silver_deliveries_validated():

    df = spark.read.table("bronze_deliveries")

    df = clean_text(
        df,
        [
            "delivery_id",
            "route_id",
            "driver_id",
            "vehicle_id",
            "delivery_status",
            "delay_reason"
        ]
    )

    df = (
        df
        .withColumn("delivery_status", F.upper("delivery_status"))
        .withColumn("delay_reason", F.upper("delay_reason"))
    )

    df = to_timestamp_safe(df, "dispatch_time", "yyyy-MM-dd HH:mm:ss")
    df = to_timestamp_safe(df, "promised_delivery_time", "yyyy-MM-dd HH:mm:ss")
    df = to_timestamp_safe(df, "actual_delivery_time", "yyyy-MM-dd HH:mm:ss")
    df = to_number_safe(df, "package_weight_kg", "double")
    df = add_duplicate_rule(df, "delivery_id")

    rules = [
        (
            F.col("delivery_id").isNotNull() & (F.col("delivery_id") != ""),
            "MISSING_DELIVERY_ID"
        ),
        (
            F.col("driver_id").isNotNull() & (F.col("driver_id") != ""),
            "MISSING_DRIVER_ID"
        ),
        (
            F.col("vehicle_id").isNotNull() & (F.col("vehicle_id") != ""),
            "MISSING_VEHICLE_ID"
        ),
        (
            F.col("route_id").isNotNull() & (F.col("route_id") != ""),
            "MISSING_ROUTE_ID"
        ),
        (
            F.col("delivery_status").isin(
                "DELIVERED", "IN_TRANSIT", "FAILED", "LOST"
            ),
            "INVALID_DELIVERY_STATUS"
        ),
        (
            F.col("delay_reason").isNull()
            | F.col("delay_reason").isin(
                "TRAFFIC",
                "VEHICLE_BREAKDOWN",
                "CUSTOMER_UNAVAILABLE",
                "ADDRESS_ISSUE",
                "WEATHER"
            ),
            "INVALID_DELAY_REASON"
        ),
        (
            F.col("package_weight_kg") > 0,
            "INVALID_PACKAGE_WEIGHT"
        ),
        (
            F.col("dispatch_time").isNotNull()
            & F.col("promised_delivery_time").isNotNull()
            & (F.col("promised_delivery_time") >= F.col("dispatch_time")),
            "INVALID_PROMISED_TIME"
        ),
        (
            F.col("actual_delivery_time").isNull()
            | (
                F.col("dispatch_time").isNotNull()
                & (F.col("actual_delivery_time") >= F.col("dispatch_time"))
            ),
            "INVALID_DELIVERY_TIME"
        ),
        (
            F.col("duplicate_count") == 1,
            "DUPLICATE_DELIVERY_ID"
        )
    ]

    return add_validation(df, rules)


@dp.materialized_view(name="silver_deliveries")
def silver_deliveries():
    return (
        spark.read.table("silver_deliveries_validated")
        .filter(F.col("record_status") == "VALID")
        .drop("record_status", "validation_reason", "duplicate_count")
    )


@dp.materialized_view(name="silver_deliveries_rejected")
def silver_deliveries_rejected():
    return add_rejection_metadata(
        spark.read.table("silver_deliveries_validated")
        .filter(F.col("record_status") == "REJECTED")
    )