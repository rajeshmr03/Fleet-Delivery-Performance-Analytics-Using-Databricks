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
# SILVER LAYER - Drivers
#   silver_drivers_validated : cleaned + validated bronze_drivers (all rows)
#   silver_drivers           : VALID rows only
#   silver_drivers_rejected : REJECTED rows only
# ---------------------------------------------------------------------------

@dp.materialized_view(name="silver_drivers_validated")
def silver_drivers_validated():

    df = spark.read.table("bronze_drivers")

    df = clean_text(
        df,
        ["driver_id", "driver_name", "hub_id", "hub_name", "driver_status"]
    )

    df = (
        df
        .withColumn("driver_name", F.initcap("driver_name"))
        .withColumn("hub_name", F.initcap("hub_name"))
        .withColumn("driver_status", F.upper("driver_status"))
    )

    df = to_date_safe(df, "hire_date", "yyyy-MM-dd")
    df = to_number_safe(df, "experience_years", "int")
    df = add_duplicate_rule(df, "driver_id")

    rules = [
        (
            F.col("driver_id").isNotNull() & (F.col("driver_id") != ""),
            "MISSING_DRIVER_ID"
        ),
        (
            F.col("driver_name").isNotNull() & (F.col("driver_name") != ""),
            "MISSING_DRIVER_NAME"
        ),
        (
            F.col("hub_id").isNotNull() & (F.col("hub_id") != ""),
            "MISSING_HUB_ID"
        ),
        (
            F.col("experience_years").between(0, 50),
            "INVALID_EXPERIENCE"
        ),
        (
            F.col("hire_date").isNotNull()
            & (F.col("hire_date") <= F.current_date()),
            "INVALID_HIRE_DATE"
        ),
        (
            F.col("driver_status").isin("ACTIVE", "ON_LEAVE", "INACTIVE"),
            "INVALID_DRIVER_STATUS"
        ),
        (
            F.col("duplicate_count") == 1,
            "DUPLICATE_DRIVER_ID"
        )
    ]

    return add_validation(df, rules)


@dp.materialized_view(name="silver_drivers")
def silver_drivers():
    return (
        spark.read.table("silver_drivers_validated")
        .filter(F.col("record_status") == "VALID")
        .drop("record_status", "validation_reason", "duplicate_count")
    )


@dp.materialized_view(name="silver_drivers_rejected")
def silver_drivers_rejected():
    return add_rejection_metadata(
        spark.read.table("silver_drivers_validated")
        .filter(F.col("record_status") == "REJECTED")
    )