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
# SILVER LAYER - Vehicles
#   silver_vehicles_validated : cleaned + validated bronze_vehicles (all rows)
#   silver_vehicles           : VALID rows only
#   silver_vehicles_rejected  : REJECTED rows only
# ---------------------------------------------------------------------------

@dp.materialized_view(name="silver_vehicles_validated")
def silver_vehicles_validated():

    df = spark.read.table("bronze_vehicles")

    df = clean_text(
        df,
        [
            "vehicle_id",
            "registration_number",
            "vehicle_type",
            "hub_id",
            "hub_name",
            "vehicle_status"
        ]
    )

    df = (
        df
        .withColumn("registration_number", F.upper("registration_number"))
        .withColumn("vehicle_type", F.upper("vehicle_type"))
        .withColumn("hub_name", F.initcap("hub_name"))
        .withColumn("vehicle_status", F.upper("vehicle_status"))
    )

    df = to_date_safe(df, "purchase_date", "yyyy-MM-dd")
    df = to_number_safe(df, "capacity_kg", "int")
    df = add_duplicate_rule(df, "vehicle_id")

    rules = [
        (
            F.col("vehicle_id").isNotNull() & (F.col("vehicle_id") != ""),
            "MISSING_VEHICLE_ID"
        ),
        (
            F.col("registration_number").isNotNull()
            & (F.col("registration_number") != ""),
            "MISSING_REGISTRATION_NUMBER"
        ),
        (
            F.col("vehicle_type").isin("BIKE", "VAN", "TRUCK"),
            "INVALID_VEHICLE_TYPE"
        ),
        (
            F.col("capacity_kg") > 0,
            "INVALID_CAPACITY"
        ),
        (
            F.col("purchase_date").isNotNull()
            & (F.col("purchase_date") <= F.current_date()),
            "INVALID_PURCHASE_DATE"
        ),
        (
            F.col("vehicle_status").isin("ACTIVE", "MAINTENANCE"),
            "INVALID_VEHICLE_STATUS"
        ),
        (
            F.col("duplicate_count") == 1,
            "DUPLICATE_VEHICLE_ID"
        )
    ]

    return add_validation(df, rules)


@dp.materialized_view(name="silver_vehicles")
def silver_vehicles():
    return (
        spark.read.table("silver_vehicles_validated")
        .filter(F.col("record_status") == "VALID")
        .drop("record_status", "validation_reason", "duplicate_count")
    )


@dp.materialized_view(name="silver_vehicles_rejected")
def silver_vehicles_rejected():
    return add_rejection_metadata(
        spark.read.table("silver_vehicles_validated")
        .filter(F.col("record_status") == "REJECTED")
    )