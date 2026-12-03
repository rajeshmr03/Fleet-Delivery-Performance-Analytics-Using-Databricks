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
# SILVER LAYER - Routes
#   silver_routes_validated : cleaned + validated bronze_routes (all rows)
#   silver_routes           : VALID rows only
#   silver_routes_rejected  : REJECTED rows only
# ---------------------------------------------------------------------------

@dp.materialized_view(name="silver_routes_validated")
def silver_routes_validated():

    df = spark.read.table("bronze_routes")

    df = clean_text(
        df,
        [
            "route_id",
            "origin_hub_id",
            "origin_hub_name",
            "destination_city",
            "route_type"
        ]
    )

    df = (
        df
        .withColumn("origin_hub_name", F.initcap("origin_hub_name"))
        .withColumn("destination_city", F.initcap("destination_city"))
        .withColumn("route_type", F.upper("route_type"))
    )

    df = to_number_safe(df, "distance_km", "int")
    df = to_number_safe(df, "standard_hours", "double")
    df = add_duplicate_rule(df, "route_id")

    rules = [
        (
            F.col("route_id").isNotNull() & (F.col("route_id") != ""),
            "MISSING_ROUTE_ID"
        ),
        (
            F.col("destination_city").isNotNull()
            & (F.col("destination_city") != ""),
            "MISSING_DESTINATION_CITY"
        ),
        (
            F.col("distance_km") > 0,
            "INVALID_DISTANCE"
        ),
        (
            F.col("standard_hours") > 0,
            "INVALID_STANDARD_HOURS"
        ),
        (
            F.col("route_type").isin("CITY", "INTERCITY", "AIR"),
            "INVALID_ROUTE_TYPE"
        ),
        (
            F.col("duplicate_count") == 1,
            "DUPLICATE_ROUTE_ID"
        )
    ]

    return add_validation(df, rules)


@dp.materialized_view(name="silver_routes")
def silver_routes():
    return (
        spark.read.table("silver_routes_validated")
        .filter(F.col("record_status") == "VALID")
        .drop("record_status", "validation_reason", "duplicate_count")
    )


@dp.materialized_view(name="silver_routes_rejected")
def silver_routes_rejected():
    return add_rejection_metadata(
        spark.read.table("silver_routes_validated")
        .filter(F.col("record_status") == "REJECTED")
    )