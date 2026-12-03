from pyspark import pipelines as dp
from pyspark.sql import functions as F


# ---------------------------------------------------------------------------
# GOLD LAYER - Delivery performance fact (one row per valid delivery)
# Joins the four silver tables and adds delay_minutes + on_time metrics.
# ---------------------------------------------------------------------------

@dp.materialized_view(name="gold_delivery_performance")
def gold_delivery_performance():

    deliveries = (
        spark.read.table("silver_deliveries")
        .select(
            "delivery_id",
            "route_id",
            "driver_id",
            "vehicle_id",
            "dispatch_time",
            "promised_delivery_time",
            "actual_delivery_time",
            "delivery_status",
            "delay_reason",
            "package_weight_kg"
        )
    )

    drivers = (
        spark.read.table("silver_drivers")
        .select(
            "driver_id",
            "driver_name",
            F.col("hub_name").alias("driver_hub_name")
        )
    )

    vehicles = (
        spark.read.table("silver_vehicles")
        .select(
            "vehicle_id",
            "vehicle_type",
            F.col("hub_name").alias("vehicle_hub_name")
        )
    )

    routes = (
        spark.read.table("silver_routes")
        .select(
            "route_id",
            "destination_city",
            "route_type",
            "distance_km"
        )
    )

    df = (
        deliveries
        .join(drivers, on="driver_id", how="inner")
        .join(vehicles, on="vehicle_id", how="inner")
        .join(routes, on="route_id", how="inner")
    )

    return (
        df
        .withColumn(
            "delay_minutes",
            F.round(
                (
                    F.unix_timestamp("actual_delivery_time")
                    - F.unix_timestamp("promised_delivery_time")
                ) / 60.0,
                1
            )
        )
        .withColumn(
            "on_time",
            F.when(
                F.col("actual_delivery_time").isNotNull()
                & (
                    F.col("actual_delivery_time")
                    <= F.col("promised_delivery_time")
                ),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
    )