from pyspark import pipelines as dp
from pyspark.sql import functions as F


# ---------------------------------------------------------------------------
# GOLD LAYER - Driver performance KPIs (one row per driver)
#   total_deliveries, delivered_count, on_time_count, on_time_rate,
#   avg_late_minutes, total_distance_km
# ---------------------------------------------------------------------------

@dp.materialized_view(name="gold_driver_performance")
def gold_driver_performance():

    delivered = (
        F.when(F.col("delivery_status") == "DELIVERED", F.lit(1))
        .otherwise(F.lit(0))
    )

    return (
        spark.read.table("gold_delivery_performance")
        .groupBy(
            "driver_id",
            "driver_name",
            "driver_hub_name"
        )
        .agg(
            F.count("*").alias("total_deliveries"),
            F.sum(delivered).alias("delivered_count"),
            F.sum("on_time").alias("on_time_count"),
            F.round(
                F.sum("on_time") / F.sum(delivered),
                3
            ).alias("on_time_rate"),
            F.round(
                F.avg(
                    F.when(
                        F.col("delay_minutes") > 0,
                        F.col("delay_minutes")
                    )
                ),
                1
            ).alias("avg_late_minutes"),
            F.round(F.sum("distance_km"), 1).alias("total_distance_km")
        )
    )