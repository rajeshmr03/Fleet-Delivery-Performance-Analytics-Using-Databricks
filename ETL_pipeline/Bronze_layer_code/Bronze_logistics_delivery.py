from pyspark import pipelines as dp


from pyspark.sql.functions import (
    col,
    current_timestamp
)


SOURCE_PATH = "/Volumes/logistics/logistics_schema/landing/"




def read_csv(file_name):


    return (
        spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.inferColumnTypes", "false")
        .option("pathGlobFilter", file_name)
        .load(SOURCE_PATH)
    )




def add_bronze_metadata(df):


    return (
        df
        .withColumn(
            "ingestion_timestamp",
            current_timestamp()
        )
        .withColumn(
            "source_file_name",
            col("_metadata.file_path")
        )
    )




@dp.table(name="bronze_drivers")
def bronze_drivers():


    return add_bronze_metadata(
        read_csv("drivers.csv")
    )




@dp.table(name="bronze_vehicles")
def bronze_vehicles():


    return add_bronze_metadata(
        read_csv("vehicles.csv")
    )




@dp.table(name="bronze_routes")
def bronze_routes():


    return add_bronze_metadata(
        read_csv("routes.csv")
    )




@dp.table(name="bronze_deliveries")
def bronze_deliveries():


    return add_bronze_metadata(
        read_csv("deliveries.csv")
    )
