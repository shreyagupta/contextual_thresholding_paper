#!/bin/bash

SPARK_HOME=/apache/spark

nohup $SPARK_HOME/bin/spark-submit \
    --master yarn \
    --deploy-mode cluster \
    --conf spark.yarn.queue=hdlq-exprce-sscience-high-mem \
    --conf spark.driver.memory=56G \
    --conf spark.driver.cores=8 \
    --conf spark.executor.cores=4 \
    --conf spark.executor.memory=58G \
    --conf spark.executor.memoryOverhead=6G \
    --conf spark.task.cpus=2 \
    --conf spark.kryoserializer.buffer.max=1024m \
    --conf spark.sql.autoBroadcastJoinThreshold=209715200 \
    --conf spark.speculation=false \
    --conf spark.executor.heartbeatInterval=60s \
    --conf spark.driver.maxResultSize=32g \
    --conf spark.network.timeout=600s \
    --conf spark.network.maxRemoteBlockSizeFetchToMem=104857600 \
    --conf spark.sql.shuffle.partitions=800 \
    --conf spark.shuffle.minNumPartitionsToHighlyCompress=10000 \
    --conf spark.shuffle.service.enabled=true \
    --conf spark.dynamicAllocation.enabled=true \
    --conf spark.dynamicAllocation.minExecutors=400 \
    --conf spark.dynamicAllocation.maxExecutors=1200 \
    --conf spark.dynamicAllocation.initialExecutors=200 \
    --conf spark.dynamicAllocation.executorIdleTimeout=3600s \
    --conf spark.port.maxRetries=100 \
    --conf spark.sql.hive.filesourcePartitionFileCacheSize=2147483648 \
    --conf spark.sql.execution.arrow.pyspark.enabled=true \
    --conf spark.sql.execution.arrow.maxRecordsPerBatch=2000 \
    --conf spark.sql.execution.arrow.pyspark.selfDestruct.enabled=true \
    --conf spark.sql.broadcastTimeout=3600 \
    --conf spark.binary.majorVersion=3.5.0 \
    --conf spark.yarn.dist.files=file:///apache/hive/conf/hive-site.xml \
    --conf spark.yarn.dist.archives=viewfs://apollo-rno/user/b_sscience/simulation_with_blender/env_simulation_for_blending.tar.gz#env \
    --conf spark.pyspark.driver.python=./env/bin/python3 \
    --conf spark.pyspark.python=./env/bin/python3 \
    --conf spark.python.worker.reuse=true \
    async_log_based_filter_rate.py > log_async_log_based_filter_rate.log 2>&1 &
Scott Gaffney