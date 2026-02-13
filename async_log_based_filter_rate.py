# import os
# import pdb
# import copy
# # import numpy as np
# import pandas as pd
# # import scipy.sparse
# # from time import time
# # from scipy import stats
# import pyarrow.parquet as pq
# # from tqdm.notebook import tqdm
# # from collections import defaultdict

# import seaborn as sns
# import matplotlib.pyplot as plt
# # matplotlib inline
# plt.style.use('ggplot')

# pd.set_option('display.max_colwidth', None)
# pd.set_option('display.max_columns', None) #will display all columns

# import warnings
# warnings.filterwarnings('ignore')

# import pandas as pd

# # Use fsspec with hdfs
# df = spark.read.parquet('/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/srp_event_with_bmol_apr1_0423_partitioned/')
# # df = pd.read_parquet('viewfs:///user/hive/warehouse/search_science_t.db/relevance/contextual_filters/srp_event_with_bmol_apr1_0423_partitioned/file.parquet', engine='pyarrow').limit(10000).toPandas()

# with open('output.txt', 'w') as f:
#     print("Shape of DataFrame:", df.shape, file=f)
#     print("\nFirst few rows of the DataFrame:", file=f)
#     # mask = 
#     print(df.head(), file=f)
#     print("\nColumn names:", file=f)
#     print(df.columns.tolist(), file=f)
#     print("\nData types:", file=f)
#     print(df.dtypes, file=f)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import min, max, avg, stddev, count, expr, percentile_approx, countDistinct

with open('spark_data_read_output.txt', 'w') as f:
    print("Initializing spark session.\n")
    # Initialize Spark
    spark = (
        SparkSession.builder
        .appName('cpcEndToEnd')
        .enableHiveSupport()
        .getOrCreate()
    )
    print("Initialized spark session.\n")

     ## ~~~ Code to drop any duplocate colums
    # def drop_duplicate_columns_by_name(df: DataFrame) -> DataFrame:
    # seen = set()
    # unique_cols = []
    # for col_name in df.columns:
    #     if col_name not in seen:
    #         seen.add(col_name)
    #         unique_cols.append(col_name)
    # return df.select(*unique_cols)
    num_partitions_for_writing_data = 100
    
    all_engagement=False
    clicks=True
    sales=False

    date = "0528" #0504to0510

    if all_engagement:
        parent_dir = "/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/"
    elif clicks:
        parent_dir = "/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/click_stats/"
    elif sales:
        parent_dir = "/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/sales_stats/"

    print(f"Parent Dir: {parent_dir}")

    print("Reading the SRP parquet file:")
    fname = '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/srp_event_with_bm_rel_0504to0510_query_cols_partitions100/'
    df_srp = spark.read.parquet(fname)
    print("Successfully read the parquet file, printing shape:")
    num_rows_srp_old = df_srp.count()
    num_cols_srp_old = len(df_srp.columns)
    print(f"Shape of df read is {num_rows_srp_old,num_cols_srp_old}\n")

    print("Reading the aggregated parquet file - query level top60 with engagement:")
    fname = '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/aggregated_query_level_bm_rel_0504to0510_with_engagement_Top60_all_cols_partitions100/'
    df_query_level_agg = spark.read.parquet(fname)
    print("Successfully read the parquet file, printing shape:")
    num_rows_old = df_query_level_agg.count()
    num_cols_old = len(df_query_level_agg.columns)
    print(f"Shape of df read is {num_rows_old,num_cols_old}\n")

    # print("Reading query level threshold data:")
    # threshold_file_name = '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/dsbe_thresholds_query_level/'
    # df_thresholds = spark.read.parquet(threshold_file_name)
    # # df_thresholds = spark.read.csv(threshold_file_name, header=True, inferSchema=True, sep='\t')
    # # print(df_thresholds.printSchema())
    # print("Successfully read the parquet file.")
    # num_rows = df_thresholds.count()
    # num_cols = len(df_thresholds.columns)
    # print(f"Shape of df read is {num_rows,num_cols}\n")
    # print(f"7) printing columns for df_thresholds")
    # print(df_thresholds.columns)

    print("Reading the parquet file:")
    engagement_test_data_fname = '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/srp_event_with_bm_rel_0528_query_cols_partitions100/'
    # dare='0504to0510'
    # date = 'srp_event_with_bmol_0413'
    # fname = f'/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/{date}/'
    df = spark.read.parquet(engagement_test_data_fname)
    print("Successfully read the parquet file.")
    num_rows = df.count()
    num_cols = len(df.columns)
    print(f"Shape of df read is {num_rows,num_cols}\n")
    print(f"1) printing columns for 0528 raw")
    print(df.columns)

    #Removing any rows with NA for 'Global_GradedRelevance_PEGFB_6_1'
    df = df.filter(F.col('Global_GradedRelevance_PEGFB_6_1').isNotNull())
    print('Done removing any rows where Global_GradedRelevance_PEGFB_6_1 is NA!')
    num_rows = df.count()
    num_cols = len(df.columns)
    print(f"Shape of df read is {num_rows,num_cols}\n")
    print(f"2) printing columns for 0528 after removing nan Global_GradedRelevance_PEGFB_6_1")
    print(df.columns)

    print("Keeping only Top 60 items the parquet file:")
    df = df.filter(F.col("Search_Activity_rank") <= 60)
    print("Successfully kept Top 60 ranks of dataframe!")
    num_rows = df.count()
    num_cols = len(df.columns)
    print(f"Shape of df read is {num_rows,num_cols}\n")
    print(f"3) printing columns for 0528 after removing ranks >60")
    print(df.columns)
    
    print('Aggregating queries based on whether or not they had engagement:')
    print('Defining subset condition:')
    #Subset condition
    if all_engagement:   
        engagement_expr = (
        F.col('Search_Activity_has_bid_last_touch') |
        F.col('Search_Activity_has_click_v2') |
        F.col('Search_Activity_has_bin_last_touch') |
        F.col('Search_Activity_has_offer_last_touch') |
        F.col('Search_Activity_has_watch_last_touch') |
        F.col('Search_Activity_has_asq_last_touch') |
        F.col('Search_Activity_has_add_to_cart_last_touch') |
        F.col('Search_Activity_has_sale_last_touch')
        )
    elif clicks:
        engagement_expr = F.col('Search_Activity_has_click_v2') 
    elif sales:
        engagement_expr = F.col('Search_Activity_has_sale_last_touch')
    print('Subset condition defined.')
    fname_queries_with_engagement_df = f'{parent_dir}query_level_aggregation_counting_engagements_at_query_level_for_each_site_0528_partitions100/'
    # '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/query_level_aggregation_counting_engagements_at_query_level_for_each_site_0528_partitions100/'
    # queries_with_engagement_df = df.groupBy('Search_Activity_query_decoded').agg(
    #     F.countDistinct('srpEventID').alias('num_srp_events'),
    #     F.sum(F.when(engagement_expr, 1).otherwise(0)).alias('num_items_with_engagements'),
    #     # F.sum(F.when(~engagement_expr, 1).otherwise(0)).alias('num_items_without_engagement')
    # )
    # print('Done aggregating queries based on whether or not they had engagement.')
    # #Writing the query level aggregation counting engagements at query level for each site
    # print("Attempting to uery level aggregation counting engagements at query level for each site with 100 partitions.")
    # queries_with_engagement_df.repartition(100).write.mode('overwrite').parquet(fname_queries_with_engagement_df)
    print("Reading query level aggregation counting engagements at query level for top 60 ranks.")
    queries_with_engagement_df = spark.read.parquet(fname_queries_with_engagement_df)
    #aggregated_query_srp_event_with_bm_rel_0504to0510_only_engagement
    print("Successful query_level_aggregation_counting_engagements_at_query_level_for_each_site_partitions100!\n")
    num_rows = queries_with_engagement_df.filter(F.col('num_items_with_engagements') > 0).count()
    num_cols = len(queries_with_engagement_df.filter(F.col('num_items_with_engagements') > 0).columns)
    print(f"Shape of query_df with engagement >0: {num_rows,num_cols}\n")
   
    # Add this engagement data to df
    joined_df = df.join(queries_with_engagement_df,on=['Search_Activity_query_decoded'],how='inner')
    print(f"4) printing columns for joined_df for eligible queries")
    print(joined_df.columns)

    # Apply the filter condition to find rows with num_items_with_engagements >= 0
    filtered_df = joined_df.filter(F.col('num_items_with_engagements') >= 0)
    print(f"5) printing columns for filtered_df containing only queries with engagement")
    print(joined_df.columns)
    
    ### ~~~~ Aggregation logic

    print("Aggregating the data frame:")
    # # Aggregations grouped by 'decoded query'
    # no_filter_agg_df = filtered_df.groupBy("Search_Activity_query_decoded").agg(
    #     count("*").alias("num_engaged_items"),
    #     # min("Global_GradedRelevance_PEGFB_6_1").alias("min_rel"),
    #     # max("Global_GradedRelevance_PEGFB_6_1").alias("max_rel"),
    #     # avg("Global_GradedRelevance_PEGFB_6_1").alias("mean_rel"),
    #     # stddev("Global_GradedRelevance_PEGFB_6_1").alias("stddev_rel"),
    #     # percentile_approx("Global_GradedRelevance_PEGFB_6_1", 0.25).alias("pct25_rel"),  # approximate median
    #     # percentile_approx("Global_GradedRelevance_PEGFB_6_1", 0.5).alias("pct50_rel"),  # approximate median
    #     # percentile_approx("Global_GradedRelevance_PEGFB_6_1", 0.75).alias("pct75_rel"),  # approximate median
    #     # countDistinct("Global_GradedRelevance_PEGFB_6_1").alias("num_unique_rel_scores"),
    #     # max("QueryItem_BaseCategoryDemand").alias("QueryItem_BaseCategoryDemand"),
    #     # max('QueryItem_CatInferredRelevance').alias("QueryItem_CatInferredRelevance"),
    #     # max('Search_Activity_recall_count').alias("Search_Activity_recall_count"),
    #     # max('QueryItem_Text_Embedding_GradedRelevanceA_CosineSimilarity').alias("QueryItem_Text_Embedding_GradedRelevanceA_CosineSimilarity"),
    #     # max('Query_BM25_KSink_MaxScore_k2p0_sd').alias("Query_BM25_KSink_MaxScore_k2p0_sd"),
    #     # max('Query_FilteredToNonUVCCCat').alias("Query_FilteredToNonUVCCCat"),
    #     # max('Query_HasRelevanceAdjustment').alias("Query_HasRelevanceAdjustment"),
    #     # max('Query_HasRepeatingTokens').alias("Query_HasRepeatingTokens"),
    #     # max('Query_Length').alias("Query_Length"),
    #     # max('Query_NumUniqueTokens').alias("Query_NumUniqueTokens"),
    #     # max('Query_QueryHasAspectCountV3').alias("Query_QueryHasAspectCountV3"),
    #     # max('Query_CatAspects_Statistics_RecallSize').alias("Query_CatAspects_Statistics_RecallSize"),
    #     # max('Query_HasBaseCategoryDemand').alias("Query_HasBaseCategoryDemand"),
    #     # max('Query_IsSrpConstraintApplied').alias("Query_IsSrpConstraintApplied"),
    #     # max('Query_NumFitmentTokens').alias("Query_NumFitmentTokens"),
    #     # max('Query_HasUvcc').alias("Query_HasUvcc"),
    #     # max('Query_L1CategoryIdx').alias("Query_L1CategoryIdx"),
    #     # max('Search_Activity_dominant_category').alias("Search_Activity_dominant_category"),
    #     # max('Search_Activity_dominant_category_name').alias("Search_Activity_dominant_category_name"),
    #     # max('Search_Activity_uvcc_category').alias("Search_Activity_uvcc_category"),
    #     # # max('Search_Activity_page_number').alias("Search_Activity_page_number"),
    # )
    # print("Aggregation complete:")
    # num_rows = no_filter_agg_df.count()
    # num_cols = len(no_filter_agg_df.columns)
    # print(f"Shape of aggregated df is {num_rows,num_cols}\n")
    # print(f"6a) printing columns for no_filter_agg_df before writing")
    # print(joined_df.columns)

    # # #Writing the dataframe
    # print("Attempting to write aggregated dataframe with 100 partitions.")
    # no_filter_agg_df.repartition(100).write.mode('overwrite').parquet(
    #         '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/aggregated_query_site_level_bm_rel_0528_with_engagement_Top60_all_cols_partitions100/'
    #     )
    # #aggregated_query_srp_event_with_bm_rel_0504to0510_only_engagement
    # print("Successfully written aggregated_query_level_bm_rel_0504to0510_with_engagement_Top60_all_cols_partitions100!\n")

    ## ~~ Reading this dataframe is not needed
    # no_filter_agg_df = spark.read.parquet('/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/aggregated_query_site_level_bm_rel_0528_with_engagement_Top60_all_cols_partitions100/')
    # print(f"6b) printing columns for no_filter_agg_df after reading")
    # print(no_filter_agg_df.columns)

    #creating various thresholds based on different min_num_engaged_items for queries
    for min_signals_required in [0]:#range(25, 50, 5):

        print('Creating query set, queries with atleast 25 engaged items are eligible.')
        df_thresholds = df_query_level_agg.filter(F.col("num_engaged_items") >= min_signals_required).select(
            'Search_Activity_query_decoded',
            'num_engaged_items',
            'min_rel',
            'max_rel', 
            'mean_rel', 
            'stddev_rel',
            'pct25_rel', 
            'pct50_rel',
            'pct75_rel', 
            'num_unique_rel_scores'
        ) 
        print(f'Done creating query set!')
        num_rows_old = df_thresholds.count()
        num_cols_old = len(df_thresholds.columns)
        print(f"Shape of df read is {num_rows_old,num_cols_old}\n")
        
        print('Computing various thresholds')
        # for k_ in range(0, 10):
            # k=k_
        # for k_ in range(100, 425, 25):
        # for k_ in range(100, 1100, 100):
        for k_ in [10,40,100,500,1000]:
            # k = k_ / 10
            k=k_
            
            # # Compute 'k={k}' column
            # df_thresholds = df_thresholds.withColumn(f'k_sigma_over_sqrt_n{k}', k * F.col('stddev_rel') / F.sqrt(F.col('num_engaged_items')))
            
            # Compute 'T1_k={k}' column
            threshold_col = f'T1_k={k*10}'
            cleaned_col_name = threshold_col.replace('.', '')
            print(f'Printing col name for {threshold_col} -> clean name -> {cleaned_col_name}')
            df_thresholds = df_thresholds.withColumn(
                cleaned_col_name,
                F.col('min_rel') - (k / F.sqrt(F.col('num_engaged_items'))) * F.col('stddev_rel')
            )
        print("Successfully added the the various thresholds:")
        num_rows_new = df_thresholds.count()
        num_cols_new = len(df_thresholds.columns)
        print(f"Shape of original query threshold df is: {num_rows_old,num_cols_old}\n")
        print(f"Shape of new query df with thresholds is: {num_rows_new,num_cols_new}\n")
        
        print(f"Attempting to write the query-level dsbe thresholds 100 partitions.")
        threshold_file_name = f"/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/dsbe_thresholds_query_level_cleancols_0504to0510_{min_signals_required}signals"
        # '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/dsbe_thresholds_query_level_cleancols_0504to0510_25signals/'
        df_thresholds.repartition(num_partitions_for_writing_data).write.mode('overwrite').parquet(threshold_file_name)
        print("Successfull written query level dsbe thresholds!\n")
        
        print("Reading query level threshold data:")
        # threshold_file_name = '/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/dsbe_thresholds_query_level_cleancols_0504to0510_25signals/'
        df_thresholds = spark.read.parquet(threshold_file_name).select(
            # 'Search_Activity_query_decoded','T1_k=10.0', 'T1_k=12.5', 'T1_k=15.0', 'T1_k=17.5', 'T1_k=20.0', 
            # 'T1_k=22.5','T1_k=25.0', 'T1_k=27.5', 'T1_k=30.0', 'T1_k=32.5', 'T1_k=35.0', 'T1_k=37.5', 'T1_k=40.0'
            # 'Search_Activity_query_decoded','T1_k=100'#, 'T1_k=125', 'T1_k=150', 'T1_k=175', 'T1_k=200', 
            # 'T1_k=225','T1_k=250', 'T1_k=275', 'T1_k=300', 'T1_k=325', 'T1_k=350', 'T1_k=375', 'T1_k=400'
            # 'Search_Activity_query_decoded','T1_k=0','T1_k=1', 'T1_k=2', 'T1_k=3', 'T1_k=4', 'T1_k=5', 
            # 'T1_k=6','T1_k=7', 'T1_k=8', 'T1_k=9'
            # 'Search_Activity_query_decoded','T1_k=1000', 'T1_k=2000', 'T1_k=3000', 'T1_k=4000', 'T1_k=5000', 
            # 'T1_k=6000','T1_k=7000', 'T1_k=8000', 'T1_k=9000','T1_k=10000'
            'Search_Activity_query_decoded','T1_k=100', 'T1_k=400', 'T1_k=1000', 'T1_k=5000','T1_k=10000'
        )
        # df_thresholds = spark.read.csv(threshold_file_name, header=True, inferSchema=True, sep='\t')
        # print(df_thresholds.printSchema())
        print("Successfully read the parquet file.")
        num_rows = df_thresholds.count()
        num_cols = len(df_thresholds.columns)
        print(f"Shape of df read is {num_rows,num_cols}\n")
        print(f"7) printing columns for df_thresholds")
        print(df_thresholds.columns)

        ## drop duplicate columns
        # df_thresholds = drop_duplicate_columns_by_name(df_thresholds)
        # num_rows = df_thresholds.count()
        # num_cols = len(df_thresholds.columns)
        # print(f"Shape of df read is {num_rows,num_cols}\n")
        # print(f"7b) printing columns for df_thresholds")
        # print(df_thresholds.columns)
        
        print("Starting to subset for various thresholds")
    
        filtered_df_with_thresholds = filtered_df.join(df_thresholds, on='Search_Activity_query_decoded', how='inner')
        num_rows = filtered_df_with_thresholds.count()
        num_cols = len(filtered_df_with_thresholds.columns)
        print(f"Shape of df read is {num_rows,num_cols}\n")
        print(f"8a) printing columns for filtered_df_with_thresholds")
        print(filtered_df_with_thresholds.columns)
        
        
        # threshold_columns = ['T1_k=10.0', 'T1_k=12.5', 'T1_k=15.0', 'T1_k=17.5', 'T1_k=20.0', 'T1_k=22.5', 
        #                      'T1_k=25.0', 'T1_k=27.5', 'T1_k=30.0', 'T1_k=32.5', 'T1_k=35.0', 'T1_k=37.5', 'T1_k=40.0']
        # threshold_columns = ['T1_k=100']#, 'T1_k=125', 'T1_k=150', 'T1_k=175', 'T1_k=200', 'T1_k=225', 
                             # 'T1_k=250', 'T1_k=275', 'T1_k=300', 'T1_k=325', 'T1_k=350', 'T1_k=375', 'T1_k=400']
        # threshold_columns = ['T1_k=0','T1_k=1', 'T1_k=2', 'T1_k=3', 'T1_k=4', 'T1_k=5', 'T1_k=6','T1_k=7', 'T1_k=8', 'T1_k=9']
        # threshold_columns=['T1_k=1000', 'T1_k=2000', 'T1_k=3000', 'T1_k=4000', 'T1_k=5000', 
        #     'T1_k=6000','T1_k=7000', 'T1_k=8000', 'T1_k=9000','T1_k=10000']
        threshold_columns=['T1_k=100', 'T1_k=400', 'T1_k=1000', 'T1_k=5000','T1_k=10000']
        print(f"Printing threshold columns: {threshold_columns}")
        for threshold_col in threshold_columns:
            relevance_filtered_df = filtered_df_with_thresholds.filter(F.col('Global_GradedRelevance_PEGFB_6_1') >= F.col(threshold_col))
            filtered_df_engaged = relevance_filtered_df.filter(engagement_expr)
            print(f"9a - {threshold_col}) printing columns for filtered_df_engaged")
            print(filtered_df_engaged.columns)
    
            with_filter_agg_df = filtered_df_engaged.groupBy("Search_Activity_query_decoded").agg(
                count("*").alias("num_engaged_items"),
            )
            
            print(f"Aggregation complete for filtered df for column {threshold_col}:")
            num_rows = with_filter_agg_df.count()
            num_cols = len(with_filter_agg_df.columns)
            print(f"Shape of aggregated df is {num_rows,num_cols}\n")
            print(f"9b - {threshold_col}) printing columns for with_filter_agg_df")
            print(with_filter_agg_df.columns)
    
            
            # cleaned_col_name = threshold_col.replace('.', '')
            print(f"Attempting to write aggregated dataframe for {threshold_col}.")
            fname=f'{parent_dir}filtered_dfs_using0504to0510_{min_signals_required}_signals/aggregarted_0528_for_{threshold_col}'
            # fname=f'/user/hive/warehouse/search_science_t.db/relevance/contextual_filters/filtered_dfs/aggregarted_0528_for_{cleaned_col_name}'
            with_filter_agg_df.repartition(num_partitions_for_writing_data).write.mode('overwrite').parquet(fname)
            print(f"Successfully to written aggregated dataframe for {threshold_col}!")