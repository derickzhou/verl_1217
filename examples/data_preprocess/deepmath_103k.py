# import os
# import argparse
# import datasets

# from datasets import load_dataset

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--local_dir', default='~/data/deepmath')
#     args = parser.parse_args()

#     # train data
#     train_data = load_dataset("/mnt/workspace/MLLM/zz/verl_train/data/deepmath", split='train')
#     def process_fn_train(example, idx):
#         data = {
#             "data_source": "deepmath-103k",
#             "prompt": [
#                 {
#                     "role": "system",
#                     "content": r"Please reason step by step, and put your final answer within \boxed{}."
#                 },
#                 {
#                     "role": "user",
#                     "content": example["question"]
#                 },                
#             ],
#             "ability": "math",
#             "reward_model": {
#                 "style": "rule",
#                 "ground_truth": example["final_answer"]
#             },
#             "extra_info": {
#                 'split': 'train',
#                 'index': idx,
#                 'answer': example["final_answer"],
#                 "question": example["question"],
#             },
#             "r1": example["r1_solution_1"]
#         }
#         return data

#     # test data
#     test_dataset = datasets.load_dataset('zwhe99/MATH', split='math500')
#     def process_fn_test(example, idx):
#         data = {
#             "data_source": "math500",
#             "prompt": [
#                 {
#                     "content": r"Please reason step by step, and put your final answer within \boxed{}.",
#                     "role": "system",
#                 },
#                 {
#                     "content": example["problem"],
#                     "role": "user",
#                 },
#             ],
#             "ability": "math",
#             "reward_model": {
#                 "style": "rule",
#                 "ground_truth": example["expected_answer"],
#             },
#             "extra_info": {
#                 "split": "math500",
#                 "index": idx,
#                 "answer": example["expected_answer"],
#                 "question": example["problem"],
#             },
#         }
#         return data

#     train_dataset = train_data.map(function=process_fn_train, with_indices=True)
#     test_dataset = test_dataset.map(function=process_fn_test, with_indices=True)
#     train_dataset.to_parquet(os.path.join(args.local_dir, 'train.parquet'))
#     test_dataset.to_parquet(os.path.join(args.local_dir, 'test.parquet'))
#     print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")



import pandas as pd
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split

def main():
    # ==========================================
    # 1. 加载与分层抽样 (Stratified Sampling)
    # ==========================================
    dataset_path = "/mnt/workspace/MLLM/zz/verl_train/data/deepmath/data"
    print(f"正在加载数据集: {dataset_path} ...")
    
    # 加载原始数据
    try:
        full_dataset = load_dataset(dataset_path, split='train')
    except Exception as e:
        print(f"加载失败: {e}")
        return

    # 转为 Pandas DataFrame 以便进行分层抽样
    df = full_dataset.to_pandas()
    
    print("-" * 30)
    print("原始数据集 'difficulty' 分布:")
    print(df['difficulty'].value_counts(normalize=True))
    print("-" * 30)

    # A. 从全量数据中分层抽取 10,000 条
    # 使用 stratify=df['difficulty'] 保持难度分布一致
    try:
        sampled_df, _ = train_test_split(
            df, 
            train_size=10000, 
            stratify=df['difficulty'], 
            random_state=42
        )
    except ValueError:
        print("警告：某些难度类别的样本过少，无法进行严格分层，降级为随机抽样。")
        sampled_df = df.sample(n=10000, random_state=42)

    print(f"已抽取 10,000 条数据。")

    # B. 将抽取的 1w 条数据按 8:2 切分为 Train 和 Test
    train_df, test_df = train_test_split(
        sampled_df, 
        train_size=0.8, 
        stratify=sampled_df['difficulty'], # 同样保持分布一致
        random_state=42
    )

    print(f"切分完成 -> 训练集: {len(train_df)} 条, 测试集: {len(test_df)} 条")

    # 转回 HuggingFace Dataset 对象
    train_ds_raw = Dataset.from_pandas(train_df)
    test_ds_raw = Dataset.from_pandas(test_df)

    # ==========================================
    # 2. 定义处理函数 (Processing Functions)
    # ==========================================

    # --- 训练集处理函数 ---
    def process_fn_train(example, idx):
        data = {
            "data_source": "deepmath-103k",
            "prompt": [
                {
                    "role": "system",
                    "content": r"Please reason step by step, and put your final answer within \boxed{}."
                },
                {
                    "role": "user",
                    "content": example["question"]
                },                
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": example["final_answer"]
            },
            "extra_info": {
                'split': 'train',
                'index': idx,
                'answer': example["final_answer"],
                "question": example["question"],
                "difficulty": example.get("difficulty", "unknown")
            },
            # 注意：确保源数据中包含 r1_solution_1 列，否则会报错
            "r1": example.get("r1_solution_1", "") 
        }
        return data


    # --- 测试集处理函数 (应用了你的模板并修正了字段映射) ---
    def process_fn_test(example, idx):
        data = {
            "data_source": "deepmath-103k", # 这里标记为实际来源，如果一定要用 "math500" 可自行修改
            "prompt": [
                {
                    "content": r"Please reason step by step, and put your final answer within \boxed{}.",
                    "role": "system",
                },
                {
                    # 修正: DeepMath 只有 "question" 字段，没有 "problem"
                    "content": example["question"], 
                    "role": "user",
                },
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                # 修正: DeepMath 只有 "final_answer" 字段，没有 "expected_answer"
                "ground_truth": example["final_answer"], 
            },
            "extra_info": {
                "split": "test", # 明确标记为 test
                "index": idx,
                "answer": example["final_answer"],
                "question": example["question"],
                "difficulty": example.get("difficulty", "unknown")
            },
        }
        return data

    # ==========================================
    # 3. 应用处理逻辑 (Map)
    # ==========================================
    
    print("正在处理训练集格式...")
    train_data = train_ds_raw.map(
        process_fn_train, 
        with_indices=True, 
        remove_columns=train_ds_raw.column_names,
        num_proc=4 # 多进程加速
    )

    print("正在处理测试集格式...")
    test_data = test_ds_raw.map(
        process_fn_test, 
        with_indices=True, 
        remove_columns=test_ds_raw.column_names,
        num_proc=4
    )

    # ==========================================
    # 4. 结果验证
    # ==========================================
    print("\n" + "="*30)
    print("处理完成！")
    print(f"最终 Train 数据量: {len(train_data)}")
    print(f"最终 Test  数据量: {len(test_data)}")
    print("="*30)
    
    print("\nTrain 样本示例 (Keys):")
    print(train_data[0].keys())
    
    print("\nTest 样本示例 (Keys):")
    print(test_data[0].keys())

    # 如果需要返回或保存，可以在这里操作
    # train_data.save_to_disk("./processed_train")
    # test_data.save_to_disk("./processed_test")
    return train_data, test_data

if __name__ == "__main__":
    train_dataset, test_dataset = main()
    train_dataset.to_parquet("/mnt/storage/MLLM/zyf/verl/data/deepmath/train.parquet")
    test_dataset.to_parquet("/mnt/storage/MLLM/zyf/verl/data/deepmath/test.parquet")
    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

