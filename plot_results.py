"""
HimGNN 实验结果可视化脚本
用于绘制训练曲线、K折验证结果、模型对比等图表

使用方法:
    python plot_results.py --history_file ./results/BBBP/training_history_0105_1430.json
    python plot_results.py --history_file ./results/BBBP/training_history_0105_1430.json --output_dir ./figures
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体支持（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')


def load_history(history_file):
    """加载训练历史数据"""
    with open(history_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def plot_training_curves(data, output_dir, show=True):
    """
    绘制训练曲线（损失和评估指标）
    为每一折绘制，或者绘制平均曲线
    """
    folds_history = data['folds_history']
    task_type = data['task_type']
    dataset = data['args']['dataset']
    num_folds = len(folds_history)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_folds))
    
    # 1. 训练损失曲线
    ax = axes[0, 0]
    for i, (fold_name, fold_data) in enumerate(folds_history.items()):
        epochs = range(1, len(fold_data['train_loss']) + 1)
        ax.plot(epochs, fold_data['train_loss'], color=colors[i], alpha=0.7, label=fold_name)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss across Folds', fontsize=14)
    ax.legend(loc='upper right', fontsize=8)
    
    # 2. 训练指标曲线
    ax = axes[0, 1]
    metric_name = 'AUROC' if task_type == 'classification' else 'RMSE'
    for i, (fold_name, fold_data) in enumerate(folds_history.items()):
        epochs = range(1, len(fold_data['train_score']) + 1)
        ax.plot(epochs, fold_data['train_score'], color=colors[i], alpha=0.7, label=fold_name)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'Training {metric_name}', fontsize=12)
    ax.set_title(f'Training {metric_name} across Folds', fontsize=14)
    ax.legend(loc='lower right' if task_type == 'classification' else 'upper right', fontsize=8)
    
    # 3. 验证指标曲线
    ax = axes[1, 0]
    for i, (fold_name, fold_data) in enumerate(folds_history.items()):
        epochs = range(1, len(fold_data['val_score']) + 1)
        ax.plot(epochs, fold_data['val_score'], color=colors[i], alpha=0.7, label=fold_name)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'Validation {metric_name}', fontsize=12)
    ax.set_title(f'Validation {metric_name} across Folds', fontsize=14)
    ax.legend(loc='lower right' if task_type == 'classification' else 'upper right', fontsize=8)
    
    # 4. 测试指标曲线
    ax = axes[1, 1]
    for i, (fold_name, fold_data) in enumerate(folds_history.items()):
        epochs = range(1, len(fold_data['test_score']) + 1)
        ax.plot(epochs, fold_data['test_score'], color=colors[i], alpha=0.7, label=fold_name)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'Test {metric_name}', fontsize=12)
    ax.set_title(f'Test {metric_name} across Folds', fontsize=14)
    ax.legend(loc='lower right' if task_type == 'classification' else 'upper right', fontsize=8)
    
    plt.suptitle(f'{dataset} - Training Curves', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'{dataset}_training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练曲线已保存到: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_average_curves(data, output_dir, show=True):
    """
    绘制平均训练曲线（带标准差阴影）
    """
    folds_history = data['folds_history']
    task_type = data['task_type']
    dataset = data['args']['dataset']
    
    # 收集所有折的数据
    all_train_loss = []
    all_train_score = []
    all_val_score = []
    all_test_score = []
    
    for fold_data in folds_history.values():
        all_train_loss.append(fold_data['train_loss'])
        all_train_score.append(fold_data['train_score'])
        all_val_score.append(fold_data['val_score'])
        all_test_score.append(fold_data['test_score'])
    
    # 转换为numpy数组并计算均值和标准差
    all_train_loss = np.array(all_train_loss)
    all_train_score = np.array(all_train_score)
    all_val_score = np.array(all_val_score)
    all_test_score = np.array(all_test_score)
    
    epochs = range(1, all_train_loss.shape[1] + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. 损失曲线
    ax = axes[0]
    mean_loss = np.mean(all_train_loss, axis=0)
    std_loss = np.std(all_train_loss, axis=0)
    ax.plot(epochs, mean_loss, 'b-', linewidth=2, label='Training Loss')
    ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, alpha=0.3, color='blue')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Average Training Loss (with std)', fontsize=14)
    ax.legend()
    
    # 2. 评估指标曲线
    ax = axes[1]
    metric_name = 'AUROC' if task_type == 'classification' else 'RMSE'
    
    # 训练集
    mean_train = np.mean(all_train_score, axis=0)
    std_train = np.std(all_train_score, axis=0)
    ax.plot(epochs, mean_train, 'g-', linewidth=2, label=f'Train {metric_name}')
    ax.fill_between(epochs, mean_train - std_train, mean_train + std_train, alpha=0.2, color='green')
    
    # 验证集
    mean_val = np.mean(all_val_score, axis=0)
    std_val = np.std(all_val_score, axis=0)
    ax.plot(epochs, mean_val, 'b-', linewidth=2, label=f'Val {metric_name}')
    ax.fill_between(epochs, mean_val - std_val, mean_val + std_val, alpha=0.2, color='blue')
    
    # 测试集
    mean_test = np.mean(all_test_score, axis=0)
    std_test = np.std(all_test_score, axis=0)
    ax.plot(epochs, mean_test, 'r--', linewidth=2, label=f'Test {metric_name}')
    ax.fill_between(epochs, mean_test - std_test, mean_test + std_test, alpha=0.2, color='red')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f'Average {metric_name} across Folds (with std)', fontsize=14)
    ax.legend()
    
    plt.suptitle(f'{dataset} - Average Training Curves', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'{dataset}_average_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"平均曲线已保存到: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_kfold_results(data, output_dir, show=True):
    """
    绘制K折交叉验证结果柱状图
    """
    final_results = data['final_results']
    dataset = data['args']['dataset']
    task_type = data['task_type']
    
    scores = final_results['scores']
    mean_score = final_results['mean_score']
    std_score = final_results['std_score']
    
    num_folds = len(scores)
    metric_name = 'AUROC' if task_type == 'classification' else 'RMSE'
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(1, num_folds + 1)
    colors = ['#3498db' if s >= mean_score else '#e74c3c' for s in scores]
    
    bars = ax.bar(x, scores, color=colors, edgecolor='black', linewidth=1.2)
    
    # 添加均值线
    ax.axhline(y=mean_score, color='green', linestyle='--', linewidth=2,
               label=f'Mean: {mean_score:.4f} ± {std_score:.4f}')
    
    # 添加数值标签
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.annotate(f'{score:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Fold', fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f'{dataset} - {num_folds}-Fold Cross Validation Results', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.legend(loc='lower right', fontsize=11)
    
    # 设置y轴范围
    if task_type == 'classification':
        ax.set_ylim(min(scores) - 0.05, max(max(scores) + 0.05, 1.0))
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'{dataset}_kfold_results.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"K折结果图已保存到: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_best_epoch_distribution(data, output_dir, show=True):
    """
    绘制各折最佳epoch分布
    """
    folds_history = data['folds_history']
    dataset = data['args']['dataset']
    
    best_epochs = [fold_data['best_epoch'] for fold_data in folds_history.values()]
    fold_names = list(folds_history.keys())
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars = ax.bar(range(len(best_epochs)), best_epochs, color='#2ecc71', edgecolor='black')
    
    ax.set_xlabel('Fold', fontsize=12)
    ax.set_ylabel('Best Epoch', fontsize=12)
    ax.set_title(f'{dataset} - Best Epoch per Fold', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(best_epochs)))
    ax.set_xticklabels(fold_names, rotation=45)
    
    # 添加数值标签
    for bar, epoch in zip(bars, best_epochs):
        ax.annotate(str(epoch),
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'{dataset}_best_epochs.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"最佳epoch分布图已保存到: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_all(history_file, output_dir=None, show=True):
    """
    绘制所有图表
    """
    data = load_history(history_file)
    
    if output_dir is None:
        output_dir = os.path.dirname(history_file)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n正在为 {data['args']['dataset']} 数据集生成图表...")
    print(f"任务类型: {data['task_type']}")
    print(f"交叉验证折数: {len(data['folds_history'])}")
    print(f"输出目录: {output_dir}\n")
    
    # 绘制各类图表
    plot_training_curves(data, output_dir, show=show)
    plot_average_curves(data, output_dir, show=show)
    plot_kfold_results(data, output_dir, show=show)
    plot_best_epoch_distribution(data, output_dir, show=show)
    
    print("\n所有图表生成完成!")
    
    # 打印最终结果摘要
    final = data['final_results']
    metric = 'AUROC' if data['task_type'] == 'classification' else 'RMSE'
    print(f"\n===== 结果摘要 =====")
    print(f"数据集: {data['args']['dataset']}")
    print(f"{metric}: {final['mean_score']:.4f} ± {final['std_score']:.4f}")
    if data['task_type'] == 'classification':
        print(f"AUPRC: {final['mean_auprc']:.4f} ± {final['std_auprc']:.4f}")


def compare_datasets(history_files, output_dir, show=True):
    """
    比较多个数据集的结果
    
    Args:
        history_files: 字典，格式为 {'BBBP': 'path/to/bbbp.json', 'BACE': 'path/to/bace.json'}
    """
    datasets = []
    scores = []
    stds = []
    
    for dataset_name, file_path in history_files.items():
        data = load_history(file_path)
        datasets.append(dataset_name)
        scores.append(data['final_results']['mean_score'])
        stds.append(data['final_results']['std_score'])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(datasets))
    bars = ax.bar(x, scores, yerr=stds, capsize=5, color='#3498db', 
                  edgecolor='black', linewidth=1.2, alpha=0.8)
    
    ax.set_xlabel('Dataset', fontsize=12)
    ax.set_ylabel('AUROC', fontsize=12)
    ax.set_title('HimGNN Performance across Datasets', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    
    # 添加数值标签
    for bar, score, std in zip(bars, scores, stds):
        ax.annotate(f'{score:.3f}±{std:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height() + std),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'dataset_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"数据集对比图已保存到: {save_path}")
    
    if show:
        plt.show()
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HimGNN 实验结果可视化')
    parser.add_argument('--history_file', type=str,default="./results/BBBP/training_history_0105_1430.json",required=True,
                        help='训练历史JSON文件路径')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='图表输出目录，默认与history_file同目录')
    parser.add_argument('--no_show', action='store_true',
                        help='不显示图表窗口，只保存文件')
    
    args = parser.parse_args()
    
    plot_all(args.history_file, args.output_dir, show=not args.no_show)

