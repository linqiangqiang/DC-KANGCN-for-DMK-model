'''
DMK的DC-KANGCN
'''
import os
from tqdm import tqdm
import argparse
import random
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.data import Data
import torch
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import warnings
from model import DC_KANGCN

warnings.filterwarnings("ignore", category=UserWarning)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)


# 命令行参数
def parse_arguments():
    parser = argparse.ArgumentParser(description='DC-KANGCN')

    # data
    parser.add_argument('--file_path', default='./dataset/现象和建议实体.xlsx',
                        help="data path")  # 实体表
    parser.add_argument('--rel_path', default='./dataset/rel.xlsx',
                        help="data path")  # 关系表

    # 模型DC-KANGCN设置:
    parser.add_argument('--nl', type=int, default=50,
                        help='Rank of singular value decomposition of graph structure matrix, defaulting to 0: Do Not Use')

    parser.add_argument('--nhid', type=int, default=1000, help='Hidden dimension of feature transformation')
    parser.add_argument('--share_lx', action='store_true', default=False,
                        help='Share the same W for different hops of lx')

    # kan模型选择
    parser.add_argument('--kan_basis_type_1', type=str, default='chebyshev',
                        choices=['bspline', 'chebyshev', 'legendre'],
                        help='Select the KAN basis type')

    parser.add_argument('--kan_basis_type_2', type=str, default='legendre',
                        choices=['bspline', 'chebyshev', 'legendre'],
                        help='Select the KAN basis type')

    parser.add_argument('--num_layers', type=int, default=2, help='Layers number')  # KAN的层数

    # train
    parser.add_argument('--lr', default=0.00001, help="Learning Rate selection")
    parser.add_argument('--wd', default=5e-4, help="weight_decay selection")
    parser.add_argument('--epochs', default=50000, help="train epochs selection")
    parser.add_argument('--save_model', default=True, help="save DC-KANGCN model")

    return parser.parse_args()


def train(model, x, edge_index, edge_label_index, edge_label, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(x, edge_index)
    # 只对标记的边计算损失
    pos_out = out[edge_label_index[0], :] * out[edge_label_index[1], :]
    pos_out = torch.sum(pos_out, dim=1)
    loss = F.binary_cross_entropy_with_logits(pos_out, edge_label)
    loss.backward()
    optimizer.step()
    return loss.item()


def test(model, x, edge_index, edge_label_index, edge_label):
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        pos_out = out[edge_label_index[0], :] * out[edge_label_index[1], :]
        pos_out = torch.sum(pos_out, dim=1)
        predictions_rel = torch.sigmoid(pos_out)
        predictions = torch.sigmoid(pos_out) > 0.3

        acc = accuracy_score(edge_label.cpu(), predictions.cpu())
        prec = precision_score(edge_label.cpu(), predictions.cpu())
        rec = recall_score(edge_label.cpu(), predictions.cpu())
        f1 = f1_score(edge_label.cpu(), predictions.cpu())

    return acc, prec, rec, f1, predictions_rel


def data_process(path_f, path_rel):
    file_path = path_f
    rel_path = path_rel
    data_frame = pd.read_excel(file_path)

    source = data_frame.iloc[1:, 1].tolist()  # 故障现象，在data_frame的第一列
    target = data_frame.iloc[0, 2:].tolist()  # 解决方法，在data_frame的第一行

    # 嵌入模型
    embedding_model = SentenceTransformer(
        "./huggingface/hub/models--aspire--acge_text_embedding/snapshots/16582d03bb81daeae334c3a73d388d270c46a32a"
    )

    source_embeddings = embedding_model.encode(source, show_progress_bar=True)
    print("故障现象嵌入维度\n", type(source_embeddings), source_embeddings.shape)
    target_embeddings = embedding_model.encode(target, show_progress_bar=True)
    print("解决建议嵌入维度\n", type(target_embeddings), target_embeddings.shape)

    label_source = torch.zeros(len(source), 1)
    label_target = torch.zeros(len(target), 1) + 1.0

    source_indexes = [index for index, _ in enumerate(source)]
    target_indexes = [index for index, _ in enumerate(target)]

    wb = load_workbook(rel_path)
    # 选择活动的工作表或者指定工作表
    sheet = wb.active  # 或者使用 wb.get_sheet_by_name('Sheet1')
    # 初始化一个空列表来存储数据
    rel = []
    # 遍历工作表中的所有行
    for row in sheet.iter_rows(values_only=True):
        # 将每行的数据添加到列表中
        rel.append(list(row))
    # 关闭工作簿
    wb.close()
    rel_matrix = torch.tensor(rel)
    source_nodes, target_nodes = torch.where(rel_matrix == 1)

    target_nodes = target_nodes + len(source)

    edge_index = torch.tensor([source_nodes.tolist(), target_nodes.tolist()], dtype=torch.long)

    x = torch.cat((torch.from_numpy(source_embeddings), torch.from_numpy(target_embeddings)), dim=0)
    y = torch.cat((label_source, label_target), dim=0)

    dataset = Data(x=x, edge_index=edge_index, y=y)
    print("构建的图数据集\n", dataset)

    return dataset


if __name__ == "__main__":

    setup_seed(42)
    results = []

    # 创建用于保存模型的目录
    model_dir = './saved_models'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    for i in range(3):

        args = parse_arguments()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_Acc = -1
        best_model_path = None  # 在循环内部定义 best_model_path

        data = data_process(args.file_path, args.rel_path)

        # 使用RandomLinkSplit转换进行边的训练/验证/测试集划分
        transform = RandomLinkSplit(is_undirected=False, num_val=0.1, num_test=0.2, add_negative_train_samples=True,
                                    neg_sampling_ratio=1.0)  # 是否是无向图，
        train_data, val_data, test_data = transform(data)
        train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)

        train_edge_label = train_data['edge_label'].to(torch.float)
        test_edge_label = test_data['edge_label'].to(torch.float)

        model = DC_KANGCN(args, data.x.shape[1]).to(device)

        print(model)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        pbar = tqdm(range(1, args.epochs + 1))

        for epoch in pbar:
            loss = train(model, train_data.x, train_data.edge_index, train_data.edge_label_index, train_edge_label,
                         optimizer)
            acc, prec, rec, f1, predictions_rel = test(model, test_data.x, test_data.edge_index, test_data.edge_label_index, test_edge_label)

            if acc > best_Acc:
                best_Acc = acc
                pre_rel = predictions_rel

                if args.save_model:
                # 保存当前最佳模型
                    model_path = os.path.join(model_dir, f'best_model_run_{i}_epoch_{epoch}.pth')
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'accuracy': acc,
                    }, model_path)

                    # 更新最佳模型路径
                    if best_model_path is not None:  # 检查是否已存在最佳模型路径
                        # 删除上一个最佳模型（节省空间）
                        try:
                            os.remove(best_model_path)
                        except OSError:
                            pass
                    best_model_path = model_path

            pbar.set_description(
                f"Epoch: [{epoch:03d}/{args.epochs}], best_Acc: {best_Acc:.4f}, Loss: {loss:.4f}, Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1 Score: {f1:.4f}")

        print('---------------------------')
        print('Best Acc: {:.4f}'.format(best_Acc))
        print('模型已保存至:', best_model_path)
        print('---------------------------')

        results.append(best_Acc)

    mean_acc = np.mean(results)
    std_acc = np.std(results)
    print(f'Final Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}')