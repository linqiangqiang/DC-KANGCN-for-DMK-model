import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import get_laplacian
from torch import sparse_coo_tensor
from sklearn.manifold import LocallyLinearEmbedding
from torch_geometric.utils import to_dense_adj
from xKANeRF.xKAN import get_kan_model

class Basis_Generator(nn.Module):
    def __init__(self, nl, low_x=False, low_lx=False):
        super(Basis_Generator, self).__init__()

        self.nl = nl
        self.low_x = low_x
        self.low_lx = low_lx


    def get_l_basis_lle(self, edge_index, num_nodes, n_neighbors=10, n_components=None, eigen_solver='auto', tol=1e-6, max_iter=200):
        edge_index, edge_weight = get_laplacian(edge_index=edge_index, normalization='sym', num_nodes=num_nodes)
        adj = sparse_coo_tensor(indices=edge_index,
                                values=torch.ones(edge_index.size(1), device=edge_index.device),
                                size=(num_nodes, num_nodes),
                                device=edge_index.device,
                                dtype=torch.float32).to_dense()
        adj = F.normalize(adj, p=1, dim=1)
        adj_np = adj.cpu().numpy()
        if n_components is None:
            n_components = self.nl
        lle = LocallyLinearEmbedding(n_neighbors=n_neighbors,
                                     n_components=n_components,
                                     eigen_solver=eigen_solver,
                                     tol=tol,
                                     max_iter=max_iter)
        lle_embedding = lle.fit_transform(adj_np)  # 形状为 [num_nodes, n_components]
        adj_lle = torch.tensor(lle_embedding, device=edge_index.device, dtype=torch.float32)
        adj_lle = F.normalize(adj_lle, dim=0)
        return adj_lle


class DC_KANGCN(nn.Module):
    def __init__(self, args, ninput):
        super(DC_KANGCN, self).__init__()

        self.nl = args.nl
        self.basis_generator = Basis_Generator(nl=self.nl, low_x=False, low_lx=False)

        self.lin_l = nn.Linear(self.nl, args.nhid, bias=True)

        self.attention_w = nn.Linear(ninput, ninput, bias=True)

        self.cls = nn.Linear(args.nhid, args.nhid, bias=True)

        self.kan_model1 = GraphxKans(in_channels=ninput, hidden_channels=args.nhid, args=args,
                                     kan_basis_type=args.kan_basis_type_1)

        self.kan_model2 = GraphxKans(in_channels=ninput, hidden_channels=args.nhid, args=args,
                                     kan_basis_type=args.kan_basis_type_2)


    def forward(self, F_x, edge_index):
        # x, edge_index = data.x, data.edge_index

        xx1 = self.kan_model1(F_x, edge_index)   # 通道1的特征，切比雪夫KAN
        xx2 = self.kan_model2(F_x, edge_index)   # 通道2的特征，勒让德KAN

        x1 = self.kan_model1(xx1, edge_index)  # 第二层
        x2 = self.kan_model2(xx2, edge_index)

        x = self.attention_w(F.sigmoid(x1) * x1 + F.sigmoid(x2) * x2)

        l_basis = self.basis_generator.get_l_basis_lle(edge_index, x.shape[0])
        feature_mat = 0

        if self.nl > 0:
            l_mat = self.lin_l(l_basis)
            feature_mat += l_mat

        output = self.cls(feature_mat)

        return output


class GraphxKans(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, args, kan_basis_type, use_bias=False):
        super().__init__()
        self.lin_in = nn.Linear(in_channels, hidden_channels, bias=use_bias)
        self.num_layers = args.num_layers
        self.kan_basis_type = kan_basis_type
        KanLayer = get_kan_model(self.kan_basis_type)
        self.lins = torch.nn.ModuleList()
        for i in range(args.num_layers):
            self.lins.append(KanLayer(hidden_channels, hidden_channels))
        self.lins.append(nn.Linear(hidden_channels, in_channels, bias=False))

    def forward(self, x, adj):
        x = self.lin_in(x)
        for layer in self.lins[:self.num_layers - 1]:
            x = layer(x)
            # x = layer(torch.spmm(to_dense_adj(adj).squeeze(0), x))
        x = torch.spmm(to_dense_adj(adj).squeeze(0), x)
        x = self.lins[-1](x)

        return x